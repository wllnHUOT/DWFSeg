import os
import torch
import numpy as np
import torch.nn as nn
import torch.optim as optim
import torch.multiprocessing as mp
import torch.distributed as dist
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader, DistributedSampler
import albumentations as A
from albumentations.pytorch import ToTensorV2
from tqdm import tqdm
import rasterio
from sklearn.metrics import precision_score, recall_score, f1_score
from datetime import datetime
from thop import profile, clever_format

os.environ["NO_ALBUMENTATIONS_UPDATE"] = "1"


class TeLU(nn.Module):
    def forward(self, x):
        exp_x = torch.exp(torch.clamp(x, max=2.0))
        return x * torch.tanh(exp_x)


def sobel_filter(device):
    sobel_x = torch.tensor(
        [[[[-1, 0, 1], [-2, 0, 2], [-1, 0, 1]]]],
        dtype=torch.float32,
        device=device
    )
    sobel_y = torch.tensor(
        [[[[-1, -2, -1], [0, 0, 0], [1, 2, 1]]]],
        dtype=torch.float32,
        device=device
    )
    return sobel_x, sobel_y


def boundary_loss(pred_logits, target_masks):
    device = pred_logits.device
    pred_probs = torch.sigmoid(pred_logits)

    if target_masks.dim() == 3:
        target_masks = target_masks.unsqueeze(1).float()
    else:
        target_masks = target_masks.float()

    sobel_x, sobel_y = sobel_filter(device)

    pred_grad_x = F.conv2d(pred_probs, sobel_x, padding=1)
    pred_grad_y = F.conv2d(pred_probs, sobel_y, padding=1)
    pred_edge = torch.sqrt(pred_grad_x ** 2 + pred_grad_y ** 2 + 1e-6)

    tgt_grad_x = F.conv2d(target_masks, sobel_x, padding=1)
    tgt_grad_y = F.conv2d(target_masks, sobel_y, padding=1)
    tgt_edge = torch.sqrt(tgt_grad_x ** 2 + tgt_grad_y ** 2 + 1e-6)

    return F.l1_loss(pred_edge, tgt_edge)


def dice_loss(pred_probs, targets, smooth=1.0):
    pred_flat = pred_probs.view(-1)
    targets_flat = targets.view(-1).float()
    intersection = (pred_flat * targets_flat).sum()
    return 1 - ((2.0 * intersection + smooth) / (pred_flat.sum() + targets_flat.sum() + smooth))


def compute_total_loss(pred_logits, targets, lambda_edge=0.1):
    pred_probs = torch.sigmoid(pred_logits)
    targets = targets.float()

    bce = F.binary_cross_entropy_with_logits(pred_logits, targets)
    dice = dice_loss(pred_probs, targets)
    edge = boundary_loss(pred_logits, targets)

    return bce + dice + lambda_edge * edge


def crop(tensor, target_tensor):
    target_size = target_tensor.size()[2:]
    tensor_size = tensor.size()[2:]
    delta_h = tensor_size[0] - target_size[0]
    delta_w = tensor_size[1] - target_size[1]

    return tensor[
        :,
        :,
        delta_h // 2: delta_h // 2 + target_size[0],
        delta_w // 2: delta_w // 2 + target_size[1]
    ]


class DynamicWeightGenerator(nn.Module):
    def __init__(self, in_channels_list, embed_dim):
        super().__init__()

        self.scale_evaluators = nn.ModuleList([
            nn.Sequential(
                nn.Conv2d(in_dim, embed_dim // 4, kernel_size=3, padding=1),
                TeLU(),
                nn.AdaptiveAvgPool2d(1),
                nn.Conv2d(embed_dim // 4, 1, kernel_size=1)
            )
            for in_dim in in_channels_list
        ])

        self.softmax = nn.Softmax(dim=1)

    def forward(self, features):
        scores = []

        for i, feat in enumerate(features):
            feat_align = F.interpolate(
                feat,
                size=features[0].shape[2:],
                mode="bilinear",
                align_corners=False
            )
            score = self.scale_evaluators[i](feat_align)
            scores.append(score)

        scores = torch.cat(scores, dim=1)
        weights = self.softmax(scores)

        return weights


class RemoteSensingDataset(Dataset):
    def __init__(
        self,
        image_dir,
        mask_dir,
        image_ext=".tif",
        mask_ext=".tif",
        transform=None,
        num_channels=3
    ):
        self.image_dir = image_dir
        self.mask_dir = mask_dir
        self.transform = transform
        self.image_ext = image_ext
        self.mask_ext = mask_ext
        self.num_channels = num_channels

        self.images = [
            f for f in os.listdir(image_dir)
            if f.endswith(image_ext)
        ]

        self.images.sort()

    def __len__(self):
        return len(self.images)

    def __getitem__(self, index):
        img_name = self.images[index]

        img_path = os.path.join(self.image_dir, img_name)

        mask_name = img_name.replace(
            self.image_ext,
            self.mask_ext
        )

        mask_path = os.path.join(
            self.mask_dir,
            mask_name
        )

        with rasterio.open(img_path) as src:
            image = src.read(
                range(1, self.num_channels + 1)
            ).astype(np.float32)

            image = np.transpose(image, (1, 2, 0))

            if image.shape[2] == 1:
                image = np.repeat(image, 3, axis=2)

            if image.shape[2] >= 3 and self.num_channels == 3:
                image = image[:, :, :3]

            im_min = float(np.min(image))
            im_max = float(np.max(image))

            if im_max - im_min > 1e-6:
                image = (image - im_min) / (im_max - im_min + 1e-6)
            else:
                image = np.clip(image, 0, 1)

            image = (image * 255.0).astype(np.uint8)

        with rasterio.open(mask_path) as src:
            mask = src.read(1).astype(np.float32)

            if np.max(mask) > 1:
                mask = mask / 255.0

        if self.transform is not None:
            augmented = self.transform(
                image=image,
                mask=mask
            )

            image = augmented["image"]
            mask = augmented["mask"]

        return image, mask


def get_transforms(train=True, img_size=256, num_channels=3):
    transforms = [
        A.Resize(
            height=img_size,
            width=img_size
        )
    ]

    if train:
        transforms += [
            A.Rotate(limit=35, p=0.8),
            A.HorizontalFlip(p=0.5),
            A.VerticalFlip(p=0.3),
            A.RandomBrightnessContrast(p=0.3)
        ]

    transforms += [
        A.Normalize(
            mean=[0.485, 0.456, 0.406] * (num_channels // 3),
            std=[0.229, 0.224, 0.225] * (num_channels // 3),
            max_pixel_value=255.0
        ),
        ToTensorV2()
    ]

    return A.Compose(transforms)


class OverlapPatchEmbed(nn.Module):
    def __init__(
        self,
        patch_size=7,
        stride=4,
        in_channels=3,
        embed_dim=768
    ):
        super().__init__()

        patch_size = (patch_size, patch_size)

        self.proj = nn.Conv2d(
            in_channels,
            embed_dim,
            kernel_size=patch_size,
            stride=stride,
            padding=(patch_size[0] // 2, patch_size[1] // 2)
        )

        self.norm = nn.LayerNorm(embed_dim)

    def forward(self, x):
        x = self.proj(x)
        _, _, H, W = x.shape

        x = x.flatten(2).transpose(1, 2)
        x = self.norm(x)

        return x, H, W


class EfficientSelfAttention(nn.Module):
    def __init__(
        self,
        dim,
        num_heads,
        qkv_bias=False,
        qk_scale=None,
        attn_drop=0.0,
        proj_drop=0.0,
        sr_ratio=1
    ):
        super().__init__()

        self.dim = dim
        self.num_heads = num_heads

        head_dim = dim // num_heads
        self.scale = qk_scale or head_dim ** -0.5

        self.q = nn.Linear(
            dim,
            dim,
            bias=qkv_bias
        )

        self.sr_ratio = sr_ratio

        if sr_ratio > 1:
            self.sr = nn.Conv2d(
                dim,
                dim,
                kernel_size=sr_ratio,
                stride=sr_ratio
            )
            self.norm = nn.LayerNorm(dim)

        self.kv = nn.Linear(
            dim,
            dim * 2,
            bias=qkv_bias
        )

        self.attn_drop = nn.Dropout(attn_drop)

        self.proj = nn.Linear(
            dim,
            dim
        )

        self.proj_drop = nn.Dropout(proj_drop)

    def forward(self, x, H, W):
        B, N, C = x.shape

        q = self.q(x).reshape(
            B,
            N,
            self.num_heads,
            C // self.num_heads
        ).permute(0, 2, 1, 3)

        if self.sr_ratio > 1:
            x_ = x.permute(0, 2, 1).reshape(B, C, H, W)
            x_ = self.sr(x_).reshape(B, C, -1).permute(0, 2, 1)
            x_ = self.norm(x_)

            kv = self.kv(x_).reshape(
                B,
                -1,
                2,
                self.num_heads,
                C // self.num_heads
            ).permute(2, 0, 3, 1, 4)

        else:
            kv = self.kv(x).reshape(
                B,
                -1,
                2,
                self.num_heads,
                C // self.num_heads
            ).permute(2, 0, 3, 1, 4)

        k, v = kv[0], kv[1]

        attn = (q @ k.transpose(-2, -1)) * self.scale
        attn = attn.softmax(dim=-1)
        attn = self.attn_drop(attn)

        x = (attn @ v).transpose(1, 2).reshape(B, N, C)
        x = self.proj(x)
        x = self.proj_drop(x)

        return x


class DropPath(nn.Module):
    def __init__(self, drop_prob=None):
        super().__init__()
        self.drop_prob = drop_prob

    def forward(self, x):
        if self.drop_prob == 0.0 or not self.training:
            return x

        keep_prob = 1 - self.drop_prob

        shape = (x.shape[0],) + (1,) * (x.ndim - 1)

        random_tensor = keep_prob + torch.rand(
            shape,
            dtype=x.dtype,
            device=x.device
        )

        random_tensor.floor_()

        output = x.div(keep_prob) * random_tensor

        return output


class DWConv(nn.Module):
    def __init__(self, dim=768):
        super().__init__()

        self.dwconv = nn.Conv2d(
            dim,
            dim,
            3,
            1,
            1,
            bias=True,
            groups=dim
        )

    def forward(self, x, H, W):
        B, N, C = x.shape

        x = x.transpose(1, 2).view(B, C, H, W)
        x = self.dwconv(x)
        x = x.flatten(2).transpose(1, 2)

        return x


class FFN(nn.Module):
    def __init__(
        self,
        in_features,
        hidden_feaures=None,
        out_features=None,
        act_layer=TeLU(),
        drop=0.0
    ):
        super().__init__()

        out_features = out_features or in_features
        hidden_feaures = hidden_feaures or in_features

        self.fc1 = nn.Linear(
            in_features,
            hidden_feaures
        )

        self.dwconv = DWConv(hidden_feaures)

        self.act = act_layer

        self.fc2 = nn.Linear(
            hidden_feaures,
            out_features
        )

        self.drop = nn.Dropout(drop)

    def forward(self, x, H, W):
        x = self.fc1(x)
        x = self.dwconv(x, H, W)
        x = self.act(x)
        x = self.drop(x)
        x = self.fc2(x)
        x = self.drop(x)

        return x


class Block(nn.Module):
    def __init__(
        self,
        dim,
        num_heads,
        mlp_ratio,
        qkv_bias=False,
        qk_scale=None,
        drop=0.0,
        attn_drop=0.0,
        drop_path=0.0,
        act_layer=TeLU(),
        norm_layer=nn.LayerNorm,
        sr_ratio=1
    ):
        super().__init__()

        self.norm1 = norm_layer(dim)

        self.attn = EfficientSelfAttention(
            dim=dim,
            num_heads=num_heads,
            qkv_bias=qkv_bias,
            qk_scale=qk_scale,
            attn_drop=attn_drop,
            proj_drop=drop,
            sr_ratio=sr_ratio
        )

        self.norm2 = norm_layer(dim)

        self.mlp = FFN(
            in_features=dim,
            hidden_feaures=int(dim * mlp_ratio),
            act_layer=act_layer,
            drop=drop
        )

        self.drop_path = DropPath(drop_path) if drop_path > 0.0 else nn.Identity()

    def forward(self, x, H, W):
        x = x + self.drop_path(
            self.attn(
                self.norm1(x),
                H,
                W
            )
        )

        x = x + self.drop_path(
            self.mlp(
                self.norm2(x),
                H,
                W
            )
        )

        return x


class MixVisionTransformer(nn.Module):
    def __init__(
        self,
        in_channels=3,
        num_classes=1000,
        embed_dims=[32, 64, 160, 256],
        num_heads=[1, 2, 4, 8],
        mlp_ratios=[4, 4, 4, 4],
        qkv_bias=False,
        qk_scale=None,
        drop_rate=0.0,
        attn_drop_rate=0.0,
        drop_path_rate=0.0,
        norm_layer=nn.LayerNorm,
        depths=[3, 4, 6, 3],
        sr_ratios=[8, 4, 2, 1]
    ):
        super().__init__()

        self.num_classes = num_classes
        self.depths = depths

        dpr = [
            x.item()
            for x in torch.linspace(
                0,
                drop_path_rate,
                sum(depths)
            )
        ]

        self.patch_embed1 = OverlapPatchEmbed(
            patch_size=7,
            stride=4,
            in_channels=in_channels,
            embed_dim=embed_dims[0]
        )

        cur = 0

        self.block1 = nn.ModuleList([
            Block(
                dim=embed_dims[0],
                num_heads=num_heads[0],
                mlp_ratio=mlp_ratios[0],
                qkv_bias=qkv_bias,
                qk_scale=qk_scale,
                drop=drop_rate,
                attn_drop=attn_drop_rate,
                drop_path=dpr[cur + i],
                norm_layer=norm_layer,
                sr_ratio=sr_ratios[0]
            )
            for i in range(depths[0])
        ])

        self.norm1 = norm_layer(embed_dims[0])

        self.patch_embed2 = OverlapPatchEmbed(
            patch_size=3,
            stride=2,
            in_channels=embed_dims[0],
            embed_dim=embed_dims[1]
        )

        cur += depths[0]

        self.block2 = nn.ModuleList([
            Block(
                dim=embed_dims[1],
                num_heads=num_heads[1],
                mlp_ratio=mlp_ratios[1],
                qkv_bias=qkv_bias,
                qk_scale=qk_scale,
                drop=drop_rate,
                attn_drop=attn_drop_rate,
                drop_path=dpr[cur + i],
                norm_layer=norm_layer,
                sr_ratio=sr_ratios[1]
            )
            for i in range(depths[1])
        ])

        self.norm2 = norm_layer(embed_dims[1])

        self.patch_embed3 = OverlapPatchEmbed(
            patch_size=3,
            stride=2,
            in_channels=embed_dims[1],
            embed_dim=embed_dims[2]
        )

        cur += depths[1]

        self.block3 = nn.ModuleList([
            Block(
                dim=embed_dims[2],
                num_heads=num_heads[2],
                mlp_ratio=mlp_ratios[2],
                qkv_bias=qkv_bias,
                qk_scale=qk_scale,
                drop=drop_rate,
                attn_drop=attn_drop_rate,
                drop_path=dpr[cur + i],
                norm_layer=norm_layer,
                sr_ratio=sr_ratios[2]
            )
            for i in range(depths[2])
        ])

        self.norm3 = norm_layer(embed_dims[2])

        self.patch_embed4 = OverlapPatchEmbed(
            patch_size=3,
            stride=2,
            in_channels=embed_dims[2],
            embed_dim=embed_dims[3]
        )

        cur += depths[2]

        self.block4 = nn.ModuleList([
            Block(
                dim=embed_dims[3],
                num_heads=num_heads[3],
                mlp_ratio=mlp_ratios[3],
                qkv_bias=qkv_bias,
                qk_scale=qk_scale,
                drop=drop_rate,
                attn_drop=attn_drop_rate,
                drop_path=dpr[cur + i],
                norm_layer=norm_layer,
                sr_ratio=sr_ratios[3]
            )
            for i in range(depths[3])
        ])

        self.norm4 = norm_layer(embed_dims[3])

    def forward(self, x):
        B = x.shape[0]
        outs = []

        x, H, W = self.patch_embed1(x)

        for blk in self.block1:
            x = blk(x, H, W)

        x = self.norm1(x)

        x = x.reshape(
            B,
            H,
            W,
            -1
        ).permute(0, 3, 1, 2).contiguous()

        outs.append(x)

        x, H, W = self.patch_embed2(x)

        for blk in self.block2:
            x = blk(x, H, W)

        x = self.norm2(x)

        x = x.reshape(
            B,
            H,
            W,
            -1
        ).permute(0, 3, 1, 2).contiguous()

        outs.append(x)

        x, H, W = self.patch_embed3(x)

        for blk in self.block3:
            x = blk(x, H, W)

        x = self.norm3(x)

        x = x.reshape(
            B,
            H,
            W,
            -1
        ).permute(0, 3, 1, 2).contiguous()

        outs.append(x)

        x, H, W = self.patch_embed4(x)

        for blk in self.block4:
            x = blk(x, H, W)

        x = self.norm4(x)

        x = x.reshape(
            B,
            H,
            W,
            -1
        ).permute(0, 3, 1, 2).contiguous()

        outs.append(x)

        return outs


class MLP(nn.Module):
    def __init__(
        self,
        input_dim=2048,
        embed_dim=768
    ):
        super().__init__()

        self.proj = nn.Linear(
            input_dim,
            embed_dim
        )

    def forward(self, x):
        x = x.flatten(2).transpose(1, 2)
        x = self.proj(x)

        return x


class ConvModule(nn.Module):
    def __init__(
        self,
        c1,
        c2,
        k=1,
        s=1,
        p=0,
        g=1,
        act=True
    ):
        super().__init__()

        self.conv = nn.Conv2d(
            c1,
            c2,
            k,
            s,
            p,
            groups=g,
            bias=False
        )

        self.bn = nn.BatchNorm2d(
            c2,
            eps=0.001,
            momentum=0.03
        )

        self.act = TeLU() if act is True else (
            act if isinstance(act, nn.Module) else nn.Identity()
        )

    def forward(self, x):
        return self.act(
            self.bn(
                self.conv(x)
            )
        )


class DualAttentionFusion(nn.Module):
    def __init__(self, in_channels):
        super().__init__()

        self.channel_att = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Conv2d(
                in_channels,
                in_channels // 8,
                kernel_size=1,
                bias=False
            ),
            TeLU(),
            nn.Conv2d(
                in_channels // 8,
                in_channels,
                kernel_size=1,
                bias=False
            ),
            nn.Sigmoid()
        )

        self.spatial_att = nn.Sequential(
            nn.Conv2d(
                2,
                1,
                kernel_size=7,
                padding=3,
                bias=False
            ),
            nn.Sigmoid()
        )

    def forward(self, x):
        ca = self.channel_att(x)
        x = x * ca

        avg_out = torch.mean(
            x,
            dim=1,
            keepdim=True
        )

        max_out, _ = torch.max(
            x,
            dim=1,
            keepdim=True
        )

        sa_input = torch.cat(
            [avg_out, max_out],
            dim=1
        )

        sa = self.spatial_att(sa_input)

        x = x * sa

        return x


class Decoder(nn.Module):
    def __init__(
        self,
        num_classes=2,
        in_channels=[32, 64, 160, 256],
        embedding_dim=768,
        dropout_ratio=0.1
    ):
        super().__init__()

        c1_in_channels, c2_in_channels, c3_in_channels, c4_in_channels = in_channels

        self.linear_c4 = MLP(
            input_dim=c4_in_channels,
            embed_dim=embedding_dim
        )

        self.linear_c3 = MLP(
            input_dim=c3_in_channels,
            embed_dim=embedding_dim
        )

        self.linear_c2 = MLP(
            input_dim=c2_in_channels,
            embed_dim=embedding_dim
        )

        self.linear_c1 = MLP(
            input_dim=c1_in_channels,
            embed_dim=embedding_dim
        )

        self.linear_fuse = ConvModule(
            c1=embedding_dim,
            c2=embedding_dim,
            k=1
        )

        self.linear_pred = nn.Conv2d(
            embedding_dim,
            num_classes,
            kernel_size=1
        )

        self.dropout = nn.Dropout2d(dropout_ratio)

    def forward(self, inputs):
        c1, c2, c3, c4 = inputs

        n, _, h, w = c4.shape

        _c4 = self.linear_c4(c4).permute(0, 2, 1).reshape(
            n,
            -1,
            c4.shape[2],
            c4.shape[3]
        )

        _c4 = F.interpolate(
            _c4,
            size=c1.size()[2:],
            mode="bilinear",
            align_corners=False
        )

        _c3 = self.linear_c3(c3).permute(0, 2, 1).reshape(
            n,
            -1,
            c3.shape[2],
            c3.shape[3]
        )

        _c3 = F.interpolate(
            _c3,
            size=c1.size()[2:],
            mode="bilinear",
            align_corners=False
        )

        _c2 = self.linear_c2(c2).permute(0, 2, 1).reshape(
            n,
            -1,
            c2.shape[2],
            c2.shape[3]
        )

        _c2 = F.interpolate(
            _c2,
            size=c1.size()[2:],
            mode="bilinear",
            align_corners=False
        )

        _c1 = self.linear_c1(c1).permute(0, 2, 1).reshape(
            n,
            -1,
            c1.shape[2],
            c1.shape[3]
        )

        _c = _c1 + _c2 + _c3 + _c4
        _c = self.linear_fuse(_c)
        x = self.dropout(_c)
        x = self.linear_pred(x)

        return x


class mit_b0(MixVisionTransformer):
    def __init__(self):
        super().__init__(
            embed_dims=[32, 64, 160, 256],
            num_heads=[1, 2, 5, 8],
            mlp_ratios=[4, 4, 4, 4],
            qkv_bias=True,
            norm_layer=nn.LayerNorm,
            depths=[2, 2, 2, 2],
            sr_ratios=[8, 4, 2, 1],
            drop_rate=0.0,
            drop_path_rate=0.1
        )


class SegFormerPro(nn.Module):
    def __init__(
        self,
        num_classes=21,
        phi="b0",
        pretrained=False
    ):
        super().__init__()

        self.in_channels = {
            "b0": [32, 64, 160, 256],
            "b1": [64, 128, 320, 512],
            "b2": [64, 128, 320, 512],
            "b3": [64, 128, 320, 512],
            "b4": [64, 128, 320, 512],
            "b5": [64, 128, 320, 512],
        }[phi]

        self.embedding_dim = {
            "b0": 256,
            "b1": 256,
            "b2": 768,
            "b3": 768,
            "b4": 768,
            "b5": 768,
        }[phi]

        if phi == "b0":
            self.mit = mit_b0()
        else:
            raise ValueError(f"Model phi version {phi} not implemented")

        self.decoder = Decoder(
            num_classes,
            self.in_channels,
            self.embedding_dim
        )

    def forward(self, inputs):
        H, W = inputs.size(2), inputs.size(3)

        x = self.mit(inputs)
        x = self.decoder(x)

        x = F.interpolate(
            x,
            size=(H, W),
            mode="bilinear",
            align_corners=True
        )

        return x


def print_model_complexity(model, device, img_size=512):
    model.eval()

    dummy_input = torch.randn(
        1,
        3,
        img_size,
        img_size
    ).to(device)

    with torch.no_grad():
        flops, params = profile(
            model,
            inputs=(dummy_input,),
            verbose=False
        )

    flops_str, params_str = clever_format(
        [flops, params],
        "%.3f"
    )

    print("\n==============================")
    print("Model Complexity")
    print("==============================")
    print(f"Input Size  : 3 × {img_size} × {img_size}")
    print(f"Params      : {params_str}")
    print(f"FLOPs       : {flops_str}")
    print(f"Params(M)   : {params / 1e6:.3f}")
    print(f"FLOPs(G)    : {flops / 1e9:.3f}")
    print("==============================\n")


def train_fn(loader, model, optimizer, scaler, device):
    model.train()

    loop = tqdm(
        loader,
        disable=not dist.get_rank() == 0
    )

    total_loss = 0

    for data, targets in loop:
        data = data.to(device)
        targets = targets.unsqueeze(1).float().to(device)

        optimizer.zero_grad()

        with torch.cuda.amp.autocast():
            preds = model(data)
            loss = compute_total_loss(
                preds,
                targets,
                lambda_edge=0.1
            )

        scaler.scale(loss).backward()
        scaler.unscale_(optimizer)

        torch.nn.utils.clip_grad_norm_(
            model.parameters(),
            max_norm=5.0
        )

        scaler.step(optimizer)
        scaler.update()

        total_loss += loss.item()

        if dist.get_rank() == 0:
            loop.set_postfix(loss=loss.item())

    return total_loss / len(loader)


def evaluate(loader, model, device):
    model.eval()

    total_intersection = 0
    total_union = 0

    all_preds = []
    all_targets = []

    with torch.no_grad():
        for x, y in loader:
            x = x.to(device)
            y = y.to(device).unsqueeze(1)

            with torch.cuda.amp.autocast():
                preds = torch.sigmoid(model(x))

            preds = (preds > 0.5).float()

            intersection = (preds * y).sum(dim=(1, 2, 3))
            union = (preds + y).sum(dim=(1, 2, 3)) - intersection

            total_intersection += intersection.sum().item()
            total_union += union.sum().item()

            all_preds.append(preds.detach().cpu())
            all_targets.append(y.detach().cpu())

    all_preds = torch.cat(all_preds).numpy().flatten()
    all_targets = torch.cat(all_targets).numpy().flatten()

    precision = precision_score(
        all_targets,
        all_preds,
        zero_division=0
    )

    recall = recall_score(
        all_targets,
        all_preds,
        zero_division=0
    )

    f1 = f1_score(
        all_targets,
        all_preds,
        zero_division=0
    )

    iou = (total_intersection + 1e-8) / (
        total_union + 1e-8
    )

    if dist.get_rank() == 0:
        print(
            f"Precision: {precision:.4f}, "
            f"Recall: {recall:.4f}, "
            f"F1: {f1:.4f}, "
            f"IoU: {iou:.4f}"
        )

    return {
        "precision": precision,
        "recall": recall,
        "f1": f1,
        "iou": iou
    }


def setup_ddp(rank, world_size, port=29501):
    os.environ["MASTER_ADDR"] = "localhost"
    os.environ["MASTER_PORT"] = str(port)
    os.environ["NCCL_TIMEOUT"] = "300"

    dist.init_process_group(
        "nccl",
        rank=rank,
        world_size=world_size
    )

    torch.cuda.set_device(rank)


def cleanup_ddp():
    dist.destroy_process_group()


def ddp_main(rank, world_size):
    setup_ddp(
        rank,
        world_size,
        port=29501
    )

    device = torch.device(f"cuda:{rank}")

    config = {
        "image_dir": "/data/home/zwz/python/SegNetWater/train_samples/img",
        "mask_dir": "/data/home/zwz/python/SegNetWater/train_samples/mask",
        "val_image_dir": "/data/home/zwz/python/SegNetWater/test_samples/img",
        "val_mask_dir": "/data/home/zwz/python/SegNetWater/test_samples/mask",
        "test_image_dir": "",
        "test_mask_dir": "",

        "image_ext": ".tif",
        "mask_ext": ".tif",
        "num_channels": 3,
        "img_size": 512,
        "batch_size": 16,
        "learning_rate": 1e-6,
        "num_epochs": 1,

        "save_dir": "/data/home/zwz/python/SegNetWater/DWFseg/result_ablation_study"
    }

    model = SegFormerPro(
        num_classes=1,
        phi="b0"
    ).to(device)

    if rank == 0:
        print_model_complexity(
            model,
            device,
            img_size=config["img_size"]
        )

    for name, module in model.named_modules():
        for param_name, param in module.named_parameters(recurse=False):
            if param is not None and not param.data.is_contiguous():
                param.data = param.data.contiguous()

    model = nn.parallel.DistributedDataParallel(
        model,
        device_ids=[rank],
        find_unused_parameters=True
    )

    train_transform = get_transforms(
        True,
        config["img_size"],
        config["num_channels"]
    )

    val_transform = get_transforms(
        False,
        config["img_size"],
        config["num_channels"]
    )

    train_dataset = RemoteSensingDataset(
        config["image_dir"],
        config["mask_dir"],
        transform=train_transform,
        image_ext=config["image_ext"],
        mask_ext=config["mask_ext"],
        num_channels=config["num_channels"]
    )

    val_dataset = RemoteSensingDataset(
        config["val_image_dir"],
        config["val_mask_dir"],
        transform=val_transform,
        image_ext=config["image_ext"],
        mask_ext=config["mask_ext"],
        num_channels=config["num_channels"]
    )

    train_sampler = DistributedSampler(
        train_dataset,
        num_replicas=world_size,
        rank=rank
    )

    train_loader = DataLoader(
        train_dataset,
        batch_size=config["batch_size"],
        sampler=train_sampler,
        num_workers=2,
        pin_memory=True
    )

    val_loader = DataLoader(
        val_dataset,
        batch_size=8,
        shuffle=False,
        num_workers=2
    )

    optimizer = optim.Adam(
        model.parameters(),
        lr=config["learning_rate"],
        weight_decay=5e-5
    )

    scaler = torch.cuda.amp.GradScaler()

    best_val_loss = float("inf")
    current_time = datetime.now().strftime("%Y%m%d_%H%M%S")

    os.makedirs(
        config["save_dir"],
        exist_ok=True
    )

    for epoch in range(config["num_epochs"]):
        train_sampler.set_epoch(epoch)

        if rank == 0:
            print(f"\n📘 Epoch [{epoch + 1}/{config['num_epochs']}]")

        train_loss = train_fn(
            train_loader,
            model,
            optimizer,
            scaler,
            device
        )

        if rank == 0:
            print(f"Train Loss: {train_loss:.4f}")

            model.eval()
            val_loss = 0.0

            with torch.no_grad():
                for x, y in val_loader:
                    x = x.to(device)
                    y = y.unsqueeze(1).float().to(device)

                    with torch.cuda.amp.autocast():
                        preds = model(x)
                        loss = compute_total_loss(
                            preds,
                            y,
                            lambda_edge=0.1
                        )

                    val_loss += loss.item()

            avg_val_loss = val_loss / len(val_loader)

            print(f"Val Loss: {avg_val_loss:.4f}")

            if avg_val_loss < best_val_loss:
                best_val_loss = avg_val_loss

                save_path = os.path.join(
                    config["save_dir"],
                    f"ChaoFen5_segformerpro_best_model_{current_time}_all_wu.pth"
                )

                torch.save(
                    model.state_dict(),
                    save_path
                )

                print(
                    f"✅ Best model saved with Val_loss "
                    f"{best_val_loss:.4f}"
                )

    cleanup_ddp()


if __name__ == "__main__":
    world_size = torch.cuda.device_count()

    print(
        f"🚀 Launching DDP training with {world_size} GPUs"
    )

    mp.spawn(
        ddp_main,
        args=(world_size,),
        nprocs=world_size,
        join=True
    )