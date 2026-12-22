"""Global image embeddings from a CNN (ResNet) or a ViT (DINOv2), compared with cosine similarity.

Needs torch / torchvision. run_eval imports this module lazily, so the classical methods
and the baselines run without them.

NOTE: written for the project but not yet run on real data (no torch in the authoring sandbox).
Check the printout of `load_checkpoint` when loading fine-tuned weights.
"""
from __future__ import annotations

import cv2
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision

IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)


class GeM(nn.Module):
    """Generalized-mean pooling (Radenovic et al., TPAMI 2018); p = 1 is average pooling."""

    def __init__(self, p: float = 3.0, eps: float = 1e-6):
        super().__init__()
        self.p = nn.Parameter(torch.ones(1) * p)
        self.eps = eps

    def forward(self, x):
        return F.avg_pool2d(x.clamp(min=self.eps).pow(self.p), x.shape[-2:]).pow(1.0 / self.p)


class ResNetNet(nn.Module):
    """ResNet trunk -> global pooling (GAP or GeM) -> L2 norm [-> learned whitening -> L2 norm].

    The attribute names (features / pool / whiten) follow Radenovic's cnnimageretrieval-pytorch
    so that its released checkpoints can be loaded with `load_checkpoint`.
    """

    def __init__(self, arch: str = "resnet50", pool: str = "gem", pretrained: bool = True, whiten: bool = False):
        super().__init__()
        trunk = getattr(torchvision.models, arch)(weights="IMAGENET1K_V1" if pretrained else None)
        self.features = nn.Sequential(*list(trunk.children())[:-2])      # drop avgpool + fc
        self.pool = GeM() if pool == "gem" else nn.AdaptiveAvgPool2d(1)
        dim = trunk.fc.in_features
        self.whiten = nn.Linear(dim, dim, bias=True) if whiten else None

    def forward(self, x):
        v = F.normalize(self.pool(self.features(x)).flatten(1), dim=-1)
        if self.whiten is not None:
            v = F.normalize(self.whiten(v), dim=-1)
        return v


class DINOv2Net(nn.Module):
    """DINOv2 ViT (self-supervised); the class token is the global descriptor."""

    def __init__(self, name: str = "dinov2_vitb14"):
        super().__init__()
        self.model = torch.hub.load("facebookresearch/dinov2", name)

    def forward(self, x):
        return F.normalize(self.model(x), dim=-1)


def load_checkpoint(net: nn.Module, path: str) -> None:
    """Load a state dict (e.g. a fine-tuned GeM network) and report mismatching keys."""
    ckpt = torch.load(path, map_location="cpu", weights_only=False)   # only load files you trust
    state = ckpt.get("state_dict", ckpt) if isinstance(ckpt, dict) else ckpt
    missing, unexpected = net.load_state_dict(state, strict=False)
    print(f"checkpoint {path}: {len(missing)} missing, {len(unexpected)} unexpected keys")
    if missing or unexpected:
        print("  missing:", missing[:6], "| unexpected:", unexpected[:6])


def _resize(rgb: np.ndarray, long_side: int, multiple: int = 1) -> np.ndarray:
    """Resize so the longer side is ~long_side and both sides are multiples of `multiple` (ViT patch size)."""
    h, w = rgb.shape[:2]
    s = long_side / max(h, w)
    nh = max(multiple, int(round(h * s / multiple)) * multiple)
    nw = max(multiple, int(round(w * s / multiple)) * multiple)
    return cv2.resize(rgb, (nw, nh), interpolation=cv2.INTER_AREA if s < 1 else cv2.INTER_LINEAR)


class Embedder:
    """kind: 'resnet-gap' | 'resnet-gem' | 'dinov2'. embed() maps a BGR image to an L2-normalised vector."""

    def __init__(self, kind: str, image_size: int = 512, device: str | None = None, weights: str | None = None,
                 dinov2_name: str = "dinov2_vitb14", scales=(1.0,), whiten: bool = False):
        self.device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
        self.image_size, self.scales, self.multiple = image_size, tuple(scales), 1
        if kind in ("resnet-gap", "resnet-gem"):
            self.net = ResNetNet(pool="gem" if kind == "resnet-gem" else "avg",
                                 pretrained=weights is None, whiten=whiten)
            if weights:
                load_checkpoint(self.net, weights)
        elif kind == "dinov2":
            self.net, self.multiple = DINOv2Net(dinov2_name), 14
        else:
            raise ValueError(f"unknown embedding method: {kind}")
        self.net.eval().to(self.device)
        self.mean = torch.tensor(IMAGENET_MEAN, device=self.device).view(1, 3, 1, 1)
        self.std = torch.tensor(IMAGENET_STD, device=self.device).view(1, 3, 1, 1)

    @torch.no_grad()
    def embed(self, img_bgr: np.ndarray) -> np.ndarray:
        rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)
        acc = 0
        for s in self.scales:                      # multi-scale: sum of per-scale unit vectors
            x = _resize(rgb, int(round(self.image_size * s)), self.multiple)
            t = torch.from_numpy(x).permute(2, 0, 1).float().div_(255.0).unsqueeze(0).to(self.device)
            acc = acc + self.net((t - self.mean) / self.std)
        return F.normalize(acc, dim=-1)[0].cpu().numpy().astype(np.float32)

    def warmup(self) -> None:
        """One dummy forward pass so model loading / CUDA start-up does not pollute the timings."""
        self.embed(np.zeros((self.image_size, self.image_size, 3), np.uint8))
