"""Global image embeddings from a CNN (ResNet) or a ViT (DINOv2), compared with cosine similarity.

Needs torch / torchvision. run_eval imports this module lazily, so the classical methods
and the baselines run without them.

`load_checkpoint` accepts torchvision / timm ImageNet checkpoints and the fine-tuned GeM networks of
cnnimageretrieval-pytorch, and refuses a file that does not cover the network.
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
    """ResNet trunk -> global pooling (GAP or GeM) -> L2 norm.

    The attribute names (features / pool) follow Radenovic's cnnimageretrieval-pytorch
    so that its released checkpoints can be loaded with `load_checkpoint`.
    """

    def __init__(self, arch: str = "resnet50", pool: str = "gem", pretrained: bool = True):
        super().__init__()
        trunk = getattr(torchvision.models, arch)(weights="IMAGENET1K_V1" if pretrained else None)
        self.features = nn.Sequential(*list(trunk.children())[:-2])      # drop avgpool + fc
        self.pool = GeM() if pool == "gem" else nn.AdaptiveAvgPool2d(1)
        self.lw = self.whiten = None          # whiten: end-to-end layer of the "-w" checkpoints, added on loading

    def forward(self, x):
        v = F.normalize(self.pool(self.features(x)).flatten(1), dim=-1)
        return v if self.whiten is None else F.normalize(self.whiten(v), dim=-1)


class DINOv2Net(nn.Module):
    """DINOv2 ViT (self-supervised); the class token is the global descriptor."""

    def __init__(self, name: str = "dinov2_vitb14"):
        super().__init__()
        self.model = torch.hub.load("facebookresearch/dinov2:main", name, skip_validation=True, trust_repo=True)

    def forward(self, x):
        return F.normalize(self.model(x), dim=-1)


def load_checkpoint(net: nn.Module, path: str) -> None:
    """Load a state dict into a ResNetNet; stop if any trunk weight is missing (it would stay random)."""
    ckpt = torch.load(path, map_location="cpu", weights_only=False)   # only load files you trust
    state = ckpt.get("state_dict", ckpt) if isinstance(ckpt, dict) else ckpt
    trunk = {"conv1": 0, "bn1": 1, "layer1": 4, "layer2": 5, "layer3": 6, "layer4": 7}   # torchvision names
    renamed = {}
    for k, v in state.items():
        head, _, rest = k.partition(".")
        renamed[f"features.{trunk[head]}.{rest}" if head in trunk else k] = v
    if "whiten.weight" in renamed and net.whiten is None:
        rows, cols = renamed["whiten.weight"].shape
        net.whiten = nn.Linear(cols, rows)
    missing, unexpected = net.load_state_dict(renamed, strict=False)
    missing = [k for k in missing if k != "pool.p" and not k.endswith("num_batches_tracked")]
    unexpected = [k for k in unexpected if not k.startswith("fc.")]
    if missing:
        raise ValueError(f"{path} does not fit the network, missing: {missing[:6]} ({len(missing)} in total)")
    print(f"checkpoint {path}: loaded, {len(unexpected)} unused keys {unexpected[:6]}")
    lw = (ckpt.get("meta") or {}).get("Lw") if isinstance(ckpt, dict) else None
    if lw:                                      # whitening learned after training: v -> P (v - m)
        table = lw.get("retrieval-SfM-120k") or next(iter(lw.values()))
        table = table.get("ss", table)
        net.lw = (torch.as_tensor(table["m"]).float().flatten(), torch.as_tensor(table["P"]).float())
        print("  learned whitening found in the checkpoint (used with --whiten)")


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
            self.net = ResNetNet(pool="gem" if kind == "resnet-gem" else "avg", pretrained=weights is None)
            if weights:
                load_checkpoint(self.net, weights)
            if whiten and self.net.lw is None:
                raise ValueError("--whiten needs a checkpoint that contains learned whitening")
        elif kind == "dinov2":
            self.net, self.multiple = DINOv2Net(dinov2_name), 14
        else:
            raise ValueError(f"unknown embedding method: {kind}")
        self.net.eval().to(self.device)
        self.lw = tuple(t.to(self.device) for t in self.net.lw) if whiten else None
        self.mean = torch.tensor(IMAGENET_MEAN, device=self.device).view(1, 3, 1, 1)
        self.std = torch.tensor(IMAGENET_STD, device=self.device).view(1, 3, 1, 1)

    @torch.no_grad()
    def embed(self, img_bgr: np.ndarray) -> np.ndarray:
        rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)
        acc = 0
        for s in self.scales:                      # multi-scale: sum of per-scale unit vectors
            x = _resize(rgb, int(round(self.image_size * s)), self.multiple)
            t = torch.from_numpy(x).permute(2, 0, 1).float().div_(255.0).unsqueeze(0).to(self.device)
            v = self.net((t - self.mean) / self.std)
            if self.lw is not None:
                v = F.normalize((v - self.lw[0]) @ self.lw[1].T, dim=-1)
            acc = acc + v
        return F.normalize(acc, dim=-1)[0].cpu().numpy().astype(np.float32)

    def warmup(self) -> None:
        """One dummy forward pass so model loading / CUDA start-up does not pollute the timings."""
        self.embed(np.zeros((self.image_size, self.image_size, 3), np.uint8))
