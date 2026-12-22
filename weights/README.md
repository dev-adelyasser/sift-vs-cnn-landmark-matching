# Network weights

| File | What | Source |
| --- | --- | --- |
| `resnet50_a1_0.pth` | ResNet-50 trained on ImageNet (timm "A1" recipe), used for GAP and GeM | <https://github.com/huggingface/pytorch-image-models/releases/download/v0.1-rsb-weights/resnet50_a1_0-14fe96d1.pth> |
| `gem_finetuned.pth` | ResNet-50 + GeM fine-tuned for landmark retrieval (optional) | a checkpoint listed in <https://github.com/filipradenovic/cnnimageretrieval-pytorch> |

DINOv2 is downloaded by `torch.hub` on first use. Without `--weights`, the ResNet methods download torchvision's `IMAGENET1K_V1`.
