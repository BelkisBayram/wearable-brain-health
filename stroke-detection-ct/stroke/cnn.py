"""A small CNN (pretrained ResNet-18) that reads HU slices and outputs P(stroke).

Images are kept as HU + 200, so that zero means -200 HU, the value used for padding: then
rotating or shifting an image fills the empty corners with the same "air" as everywhere else.
"""
import math
import time
from pathlib import Path

import cv2
import numpy as np
import timm
import torch
import torch.nn.functional as F

from stroke.hu import HU_RANGE, WINDOWS

OFFSET = -HU_RANGE[0]
WEIGHTS_URL = ("https://github.com/huggingface/pytorch-image-models/releases/download/"
               "v0.1-rsb-weights/resnet18_a1_0-d63eafa0.pth")
WEIGHTS_SHA256_PREFIX = "d63eafa0"
IMAGENET_MEAN = torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1)
IMAGENET_STD = torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1)


def shrink(hu, size):
    """(N, 256, 256) HU -> (N, size, size) float16 tensor of HU + 200."""
    out = np.stack([cv2.resize(h.astype(np.float32), (size, size), interpolation=cv2.INTER_AREA)
                    for h in hu])
    return torch.from_numpy(out + OFFSET).half()


def windows(x):
    """(N, H, W) HU + 200 -> (N, 3, H, W): three contrast settings, then ImageNet scaling."""
    hu = x.float().unsqueeze(1) - OFFSET
    out = torch.cat([((hu - level) / width + 0.5).clamp(0, 1) for level, width in WINDOWS], 1)
    return (out - IMAGENET_MEAN) / IMAGENET_STD


def augment(x, generator, max_degrees=10, max_shift=0.05, scale=(0.9, 1.1)):
    """Random left-right flip, rotation, shift and zoom of a batch (N, H, W)."""
    n = len(x)
    angle = (torch.rand(n, generator=generator) * 2 - 1) * math.radians(max_degrees)
    zoom = scale[0] + torch.rand(n, generator=generator) * (scale[1] - scale[0])
    flip = torch.where(torch.rand(n, generator=generator) < 0.5, -1.0, 1.0)
    shift = (torch.rand(n, 2, generator=generator) * 2 - 1) * max_shift * 2
    cos, sin = torch.cos(angle) / zoom, torch.sin(angle) / zoom
    theta = torch.stack([torch.stack([cos * flip, -sin, shift[:, 0]], 1),
                         torch.stack([sin * flip, cos, shift[:, 1]], 1)], 1)
    grid = F.affine_grid(theta, (n, 1, *x.shape[1:]), align_corners=False)
    return F.grid_sample(x.float().unsqueeze(1), grid, align_corners=False).squeeze(1)


def build_model(weights=None):
    """ResNet-18 with one output. `weights`: path to the ImageNet file (None = random start)."""
    model = timm.create_model("resnet18", pretrained=False, num_classes=1)
    if weights is not None:
        state = torch.load(weights, map_location="cpu")
        state = {k: v for k, v in state.items() if not k.startswith("fc.")}
        missing, unexpected = model.load_state_dict(state, strict=False)
        assert set(missing) == {"fc.weight", "fc.bias"} and not unexpected
    return model.to(memory_format=torch.channels_last)


def download_weights(folder):
    """Fetch the ImageNet weights, check their hash and re-save them as plain tensors.

    The release file uses an old format that torch.load can only open with weights_only=False.
    That is done only after the SHA-256 matches the one in the file name (timm's convention).
    """
    folder = Path(folder)
    out = folder / "resnet18_imagenet.pt"
    if out.exists():
        return out
    folder.mkdir(parents=True, exist_ok=True)
    raw = folder / Path(WEIGHTS_URL).name
    torch.hub.download_url_to_file(WEIGHTS_URL, str(raw), hash_prefix=WEIGHTS_SHA256_PREFIX,
                                   progress=False)
    state = torch.load(raw, map_location="cpu", weights_only=False)
    assert all(isinstance(v, torch.Tensor) for v in state.values())
    torch.save(state, out)
    return out


@torch.no_grad()
def predict(model, x, batch=128):
    """P(stroke) for every image in x (N, H, W)."""
    model.eval()
    out = [torch.sigmoid(model(windows(x[i:i + batch]).contiguous(
        memory_format=torch.channels_last))).squeeze(1) for i in range(0, len(x), batch)]
    return torch.cat(out).numpy()


def train(model, x, y, epochs, batch=32, lr=3e-4, seed=0, after_epoch=None, log=print):
    """Plain fine-tuning: AdamW, one-cycle learning rate, binary cross-entropy, a fixed number of
    epochs (no early stopping). Returns one dictionary per epoch."""
    generator = torch.Generator().manual_seed(seed)
    torch.manual_seed(seed)
    y = torch.as_tensor(y, dtype=torch.float32)
    steps = epochs * math.ceil(len(x) / batch)
    optimiser = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    schedule = torch.optim.lr_scheduler.OneCycleLR(optimiser, lr, total_steps=steps, pct_start=0.1)
    history = []
    for epoch in range(epochs):
        model.train()
        start, total = time.time(), 0.0
        for i in torch.randperm(len(x), generator=generator).split(batch):
            images = windows(augment(x[i], generator)).contiguous(memory_format=torch.channels_last)
            loss = F.binary_cross_entropy_with_logits(model(images).squeeze(1), y[i])
            optimiser.zero_grad()
            loss.backward()
            optimiser.step()
            schedule.step()
            total += loss.item() * len(i)
        info = {"epoch": epoch + 1, "train_loss": round(total / len(x), 4),
                "minutes": round((time.time() - start) / 60, 2)}
        if after_epoch is not None:
            info |= after_epoch(model)
        log(info)
        history.append(info)
    return history
