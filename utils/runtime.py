"""Shared model loading and command-line settings."""

import argparse
import inspect
import random
from pathlib import Path

import numpy as np
import torch

from utils.config import ROOT


def seed_everything(seed, *, numpy=True):
    random.seed(seed)
    if numpy:
        np.random.seed(seed)
    torch.manual_seed(seed)


def add_model_arguments(parser: argparse.ArgumentParser):
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--data-root", type=Path)
    parser.add_argument("--dino-repo", type=Path, default=ROOT / "third_party" / "dinov2")
    parser.add_argument("--workers", type=int, help="Override the number of loader workers")
    parser.add_argument("--device", default="cuda")


def build_model(cfg, dino_repo, *, checkpoint=None):
    from model.field2pose import Field2Pose

    dino_repo = dino_repo.resolve()
    if not (dino_repo / "hubconf.py").is_file():
        raise FileNotFoundError(f"DINOv2 source missing at {dino_repo}. Run scripts/setup_dinov2.sh.")
    model = Field2Pose(cfg.pose_net, dino_repo=dino_repo, pretrained_rgb=checkpoint is None)
    if checkpoint is not None:
        options = {"weights_only": True} if "weights_only" in inspect.signature(torch.load).parameters else {}
        state = torch.load(checkpoint, map_location="cpu", **options)
        model.load_state_dict(state, strict=True)
    return model
