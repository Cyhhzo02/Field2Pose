"""Train Field2Pose with the benchmark-specific recipe."""

import argparse
import math
from pathlib import Path

import torch
from tqdm import tqdm

from provider.loaders import training_loaders
from utils.config import load_config
from utils.runtime import add_model_arguments, build_model, seed_everything


MODEL_INPUTS = ("rgb", "pts", "choose", "category_label")
SUPERVISION = ("rotation_label", "translation_label", "size_label", "pc_mask")


def build_scheduler(optimizer, cfg):
    def factor(step):
        warmup = min(1.0, step / cfg.warmup_iters)
        warmup = cfg.warmup_factor * (1 - warmup) + warmup
        cosine = 0.5 * (1.0 + math.cos(math.pi * step / cfg.max_iters))
        return warmup * cosine

    return torch.optim.lr_scheduler.LambdaLR(optimizer, factor)


def batch_loss(model, criterion, batches, device, epoch):
    inputs = {
        key: torch.cat([batch[key] for batch in batches]).to(device) for key in MODEL_INPUTS
    }
    endpoints = model(inputs, epoch)
    endpoints["pts"] = inputs["pts"]
    lengths = [len(batch["pts"]) for batch in batches]
    total = sum(lengths)
    start = 0
    losses = []
    for batch, count in zip(batches, lengths):
        supervision = {key: batch[key].to(device) for key in SUPERVISION}
        for key, value in endpoints.items():
            if torch.is_tensor(value):
                if value.ndim > 0 and value.size(0) == total:
                    value = value[start : start + count]
                supervision[key] = value
        losses.append(criterion(supervision, epoch)["loss_all"] * count)
        start += count
    return sum(losses) / total


def train(cfg, args):
    from model.loss import SemanticCanonicalRelationLoss

    device = torch.device(args.device)
    if device.type != "cuda" or not torch.cuda.is_available():
        raise RuntimeError("Training requires a CUDA device and the PointNet++ extension.")
    output = args.output.resolve()
    output.parent.mkdir(parents=True, exist_ok=True)
    if output.exists():
        raise FileExistsError(output)

    seed_everything(cfg.rd_seed)
    model = build_model(cfg, args.dino_repo).to(device)
    criterion = SemanticCanonicalRelationLoss(cfg.loss).to(device)
    if getattr(cfg, "deterministic_post_model_reseed", False):
        seed_everything(cfg.rd_seed)
    loaders = training_loaders(cfg, args.workers)
    if not all(len(loader) for loader in loaders):
        raise ValueError("The training dataset is smaller than one full batch.")
    optimizer = torch.optim.Adam(
        model.parameters(), lr=cfg.optimizer.lr, weight_decay=cfg.optimizer.weight_decay
    )
    scheduler = build_scheduler(optimizer, cfg.lr_scheduler)

    # Initialize the epoch inventory before entering the training loop.
    for loader in loaders:
        loader.dataset.reset()
    model.train()
    for epoch in range(1, cfg.max_epoch + 1):
        for loader in loaders:
            loader.dataset.reset()
        progress = tqdm(zip(*loaders), total=min(map(len, loaders)), desc=f"Epoch {epoch}")
        for batches in progress:
            optimizer.zero_grad()
            loss = batch_loss(model, criterion, batches, device, epoch)
            if not torch.isfinite(loss):
                raise FloatingPointError(f"Invalid loss at epoch {epoch}")
            loss.backward()
            optimizer.step()
            scheduler.step()
            progress.set_postfix(loss=f"{loss.item():.4f}")

    temporary = output.with_suffix(output.suffix + ".tmp")
    torch.save(
        {name: tensor.cpu() for name, tensor in model.state_dict().items()}, temporary
    )
    temporary.replace(output)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    add_model_arguments(parser)
    parser.add_argument("--output", type=Path, required=True, help="Output model weights")
    args = parser.parse_args()
    train(load_config(args.config, args.data_root), args)


if __name__ == "__main__":
    main()
