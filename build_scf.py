"""Build a semantic canonical field from the benchmark training split."""
import argparse
import os
import tempfile
from pathlib import Path

import torch
import torch.nn.functional as F
from tqdm import tqdm

from provider.canonical_sites import canonical_sites
from provider.loaders import training_loaders
from utils.config import load_config
from utils.runtime import add_model_arguments, seed_everything


def training_batches(loaders, keys, device, desc):
    for loader in loaders:
        loader.dataset.reset()
    batches = zip(*loaders)
    for parts in tqdm(batches, total=min(map(len, loaders)), desc=desc):
        yield {
            key: (parts[0][key] if len(parts) == 1 else torch.cat([part[key] for part in parts])).to(device)
            for key in keys
        }


def point_descriptors(encoder, rgb, choose):
    # Upsample in small batches to bound memory at the crop resolution.
    features = []
    height, width = rgb.shape[-2:]
    patch = encoder.patch_size
    for images, indices in zip(rgb.split(4), choose.split(4)):
        tokens = encoder.forward_features(images)["x_prenorm"][:, 1:]
        grid = tokens.transpose(1, 2).reshape(len(images), -1, height // patch, width // patch)
        pixels = F.interpolate(grid, size=(height, width), mode="bilinear", align_corners=False).flatten(2)
        features.append(pixels.gather(2, indices.long()[:, None].expand(-1, pixels.size(1), -1)).transpose(1, 2))
    return torch.cat(features)


def fit_pca(loaders, encoder, device, categories, recipe, dim):
    remaining = [recipe.points_per_category] * categories
    samples = []
    for batch in training_batches(loaders, ("rgb", "choose", "category_label"), device, "Fitting PCA"):
        features = point_descriptors(encoder, batch["rgb"], batch["choose"])
        for points, category in zip(features, batch["category_label"].flatten().tolist()):
            if not 0 <= category < categories:
                raise ValueError(f"Invalid training category {category}")
            count = min(recipe.points_per_instance, remaining[category], len(points))
            if count:
                indices = torch.randperm(len(points), device=device)[:count]
                samples.append(points[indices].cpu())
                remaining[category] -= count
        if not any(remaining):
            break
    if any(remaining):
        raise ValueError(f"Insufficient training descriptors for the configured PCA quotas: {remaining}")
    samples = torch.cat(samples).to(device)
    mean = samples.mean(0)
    samples -= mean
    if min(samples.shape) < dim:
        raise ValueError(f"PCA requires at least {dim} samples and input dimensions")
    _, _, basis = torch.pca_lowrank(samples, q=dim, center=False)
    return mean, basis


def accumulate(batch, features, sites, sums, squares, counts):
    scale = batch["size_label"].norm(dim=1).view(-1, 1, 1)
    points = ((batch["pts"] - batch["translation_label"][:, None]) / (scale + 1e-8)) @ batch["rotation_label"]
    labels = batch["category_label"].flatten()
    for category in labels.unique().tolist():
        if not 0 <= category < len(sites):
            raise ValueError(f"Invalid training category {category}")
        selected = labels == category
        distances = torch.cdist(points[selected].reshape(-1, 3), sites[category])
        distance, index = distances.topk(8, largest=False)
        weights = (-distance.square() / 0.03).exp().reshape(-1, 1)
        index = index.flatten()
        descriptors = features[selected].reshape(-1, features.size(-1)).repeat_interleave(8, dim=0)
        sums[category].index_add_(0, index, weights * descriptors)
        squares[category].index_add_(0, index, weights * descriptors.square())
        counts[category].index_add_(0, index, weights.flatten())


def finalize(sites, sums, squares, counts):
    denominator = counts.clamp_min(1e-6).unsqueeze(-1)
    mean = sums / denominator
    variance = (squares / denominator - mean.square()).clamp_min(0).mean(-1)
    prototypes = F.normalize(mean, dim=-1)
    for category, weights in enumerate(counts):
        filled = weights > 0
        if not filled.any():
            raise ValueError(f"No training observations for category {category}")
        if not filled.all():
            distances = torch.cdist(sites[category, ~filled], sites[category, filled])
            prototypes[category, ~filled] = prototypes[category, filled][distances.argmin(dim=1)]
    occupancy = counts / counts.amax(dim=1, keepdim=True)
    support = (-variance / 0.1).exp() * occupancy.sqrt()
    field = {"prior_pos": sites.cpu(), "prior_sem": prototypes.cpu(), "prior_rho": support.cpu()}
    if any(not value.isfinite().all() for value in field.values()):
        raise ValueError("Non-finite values in the semantic canonical field")
    return field


@torch.inference_mode()
def build_field(loaders, encoder, sites, recipe, dim):
    device = sites.device
    mean, basis = fit_pca(loaders, encoder, device, len(sites), recipe, dim)
    sums = sites.new_zeros((*sites.shape[:2], dim))
    squares = torch.zeros_like(sums)
    counts = sites.new_zeros(sites.shape[:2])
    keys = ("rgb", "choose", "category_label", "pts", "size_label", "translation_label", "rotation_label")
    for batch in training_batches(loaders, keys, device, "Building SCF"):
        raw = point_descriptors(encoder, batch["rgb"], batch["choose"])
        features = F.normalize((raw - mean) @ basis, dim=-1)
        accumulate(batch, features, sites, sums, squares, counts)
    return finalize(sites, sums, squares, counts)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    add_model_arguments(parser)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    cfg = load_config(args.config, args.data_root)
    seed_everything(cfg.rd_seed)
    data, recipe = cfg.train_dataset, cfg.scf_build
    for name in ("num_workers", "syn_num_workers", "real_num_workers"):
        if hasattr(recipe, name):
            setattr(data, name, getattr(recipe, name))
    sites = torch.from_numpy(canonical_sites(data.dataset_name, data.dataset_dir)).to(args.device)
    repo = args.dino_repo.resolve()
    if not (repo / "hubconf.py").is_file():
        raise FileNotFoundError(f"DINOv2 source missing at {repo}. Run scripts/setup_dinov2.sh.")
    encoder = torch.hub.load(str(repo), "dinov2_vits14", source="local", pretrained=True).eval().to(args.device)
    loaders = training_loaders(cfg, workers=args.workers)
    field = build_field(loaders, encoder, sites, recipe, cfg.pose_net.semantic_prior.sem_dim)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=args.output.parent, delete=False) as temp:
        try:
            torch.save(field, temp)
            temp.close()
            os.replace(temp.name, args.output)
        finally:
            Path(temp.name).unlink(missing_ok=True)
    print(f"Saved {args.output} ({len(sites)} categories, {sites.size(1)} sites per category)")


if __name__ == "__main__":
    main()
