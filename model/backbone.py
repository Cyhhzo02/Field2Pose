"""Frozen DINOv2 patch features and their pointwise projection."""

import torch
import torch.nn as nn
import torch.nn.functional as F


def build_rgb_encoder(repository, layers, *, pretrained):
    if not layers:
        encoder = torch.hub.load(
            str(repository), "dinov2_vits14", source="local", pretrained=pretrained
        )
        projection = nn.Sequential(nn.Conv1d(encoder.embed_dim, 128, 1))
    else:
        # Keep the initialization of the shared RGB-D network aligned with
        # the ViT-S configuration. Initialize ViT-B in an isolated RNG scope.
        torch.hub.load(str(repository), "dinov2_vits14", source="local", pretrained=False)
        nn.Conv1d(384, 128, 1)
        with torch.random.fork_rng(devices=[]):
            encoder = torch.hub.load(
                str(repository), "dinov2_vitb14", source="local", pretrained=pretrained
            )
            projection = nn.Sequential(
                nn.Conv1d(encoder.embed_dim * len(layers), 128, 1)
            )
    return encoder.requires_grad_(False), projection


def projected_patch_map(encoder, projection, rgb, layers):
    with torch.no_grad():
        features = encoder.get_intermediate_layers(rgb, n=layers, norm=False)
    patches = torch.cat(features, dim=-1).transpose(1, 2).contiguous()
    # Projection on the patch grid commutes with bilinear interpolation.
    projected = projection(patches)
    height, width = rgb.shape[-2:]
    grid = projected.reshape(
        rgb.shape[0], projected.shape[1],
        height // encoder.patch_size, width // encoder.patch_size,
    )
    return F.interpolate(
        grid, size=(height, width), mode="bilinear", align_corners=False
    )
