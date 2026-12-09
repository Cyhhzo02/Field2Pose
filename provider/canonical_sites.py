"""Canonical sites for the two benchmark protocols."""
import glob
import pickle
from pathlib import Path

import numpy as np


# Initial FPS indices in the published category and point order.
HOUSECAT_CATEGORIES = ("box", "bottle", "can", "cup", "remote", "teapot", "cutlery", "glass", "shoe", "tube")
HOUSECAT_START = (3591, 11549, 14897, 3696, 2376, 8301, 7651, 744, 3142, 7984)
NOCS_START = (748, 859, 379, 176, 769, 201)


def farthest_sites(points, start):
    if len(points) < 512 or start >= len(points) or not np.isfinite(points).all():
        raise ValueError("Invalid category point cloud for 512-site farthest point sampling")
    distances = np.full(len(points), np.inf)
    indices = np.empty(512, dtype=np.int64)
    for i in range(len(indices)):
        indices[i] = start
        offsets = points - points[start]
        np.minimum(distances, np.einsum("ij,ij->i", offsets, offsets), out=distances)
        start = distances.argmax()
    if len(np.unique(indices)) != len(indices):
        raise ValueError("Category contains fewer than 512 distinct points")
    return points[indices].astype(np.float32)


def housecat_sites(root):
    models = [set() for _ in HOUSECAT_CATEGORIES]
    labels = sorted(glob.glob(str(root / "scene*" / "labels" / "*_label.pkl")))
    if not labels:
        raise FileNotFoundError(f"No training labels under {root}/scene*/labels")
    for path in labels:
        with open(path, "rb") as stream:
            label = pickle.load(stream)
        for model, class_id in zip(label["model_list"], label["class_ids"], strict=True):
            category = int(class_id) - 1
            if not 0 <= category < len(models) or not model.startswith(HOUSECAT_CATEGORIES[category] + "-"):
                raise ValueError(f"Invalid category for {model} in {path}")
            models[category].add(model)

    with (root / "obj_models_small_size_final" / "objects.pkl").open("rb") as stream:
        objects = pickle.load(stream)
    sites = []
    for name, members, start in zip(HOUSECAT_CATEGORIES, models, HOUSECAT_START):
        if not members:
            raise ValueError(f"No training models for category {name}")
        clouds = [np.asarray(objects[model], dtype=np.float64) for model in sorted(members)]
        if any(cloud.shape != (1024, 3) for cloud in clouds):
            raise ValueError("Expected the processed HouseCat6D CAD clouds with 1024 points per object")
        points = np.concatenate(clouds)
        points -= points.mean(axis=0)
        radius = np.linalg.norm(points, axis=1).max()
        if not np.isfinite(radius) or radius <= 0:
            raise ValueError(f"Invalid CAD radius for category {name}")
        points *= 0.5 / radius
        sites.append(farthest_sites(points, start))
    return np.stack(sites)


def canonical_sites(dataset, root):
    root = Path(root)
    if dataset == "housecat6d":
        return housecat_sites(root)
    if dataset != "camera_real":
        raise ValueError(f"Unsupported training dataset {dataset}")
    shapes = np.load(root / "mean_shapes.npy", allow_pickle=False)
    if shapes.shape != (6, 1024, 3):
        raise ValueError("Expected the six 1024-point SPD mean shapes in NOCS category order")
    return np.stack([farthest_sites(points, start) for points, start in zip(shapes, NOCS_START)])
