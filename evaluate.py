"""Run RGB-D inference and evaluate the six benchmark AP metrics."""

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from tqdm import tqdm

from provider.loaders import evaluation_loader
from utils.config import load_config
from utils.runtime import add_model_arguments, build_model, seed_everything


METRICS = ("IoU50", "IoU75", "5deg2cm", "5deg5cm", "10deg2cm", "10deg5cm")
INPUT_KEYS = ("pts", "rgb", "choose", "category_label")
RESULT_KEYS = (
    "gt_class_ids",
    "gt_bboxes",
    "gt_RTs",
    "gt_scales",
    "gt_handle_visibility",
    "pred_class_ids",
    "pred_bboxes",
    "pred_scores",
)


@torch.no_grad()
def predict_frame(model, batch, device, epoch):
    result = {key: batch[key][0].numpy() for key in RESULT_KEYS if key in batch}
    if "gt_handle_visibility" not in result:
        result["gt_handle_visibility"] = np.ones_like(result["gt_class_ids"])
    if "pts" not in batch:
        result["pred_RTs"] = np.empty((0, 4, 4), dtype=np.float32)
        result["pred_scales"] = np.empty((0, 3), dtype=np.float32)
        return result
    inputs = {key: batch[key][0].to(device) for key in INPUT_KEYS}
    poses = model(inputs, epoch)
    extent = poses["pred_size"]
    scale = torch.norm(extent, dim=1, keepdim=True)
    rotation = poses["pred_rotation"]
    transforms = torch.eye(4, dtype=torch.float32, device=device).repeat(
        len(rotation), 1, 1
    )
    transforms[:, :3, 3] = poses["pred_translation"]
    transforms[:, :3, :3] = rotation * poses.get("pred_scale", scale).reshape(-1, 1, 1)
    result["pred_RTs"] = transforms.cpu().numpy()
    result["pred_scales"] = (extent / scale).cpu().numpy()
    if not (
        np.isfinite(result["pred_RTs"]).all() and np.isfinite(result["pred_scales"]).all()
    ):
        raise FloatingPointError("Encountered a non-finite pose or extent")
    return result


def score(results, dataset):
    degrees = [5, 10]
    cm = [2, 5, 10]
    iou = [0.10, 0.25, 0.50, 0.75]
    if dataset == "housecat6d":
        from utils.housecat_metrics import compute_independent_mAP

        classes = [
            "BG",
            "box",
            "bottle",
            "can",
            "cup",
            "remote",
            "teapot",
            "cutlery",
            "glass",
            "shoe",
            "tube",
        ]
    else:
        from utils.nocs_metrics import compute_independent_mAP

        classes = ["BG", "bottle", "bowl", "camera", "can", "laptop", "mug"]
    iou_ap, pose_ap = compute_independent_mAP(
        results,
        classes,
        degree_thresholds=degrees,
        shift_thresholds=cm,
        iou_3d_thresholds=iou,
        iou_pose_thres=0.1,
        use_matches_for_pose=True,
    )
    values = [iou_ap[-1, iou.index(t)] for t in (0.5, 0.75)]
    values += [pose_ap[-1, degrees.index(d), cm.index(c)] for d in (5, 10) for c in (2, 5)]
    return dict(zip(METRICS, [100 * float(value) for value in values]))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    add_model_arguments(parser)
    parser.add_argument("--checkpoint", type=Path, required=True)
    args = parser.parse_args()
    cfg = load_config(args.config, args.data_root)
    device = torch.device(args.device)
    if device.type != "cuda" or not torch.cuda.is_available():
        raise RuntimeError("Inference requires a CUDA device and the PointNet++ extension.")
    seed_everything(cfg.rd_seed)
    model = build_model(cfg, args.dino_repo, checkpoint=args.checkpoint).to(device).eval()
    loader = evaluation_loader(cfg, args.workers)
    results = [predict_frame(model, batch, device, cfg.max_epoch) for batch in tqdm(loader)]
    print(json.dumps(score(results, cfg.test_dataset.dataset_name), indent=2))


if __name__ == "__main__":
    main()
