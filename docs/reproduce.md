# Reproducing Field2Pose

Run the commands below from the repository root.

## Installation

Use Python 3.10 and CUDA-enabled PyTorch with matching torchvision. Building PointNet++ requires a C++ compiler and the CUDA toolkit.

```bash
python -m pip install -r requirements.txt
python -m pip install --no-build-isolation ./model/pointnet2
bash scripts/setup_dinov2.sh
```

## Data

- **HouseCat6D.** Place the processed `scene*`, `test_scene*`, and `obj_models_small_size_final/objects.pkl` under `data/housecat6d/`. Evaluation uses the benchmark instance masks and category labels. [Data download](https://sites.google.com/view/housecat6d)
- **REAL275.** Place `camera/`, `camera_full_depths/`, `real/`, `obj_models/`, and `segmentation_results/REAL275/` under `data/real275/`. Evaluation uses the supplied DualPoseNet detections. [Data preparation](https://github.com/Leeiieeo/AG-Pose#data-processing)

Use `--data-root PATH` to override the dataset location.

## Checkpoints and evaluation

Download the weights from [Releases](https://github.com/Cyhhzo02/Field2Pose/releases) and place them in `checkpoints/`. The table reports category-mean AP (%) for these checkpoints.

| Benchmark | Model | IoU50 | IoU75 | 5° 2 cm | 5° 5 cm | 10° 2 cm | 10° 5 cm |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| HouseCat6D | ViT-S/14 | 80.89 | 60.96 | 29.69 | 31.07 | 56.47 | 59.62 |
| HouseCat6D | ViT-B/14, four-layer feature fusion | 80.36 | 63.43 | 35.29 | 36.20 | 61.59 | 63.93 |
| REAL275 | ViT-S/14, rotation fusion | 84.09 | 80.79 | 62.36 | 67.57 | 81.23 | 88.27 |

```bash
python evaluate.py --config configs/housecat6d.yaml \
    --checkpoint checkpoints/field2pose_housecat6d_vits14.pth
python evaluate.py --config configs/housecat6d_vitb14_4layer.yaml \
    --checkpoint checkpoints/field2pose_housecat6d_vitb14_4layer.pth
python evaluate.py --config configs/real275_fusion.yaml \
    --checkpoint checkpoints/field2pose_real275_vits14_fusion.pth
```

## Building the semantic canonical field

The fields in `assets/` are ready to use with the released checkpoints. To build a field for a new training run, use the same processed training data as the pose model. HouseCat6D uses the CAD models referenced by the training scenes. For REAL275, download the six canonical mean shapes from [SPD](https://github.com/mentian/object-deformnet) into the dataset directory.

```bash
curl -fL https://raw.githubusercontent.com/mentian/object-deformnet/a2dcdb87dd88912c6b51b0f693443212fde5696e/assets/mean_points_emb.npy \
    -o data/real275/mean_shapes.npy
```

```bash
python build_scf.py --config configs/housecat6d.yaml --output runs/housecat6d_scf.pth
python build_scf.py --config configs/real275.yaml --output runs/real275_scf.pth
```

Both commands use frozen DINOv2 ViT-S/14 features. A first pass fits a 128-dimensional PCA basis across categories. A second pass aggregates descriptors and their support at 512 canonical sites per category. REAL275 uses both the CAMERA and REAL training splits. To train with a rebuilt field, set `pose_net.semantic_prior.path` in the dataset YAML to the output path.

## Training

```bash
python train.py --config configs/housecat6d.yaml --output runs/housecat6d.pth
python train.py --config configs/real275.yaml --output runs/real275.pth
```

The four-layer HouseCat6D and rotation-fusion REAL275 models use `configs/housecat6d_vitb14_4layer.yaml` and `configs/real275_fusion.yaml`, respectively.
