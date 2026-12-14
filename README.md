# Field2Pose

**[From Correspondence to Pose: Semantic Canonical Fields for Category-Level Object Pose Estimation](https://arxiv.org/abs/2612.14750)**

AAAI 2027 · [Project Page](https://cyhhzo02.github.io/Field2Pose/) · [Interactive Demo](https://cyhhzo02.github.io/Field2Pose/#demo) · [Hugging Face](https://huggingface.co/Yihan1117/Field2Pose)

Field2Pose estimates 6D object pose and size from a single RGB-D image using dense correspondences to a category-level semantic canonical field.

[Checkpoints](https://github.com/Cyhhzo02/Field2Pose/releases) · [Installation and data](docs/reproduce.md#installation) · [Build the semantic canonical field](docs/reproduce.md#building-the-semantic-canonical-field)

## Results

Category-mean AP (%).

| Dataset | Model | IoU50 | IoU75 | 5° 2 cm | 5° 5 cm | 10° 2 cm | 10° 5 cm |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| HouseCat6D | Field2Pose (Table 1) | 80.7 | 60.9 | 29.6 | 30.9 | 56.5 | 59.6 |
| REAL275 | Field2Pose (Table 2) | 84.1 | 81.0 | 61.5 | 67.5 | 81.8 | 89.4 |
| HouseCat6D | ViT-B/14, four-layer fusion | 80.36 | 63.43 | 35.29 | 36.20 | 61.59 | 63.93 |

[Model configurations and checkpoint results](docs/reproduce.md#checkpoints-and-evaluation)

## Evaluation

After preparing the data, place the downloaded weights in `checkpoints/`. For HouseCat6D, run

```bash
python evaluate.py --config configs/housecat6d.yaml \
    --checkpoint checkpoints/field2pose_housecat6d_vits14.pth
```

[Training instructions](docs/reproduce.md#training)
