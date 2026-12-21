# PR Final Project — KAN vs. MLP for Single-Exposure Image Enhancement

This project compares a **KAN**, a parameter-matched **MLP**, and a **fine-tuned KAN** for single-exposure image enhancement using the SICE dataset.

## Models

| Model | Input features | Learnable parameters | Checkpoint |
| --- | --- | ---: | --- |
| KAN | 15 | 5,152 | `checkpoints/KAN/best.pth` |
| MLP | 15 | 5,152 | `checkpoints/MLP/best.pth` |
| Fine-tuned KAN | 15 | 5,152 | `checkpoints/Finetune-KAN/best.pth` |

The 15 features consist of 11 original features and four global input-luminance statistics: mean, standard deviation, 10th percentile and 90th percentile. The models predict RGB residual corrections. Fine-tuned KAN starts from the Pure KAN checkpoint.

## Data and split

The original **SICE** dataset images are **not included** in this file. Place the dataset directory at `origin_SICE_dataset/` relative to the project folder, or provide its path using `--root`.

The `splits/sice_paper_style_seed42/` directory contains the scene-level Seed-42 split used for these experiments:

- Train: 412 scenes / 3,358 single-exposure image pairs (`m1_train.csv`).
- Validation: 59 scenes / 453 pairs (`m1_val.csv`).
- Test: 118 scenes / 989 pairs (`m1_test.csv`).

Images from the same scene remain in the same split. This is a reproducible scene-level split, **not a claim to reproduce the SICE authors' exact split**. 

## Environment and installation

The project was developed using:

| Component | Version |
| --- | --- |
| Python | 3.8 |
| PyTorch | 2.2.2+cu121 |
| CUDA runtime bundled with PyTorch | 12.1 |
| NumPy | 1.24.1 |
| Pillow | 10.2.0 |
| scikit-image | 0.21.0 |

These versions were taken from the original Python environment's installed package list.

Install the dependencies from the project root:

```bash
python -m pip install -r requirements.txt
```

`requirements.txt` includes the PyTorch CUDA 12.1 package index. 

## Evaluation

From the project root, after placing the dataset in `origin_SICE_dataset/`, run:

```bash
python final_pure_kan_evaluate.py \
  --mode test \
  --mlp checkpoints/MLP/best.pth \
  --kan checkpoints/KAN/best.pth \
  --finetuned checkpoints/Finetune-KAN/best.pth \
  --root origin_SICE_dataset \
  --manifest-dir splits/sice_paper_style_seed42 \
  --device cpu
```

This evaluator uses the paper-style 256×256 image preprocessing. If available, use `--device cuda:0` for GPU evaluation. Outputs are written to the script's configured output location.

For native-resolution evaluation:

```bash
python evaluate_native_resolution_fixed_v2.py \
  --mlp checkpoints/MLP/best.pth \
  --kan checkpoints/KAN/best.pth \
  --finetuned checkpoints/Finetune-KAN/best.pth \
  --root origin_SICE_dataset \
  --manifest splits/sice_paper_style_seed42/m1_test.csv \
  --max-images 0 \
  --device cpu \
  --out results/native_resolution_test
```



## Source files

- `train_paper_style_pure_kan_range.py`: original feature extraction and cubic B-spline KAN layer.
- `train_paper_style_pure_kan_global_ab.py`: final 15-feature KAN definition and training.
- `train_paper_style_pure_mlp_global_matched.py`: parameter-matched MLP definition and training.
- `finetune_pure_kan_global_v5.py`: KAN fine-tuning.
- `sice_paper_style_adapter.py`: dataset loading and preprocessing.
- `final_pure_kan_evaluate.py`: 256×256 test evaluation and visual comparisons.
- `evaluate_native_resolution_fixed_v2.py`: native-resolution evaluation.

## Evaluation metrics

The code reports MSE on RGB values scaled to 0–255 (`MSE255`), PSNR, SSIM, and luminance MAE. Results are aggregated at the scene level in the evaluation scripts.
