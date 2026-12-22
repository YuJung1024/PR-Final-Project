# PR Final Project — KAN vs. MLP for Single-Exposure Image Enhancement

This project compares a **KAN**, a parameter-matched **MLP**, and a **fine-tuned KAN** for single-exposure image enhancement using the SICE dataset.

## Models

| Model | Input features | Learnable parameters | Checkpoint |
| --- | --- | ---: | --- |
| KAN | 15 | 5,152 | `checkpoints/KAN/best.pth` |
| MLP | 15 | 5,152 | `checkpoints/MLP/best.pth` |
| Fine-tuned KAN | 15 | 5,152 | `checkpoints/Finetune-KAN/best.pth` |

The fixed feature extractor consists of four components:

- **Color (5D):** RGB values, luminance, and saturation proxy.
- **Local (4D):** 5×5 and 21×21 local luminance means, 8×8 coarse-scale luminance, and 21×21 local contrast.
- **Spatial (2D):** Normalized X and Y coordinates.
- **Global (4D):** Input luminance mean, standard deviation, and 10th and 90th percentiles.

Together, these components form a 15-dimensional feature vector for each pixel.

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


Install the dependencies from the project root:

```bash
python -m pip install -r requirements.txt
```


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
Note: Set `--max-images 0` 0 to evaluate all images in the specified test manifest.



## Source files

- `train_paper_style_pure_kan_range.py`: original feature extraction and cubic B-spline KAN layer.
- `train_paper_style_pure_kan_global_ab.py`: final 15-feature KAN definition and training.
- `train_paper_style_pure_mlp_global_matched.py`: parameter-matched MLP definition and training.
- `finetune_pure_kan_global_v5.py`: KAN fine-tuning.
- `sice_paper_style_adapter.py`: dataset loading and preprocessing.
- `final_pure_kan_evaluate.py`: 256×256 test evaluation and visual comparisons.
- `evaluate_native_resolution_fixed_v2.py`: native-resolution evaluation.

## Evaluation results

### Quantitative results
The following results were obtained on the **native-resolution test set** containing **118 scenes and 989 input exposures**. Metrics are first averaged across exposures within each scene and then averaged across scenes (scene-macro averaging). All three checkpoints were evaluated using the same protocol.

| Model |  MSE255 ↓ | PSNR (dB) ↑ | SSIM ↑ | Luminance MAE255 ↓ |
| --- |  ---: | ---: | ---: | ---: |
| Pure MLP |  1371.849 | 18.463 | 0.69793 | 26.755 |
| Pure KAN |  1095.273 | 19.439 | 0.72249 | 24.029 |
| Fine-tuned KAN |  1090.721 | 19.540 | 0.72251 | 23.870 |

`MSE255` denotes mean squared RGB error on a 0–255 scale. `Luminance MAE255` denotes luminance mean absolute error on the same scale. The fine-tuned model was initialized from the KAN checkpoint.

### Qualitative results
![Representative test scene comparison](results/comparison.png)


## Discussion and possible improvements
The obtained PSNR values are in a similar numerical range to those reported by Cai et al. (2018) for their CNN-based SICE method (19.77 dB for under-exposed and 20.21 dB for over-exposed images). My KAN and fine-tuned KAN each use only 5,152 learnable parameters, substantially fewer than the convolutional architectures described in that work. However, these numbers are not directly comparable: this study uses an independently generated scene-level train/validation/test split and reports scene-macro results across all test exposures, while the original paper reports separate under- and over-exposure performance and uses a different evaluation protocol. I have not reproduced the original authors' exact data split or exposure-group evaluation, so a direct benchmark comparison is intentionally omitted.

A possible direction for further investigation is to explore the grid extension technique introduced by Liu et al. (2025, Section 2.4). This technique allows a KAN to be progressively extended from a coarser to a finer spline grid by transferring the learned spline functions, without training the larger-grid model from scratch. Applying this strategy to the proposed image mapping task could investigate whether progressively increasing the spline grid resolution improves image correction quality while retaining the benefits of the initial lightweight model. This is a proposed direction, not an experimentally validated result of the present study.


## Reference

Z. Liu, Y. Wang, S. Vaidya, F. Ruehle, J. Halverson, M. Soljačić, T. Y. Hou, and M. Tegmark, "KAN: Kolmogorov-Arnold Networks," in Proceedings of the International Conference on Learning Representations (ICLR), 2025.

J. Cai, S. Gu, and L. Zhang, "Learning a deep single image contrast enhancer from multi-exposure images," IEEE Transactions on Image Processing, 2018.



