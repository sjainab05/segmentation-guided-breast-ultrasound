# Segmentation-Guided Context-Aware Breast Ultrasound Classification

**Author:** Samiha Jainab  
**Affiliation:** Department of Electrical and Computer Engineering, University of North Carolina at Charlotte  
**Project:** Individual final course project

## Overview

This study investigates how lesion localization, peritumoral context, annotation geometry, and automated segmentation influence benign-versus-malignant breast ultrasound classification. It combines pretrained EfficientNet-B0 classifiers with box-prompted MedSAM and a validation-defined selective prediction rule. The project is a research prototype, not a clinically validated diagnostic system.

The three research aims are to (1) compare rectangular and shape-based lesion representations at different context margins, (2) assess the downstream effect of using MedSAM masks instead of expert masks, and (3) identify uncertain predictions for expert review. Binary mask-only controls and descriptive morphology measurements investigate the discriminative information encoded in lesion annotations.

## Project Demonstration

[Download the project demonstration video](./Video%20Project%20Demo.mp4?raw=true)

The video demonstrates the interactive Streamlit
interface, MedSAM-based lesion segmentation,
shape-context extraction, classification, and
reliability-aware referral.

## Repository organization

```text
segmentation-guided-breast-ultrasound/
├── README.md
├── requirements.txt
├── LICENSE
├── .gitignore
├── 01_BUSI_Dataset_Preparation.ipynb
├── 02_Experimental_Pipeline.ipynb
├── app_shape_context_robust.py
├── Video Project Demo.mp4
├── results/   # Published experimental results
├── data/      # Local dataset; download separately
├── models/    # Locally generated/downloaded checkpoints
└── MedSAM/    # Local checkout of upstream implementation
```

The two notebooks constitute the primary research implementation, while the Streamlit application provides an interactive inference interface. The demonstration video illustrates the complete user-facing workflow. Selected experimental results, per-image predictions, and morphological analyses are included in `results/` to support reproducibility. The dataset, pretrained model weights, generated checkpoints, and third-party source code are not distributed with this repository and must be obtained or generated locally following the instructions below.

## Installation

Python 3.10 or 3.11 is recommended. A CUDA-capable GPU is strongly recommended for segmentation and training. CPU execution is possible in principle but substantially slower. Use a PyTorch/torchvision build appropriate for your operating system and CUDA driver: <https://pytorch.org/get-started/locally/>. Install Git and, if using the notebook's download command, `wget` (or download the checkpoint manually).

From the repository root, create an environment and install dependencies:

```bash
python -m venv .venv
```

Activate it on Linux/macOS:

```bash
source .venv/bin/activate
```

Or on Windows PowerShell:

```powershell
.venv\Scripts\Activate.ps1
```

Then run:

```bash
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
jupyter lab
```

Select the Python kernel associated with this environment. Launch notebooks from the repository root. The requirements file provides suggested dependencies, not a verified exact lockfile of the original training environment. Use matching PyTorch and torchvision versions; exact numeric reproduction may vary by hardware and library versions. The optional UI also depends on compatibility between Streamlit and its drawable-canvas component.

## Step 1 — Obtain BUSI and prepare the data

Download the Breast Ultrasound Images (BUSI) dataset from the original data record: <https://doi.org/10.17632/wmy84gzngw.1> (see dataset paper below). If your download is the archive used in the original project, place it at `data/archive.zip`. Otherwise extract its contents and arrange them as follows:

```text
data/
└── Dataset_BUSI_with_GT/
    ├── benign/      # original .png images and corresponding masks
    ├── malignant/
    └── normal/
```

Run `01_BUSI_Dataset_Preparation.ipynb` from top to bottom. It verifies image–mask pairing, checks image and mask dimensions, combines multiple lesion masks by pixel-wise union, excludes normal images, and generates a fixed two-stage stratified split with seed 42.

| Split | Benign | Malignant | Total |
|---|---:|---:|---:|
| Train | 305 | 147 | 452 |
| Validation | 66 | 31 | 97 |
| Test | 66 | 32 | 98 |
| Total | 437 | 210 | 647 |

The original dataset contains 780 images (including 133 normal images). There are 17 lesion images with multiple masks and no missing lesion masks in the original preparation. The notebook writes `results/BUSI_metadata.csv` and `results/BUSI_train.pkl`, `BUSI_val.pkl`, `BUSI_test.pkl` (and corresponding CSVs). Regenerate these files locally because their paths are machine-specific. Only load trusted pickle files. The split is image-level; patient-level independence has not been established.

## Step 2 — Set up MedSAM

The main notebook includes setup cells for the official [MedSAM repository](https://github.com/bowang-lab/MedSAM). Alternatively, from the repository root:

```bash
git clone https://github.com/bowang-lab/MedSAM.git
```

Download the official ViT-B checkpoint from <https://zenodo.org/records/10689643/files/medsam_vit_b.pth?download=1> and save it as `models/medsam_vit_b.pth`. The notebook imports `segment_anything` from the local MedSAM checkout. Do not replace the MedSAM checkpoint with an ordinary SAM checkpoint. Consult upstream license and usage terms for its code and weights.

## Step 3 — Run the experimental notebook

Open `02_Experimental_Pipeline.ipynb`. Run the cells in order using a fresh kernel after dataset preparation. Set `PROJECT_DIR` to the repository root and `DEVICE` to an available GPU (e.g., `cuda:0`) or CPU. The original experiment used a different GPU index on its server; this is machine-specific.

The notebook performs:

1. Reproducible whole-image EfficientNet-B0 training and validation.
2. Box-prompted MedSAM segmentation, with expert-derived bounding boxes padded by 5%, and Dice/IoU evaluation.
3. Expert tight-box, lesion-only, and rectangular context experiments (10%, 25%, 50%); selection of 50% rectangular context and training of its MedSAM counterpart.
4. Expert shape-based context experiments (10%, 25%, 50%); selection of 10% shape context and training of its MedSAM counterpart.
5. Expert and MedSAM binary mask-only control experiments.
6. Evaluation of the seven final classifiers, AUROC confidence intervals, paired bootstrap comparisons, and Dice versus classification-error analysis.
7. Largest-connected-component morphology extraction and descriptive analysis.
8. Reliability-aware referral, risk–coverage curves, and deployment checkpoint export.

The historical test-set evaluation of rectangular context preceded later exploratory experiments. The final internal test set is not an independent external confirmation of the expanded study.

### Training settings

| Setting | Value |
|---|---|
| Classifier | ImageNet-pretrained EfficientNet-B0, one output logit |
| Input | 224 × 224 RGB; ImageNet normalization (including mask-only) |
| Training augmentation | Horizontal flip (p = 0.5), rotation ±10° |
| Optimizer | AdamW |
| Learning rate / weight decay | 3e-5 / 1e-4 |
| Batch size | 16 |
| Epochs / early stopping | Maximum 30 / patience 6 |
| Scheduler | ReduceLROnPlateau, max mode, factor 0.5, patience 2 |
| Loss | Weighted BCEWithLogitsLoss, positive weight 305/147 |
| Seed | 42 |
| Selection and decision rule | Best validation AUROC; validation Youden's J threshold |

Rectangular margins use the tight lesion box. Shape dilation uses the bounding-box helper's default 5% padding when calculating elliptical dilation radii and cropping the masked image. Preserve these implementation details to reproduce the reported experiments. MedSAM inference uses a 1024 × 1024 input and thresholded sigmoid masks at original resolution. It is not independently automated lesion detection.

## Recorded results

These are historical experimental results from the project notebooks, not newly reproduced results from this repository setup.

### Expert-guided context sweep (validation, n = 97)

| Margin | Rectangular AUROC | Shape AUROC |
|---|---:|---:|
| 10% | 0.9164 | 0.9980 |
| 25% | 0.9330 | 0.9853 |
| 50% | 0.9472 | 0.9575 |

### Final test classification (n = 98)

| Model | AUROC | 95% CI | Accuracy | Sensitivity | Specificity |
|---|---:|---|---:|---:|---:|
| Whole image | 0.9375 | 0.8847–0.9742 | 0.8265 | 0.9688 | 0.7576 |
| Expert rectangular 50% | 0.9285 | 0.8741–0.9734 | 0.8673 | 0.8750 | 0.8636 |
| MedSAM rectangular 50% | 0.9238 | 0.8630–0.9741 | 0.8673 | 0.8438 | 0.8788 |
| Expert shape 10% | 0.9967 | 0.9883–1.0000 | 0.9796 | 0.9375 | 1.0000 |
| MedSAM shape 10% | 0.9129 | 0.8457–0.9670 | 0.8367 | 0.7188 | 0.8939 |
| Expert mask-only | 0.9986 | 0.9932–1.0000 | 0.9796 | 0.9688 | 0.9848 |
| MedSAM mask-only | 0.9669 | 0.9258–0.9946 | 0.8980 | 0.7500 | 0.9697 |

Individual AUROC CIs use 2,000 percentile bootstrap iterations; paired comparisons use 5,000 matched resamples (seed 42, omitting single-class resamples). Box-prompted MedSAM achieved mean test Dice 0.9419 and IoU 0.8921. The expert-to-MedSAM AUROC gap was 0.0047 for rectangular context and 0.0838 for shape context. Expert annotation geometry alone was highly discriminative in this split; this does not prove a causal explanation of the shape classifier or generalization to other datasets.

### Selective classification

A decision-distance score `d = abs(s - t)` measures the distance of sigmoid score `s` from validation-derived threshold `t`. Each context model's referral cutoff is the 15th percentile of validation distances. Images below the cutoff are referred for review.

| MedSAM model | Referred | Errors captured | Accepted accuracy |
|---|---:|---:|---:|
| Rectangle 50% | 17/98 (17.3%) | 5/13 (38.5%) | 90.1% |
| Shape 10% | 21/98 (21.4%) | 9/16 (56.3%) | 90.9% |

The shape classifier's threshold is approximately 0.710728 and referral cutoff 0.138518. This is a heuristic decision-distance measure, not calibrated uncertainty or a clinical probability.

## Step 4 — Run the interactive prototype (optional)

The original final shape-context Streamlit script should be named `app_shape_context_robust.py`. The final notebook generates `models/breast_ultrasound_medsam_shape10_deployment.pth`, containing the model weights, context margin, threshold, referral cutoff, and other configuration. The UI also requires `models/medsam_vit_b.pth` and the local MedSAM checkout. Check that the app's paths refer to the repository root rather than the original server directory.

```bash
streamlit run app_shape_context_robust.py
```

Upload an ultrasound image and draw a bounding box around the lesion. The research interface uses MedSAM, 10% contour-following context, EfficientNet-B0, and referral logic. The optional prompt-stability safeguard was not evaluated in the reported test results. The checkpoint agreement check verifies identical inference on the tested tensor, not equivalence of arbitrary manual prompts.

## Outputs and reproducibility

The notebook generates trained model checkpoints, MedSAM masks, split metadata, and CSV results. Key outputs include:

- `results/context_validation_results.csv`
- `results/shape_context_validation_results.csv`
- `results/final_BUSI_all_representation_results.csv`
- `models/breast_ultrasound_medsam_shape10_deployment.pth`

If the optional export cells have been added and run, `results/all_test_predictions.csv` and `results/morphology_summary.csv` are also available. These can be shared after checking for private paths and dataset-use restrictions. Exact reproduction requires the original data version, split membership, preprocessing, pretrained weights, and compatible software/hardware. The repository setup has not been independently rerun end to end on BUSI.

## Limitations

BUSI is a small single-source dataset; image-level splitting cannot establish patient independence or exclude duplicate-related leakage. MedSAM prompts in quantitative experiments derive from expert masks rather than independent users. Potential overlap with MedSAM pretraining data is unverified. Separately trained classifiers do not isolate inference-time mask substitution effects. Later exploratory analyses reused the internal test split. Bootstrap comparisons are exploratory and do not account for training-seed variability or multiple comparisons. Decision-distance scores are not calibrated. External validation, duplicate audits, boundary-sensitive metrics, and prompt-robustness experiments are required before clinical application.

## Individual contribution

Samiha Jainab conducted this individual project, including conceptualization, data preparation, experimental design, model training, MedSAM integration, context representation, morphology and statistical analyses, reliability assessment, prototype development, result interpretation, and report/presentation preparation.

## References and acknowledgments

- Al-Dhabyani et al., “Dataset of breast ultrasound images,” *Data in Brief*, 2020. <https://doi.org/10.1016/j.dib.2019.104863>
- Tan and Le, “EfficientNet: Rethinking Model Scaling for Convolutional Neural Networks,” ICML, 2019. <https://proceedings.mlr.press/v97/tan19a.html>
- Ma et al., “Segment anything in medical images,” *Nature Communications*, 2024. <https://doi.org/10.1038/s41467-024-44824-z>
- Geifman and El-Yaniv, “Selective Classification for Deep Neural Networks,” NeurIPS, 2017. <https://arxiv.org/abs/1705.08500>
- Youden, “Index for rating diagnostic tests,” *Cancer*, 1950.

The project uses BUSI, MedSAM, PyTorch/torchvision and other open-source libraries. Original project code is governed by the repository's LICENSE once selected by the author. Third-party code, pretrained weights and dataset assets remain subject to their respective terms.
