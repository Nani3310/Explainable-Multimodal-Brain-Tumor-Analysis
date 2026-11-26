# Explainable Multimodal Brain Tumor Analysis

A research framework for multimodal brain tumor segmentation,
grade classification, and survival risk analysis using MRI
and structured clinical data.

## Research Objectives

1. Brain tumor segmentation using 3D U-Net and Swin UNETR.
2. WHO grade G2/G3/G4 classification.
3. Survival risk ranking using Cox regression.
4. Reliability-gated fusion of MRI and clinical features.
5. Explainability using SHAP, Integrated Gradients, and Grad-CAM.

## Dataset

UCSF-PDGM, The Cancer Imaging Archive (TCIA).

- 495 unique patients
- 346 training patients
- 74 validation patients
- 75 held-out test patients
- MRI modalities: T1, T1C, T2, FLAIR

Dataset DOI:
https://doi.org/10.7937/tcia.bdgf-8v37

The original medical imaging data and clinical records
are not distributed in this repository.

## Main Results

| Task | Metric | Held-out Test Result |
|---|---|---|
| Segmentation | Whole Tumor Dice | 0.8728 |
| Segmentation | Enhancing Tumor Dice | 0.7582 |
| Segmentation | Tumor Core Dice | 0.7595 |
| Grade classification | Accuracy | 0.8800 |
| Grade classification | Macro-F1 | 0.6269 |
| Grade classification | Macro-AUROC | 0.9140 |
| Survival prediction | C-index | 0.7964 |

Grade 3 recall remains limited. The survival model provides
relative risk rankings, not independently validated
individual survival probabilities.

## Architecture

Four-channel MRI
  -> Swin UNETR segmentation
  -> Predicted tumor ROI
  -> Frozen 672-dimensional Swin features
  -> Independent grade and survival fusion branches

The grade and survival branches incorporate clinical
attributes through separately trained reliability gates.

## Project Structure

- app/: Streamlit dashboard and inference application
- notebooks/: Research experiments and evaluation scripts
- docs/: Research documentation

## Running the Application

The application requires the original locked model checkpoints,
fitted preprocessing objects, and suitable data paths.

These are not included in the public source distribution.

The repository is a research-code release, not a
self-contained inference package.

## Limitations

- Single-center retrospective research cohort
- Limited Grade 3 classification recall
- No independent external clinical validation
- Some clinical features are available only after imaging
- Previous exploratory access to the test cohort
- Not approved for clinical diagnostic use

## Citation

UCSF-PDGM Dataset:
https://doi.org/10.7937/tcia.bdgf-8v37

## Disclaimer

Research and educational use only.
Not a medical device.
