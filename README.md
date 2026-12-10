# Few-Shot and Zero-Shot Learning for Brain Tumor MRI Classification

[![Paper](https://img.shields.io/badge/Sensors-2025-blue)](https://doi.org/10.3390/s25237341)
[![DOI](https://img.shields.io/badge/DOI-10.3390%2Fs25237341-informational)](https://doi.org/10.3390/s25237341)
[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/AbirDas-5151/Brain-tumor-fewshot/blob/main/notebooks/prototype_fsl_vs_zsl.ipynb)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)

Companion repository for the paper:

> **Abir Das, Saurabh Singh.** *Few-Shot and Zero-Shot Learning for MRI Brain Tumor Classification Using CLIP and Vision Transformers.* **Sensors** 2025, 25(23), 7341. [doi.org/10.3390/s25237341](https://doi.org/10.3390/s25237341) (open access)

## The question

Labelled medical images are scarce. How well can a model classify brain tumours from MRI when it sees only a handful of labelled examples (**few-shot**), or none at all (**zero-shot**)?

We compare two data-efficient approaches on the same 4-class problem (normal, glioma, meningioma, pituitary):

- **Few-shot:** Prototypical Networks (ProtoNet) with a shallow CNN, ResNet-18 and ViT-Small backbones, trained episodically (4-way, K ∈ {1, 5, 10} shots, 5 queries per class).
- **Zero-shot:** CLIP with hand-written text prompts (generic, descriptive, radiology-style), plus a visual-only zero-shot baseline.
- **Baseline:** a fine-tuned ResNet-50 trained on the same small amount of data.

## Results reported in the paper

4-way, 5-shot, mean ± SD over 1000 test episodes (Table 5 of the paper):

| Model | Backbone | Accuracy | F1 |
|---|---|---|---|
| **ProtoNet** | **ResNet-18** | **0.85 ± 0.08** | **0.85** |
| ProtoNet | ViT-Small | 0.68 ± 0.09 | – |
| ProtoNet | shallow CNN | 0.55 ± 0.11 | 0.52 |
| Visual-only zero-shot (image prototypes) | ResNet-50 | 0.54 ± 0.11 | 0.52 |
| Fine-tuned classifier | ResNet-50 | 0.42 ± 0.12 | 0.42 |
| CLIP zero-shot (radiology prompts) | ViT-B/32 | 0.30 ± 0.10 | 0.23 |

**Takeaway:** metric-based few-shot learning with a pretrained ResNet-18 beats standard fine-tuning by about 43 percentage points when labels are scarce, while general-purpose CLIP has little medical knowledge out of the box.

## What's in this repository

```
Brain-tumor-fewshot/
├── notebooks/
│   └── prototype_fsl_vs_zsl.ipynb   # early prototype (see note below)
├── requirements.txt
├── CITATION.cff
├── LICENSE
└── README.md
```

> **Note:** `prototype_fsl_vs_zsl.ipynb` is the **early prototype** of this study, built as a quick end-to-end test on a small subset (25 images per class, 100 training / 50 test episodes). It shows the full pipeline (data loading, episodic ProtoNet training, CLIP zero-shot evaluation) but **its numbers are not the paper's results** and should not be compared with them. With so few images, its few-shot accuracy is unreliable. The final experiments in the paper used 1000 images per class and 1000 evaluation episodes.

## Dataset

**Crystal-Clear Brain Tumours MRI dataset** (Kaggle): [doi.org/10.34740/KAGGLE/DS/3505991](https://doi.org/10.34740/KAGGLE/DS/3505991). Four balanced classes: normal, glioma, meningioma, pituitary. The dataset is not included in this repository; download it from Kaggle.

## Running the prototype

1. Click **Open in Colab** above and select a GPU runtime.
2. Upload the dataset to your Google Drive.
3. In the configuration cell, set `BASE_DATA_DIR` to your dataset folder (the notebook mounts Google Drive).
4. Run all cells.

To run locally instead:

```bash
pip install -r requirements.txt
jupyter notebook notebooks/prototype_fsl_vs_zsl.ipynb
```

Then remove the Google Drive cell and point `BASE_DATA_DIR` at your local copy of the dataset.

## Limitations

- 2D MRI slices from a single public dataset; no external validation.
- Research code only. Not intended for clinical use.

## Citation

If this work is useful to you, please cite:

```bibtex
@article{das2025fewshot,
  title   = {Few-Shot and Zero-Shot Learning for MRI Brain Tumor Classification Using CLIP and Vision Transformers},
  author  = {Das, Abir and Singh, Saurabh},
  journal = {Sensors},
  volume  = {25},
  number  = {23},
  pages   = {7341},
  year    = {2025},
  doi     = {10.3390/s25237341}
}
```

## Author

**Abir Das** · MSc Autonomous Systems, Hochschule Bonn-Rhein-Sieg · [LinkedIn](https://www.linkedin.com/in/abirdas-ai) · [Google Scholar](https://scholar.google.com/citations?user=MlEmmggAAAAJ)
