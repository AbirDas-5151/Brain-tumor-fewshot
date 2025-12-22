# Brain Tumor Classification using Few-Shot & Zero-Shot Learning

[![Python](https://img.shields.io/badge/Python-3.9+-blue)]()
[![PyTorch](https://img.shields.io/badge/PyTorch-2.x-red)]()
[![Medical Imaging](https://img.shields.io/badge/Domain-Medical%20Imaging-green)]()
[![Research](https://img.shields.io/badge/Type-Research%20Project-orange)]()

## Overview

This repository contains the **experimental implementation** corresponding to the research work on **brain tumor classification using Few-Shot and Zero-Shot learning approaches**.

The experiments were conducted primarily using **Google Colab**, and the full experimental notebook is provided for transparency and reproducibility. The work explores how modern vision–language and transformer-based representations can generalize to **limited-label medical imaging scenarios**.

---

## Research Context

This project is part of an academic research study focusing on:

* Data-efficient learning in medical imaging
* Few-shot and zero-shot generalization
* Brain tumor classification from MRI scans

📄 **Associated research paper**: Provided in this repository (`Main Paper.pdf`).

---

## Problem Statement

Brain tumor classification often suffers from **limited labeled data** and **class imbalance**. This work investigates whether few-shot and zero-shot learning strategies can effectively classify brain tumor types with minimal supervision.

---

## Experimental Setup

### Platform

* Google Colab (GPU runtime)

### Input

* Brain MRI images

### Output

* Tumor class predictions

### Learning Paradigms

* Few-Shot Learning
* Zero-Shot Learning

---

## Methodology (As Implemented)

### 1. Data Preparation

* MRI image loading and resizing
* Train–test splits suitable for few-shot evaluation

### 2. Model Strategy

* Deep learning–based image encoder
* Feature extraction using pretrained representations
* Classification under limited supervision settings

### 3. Training & Inference

* Few-shot episodic evaluation
* Zero-shot inference using learned representations

### 4. Evaluation Metrics

* Classification accuracy
* Per-class performance analysis

---

## Repository Structure

The structure mirrors how the experiments were actually conducted.

```
Brain-tumor-fewshot/
│── README.md
│── requirements.txt
│── Main Paper.pdf
│
│── notebooks/
│   └── Brain_Tumour.ipynb   # Full Colab experiment
│
│── src/
│   ├── models.py      # (optional) extracted model components
│   ├── train.py       # (optional) training logic
│   └── utils.py
│
│── results/
│   ├── sample_predictions.png
│   └── evaluation_metrics.png
```

---

## Running the Experiment

### Recommended (Colab)

Open and run the notebook:

```
notebooks/Brain_Tumour.ipynb
```

Run cells sequentially.

### Optional (Local)

```bash
pip install -r requirements.txt
```

---

## Results

Key results and qualitative outputs are reported in:

* The research paper
* The experiment notebook

All reported results are **generated directly from the provided notebook**.

---

## Limitations

* Offline analysis only
* Dataset-specific evaluation
* No clinical deployment claims

---

## Why This Repository Matters

This project demonstrates:

* Practical application of few-shot & zero-shot learning
* Research-level experimentation in medical imaging
* Ability to translate theory into working code

---

## Author

**Abir Das**
AI Researcher | Medical Imaging & Vision Transformers

---

## License

For academic and educational use.
