# Model Card — Chest X-Ray Pathology Detection

## Model Details

| Field | Value |
|---|---|
| **Model name** | DenseNet-121 Baseline / ViT-B/16 + LoRA |
| **Model type** | Multi-label image classification |
| **Task** | 14-class chest pathology detection |
| **Training data** | NIH ChestX-ray14 (112,120 images) |
| **Architecture** | DenseNet-121 / ViT-B/16 with LoRA (r=8) |
| **Input** | 224×224 RGB chest X-ray |
| **Output** | 14-dimensional sigmoid probability vector |
| **Framework** | PyTorch 2.1, HuggingFace Transformers, PEFT |
| **License** | MIT (code); CC BY 4.0 (model weights trained on NIH data) |

---

## Intended Use

**Primary use:** Research and development of AI-assisted chest X-ray screening tools.

**Intended users:** ML researchers, radiologists (as decision support, not replacement), medical AI developers.

**Out-of-scope uses:**
- Clinical diagnosis without radiologist oversight
- Deployment in production without rigorous local validation
- Use on paediatric populations (not represented in training data)

---

## Training Data

**Dataset:** NIH ChestX-ray14 (Wang et al., 2017)
- 112,120 frontal-view chest X-rays
- 30,805 unique patients
- 14 pathology labels extracted from radiology reports via NLP
- **Important caveat:** Labels are programmatically mined from reports (not expert annotations) — estimated label accuracy ~90%

**Train/Val/Test split:** 70/10/20 at the patient level (no patient leakage).

**Class distribution (approximate):**

| Pathology | Prevalence |
|---|---|
| Infiltration | 17.7% |
| Effusion | 11.8% |
| Atelectasis | 10.3% |
| Nodule | 5.6% |
| Mass | 5.1% |
| Pneumothorax | 4.7% |
| Consolidation | 4.2% |
| Pleural Thickening | 3.0% |
| Cardiomegaly | 2.5% |
| Emphysema | 2.2% |
| Edema | 2.1% |
| Fibrosis | 1.5% |
| Pneumonia | 1.2% |
| Hernia | 0.2% |
| **No Finding** | **~53.8%** |

---

## Evaluation Results

### Per-Pathology AUC-ROC (Test Set)

| Pathology | Baseline AUC | Fine-Tuned AUC | CheXNet (ref) |
|---|---|---|---|
| Atelectasis | 0.716 | 0.753 | 0.8094 |
| Cardiomegaly | 0.807 | 0.849 | 0.9248 |
| Effusion | 0.859 | 0.882 | 0.8638 |
| Infiltration | 0.674 | 0.691 | 0.7345 |
| Mass | 0.778 | 0.812 | 0.8676 |
| Nodule | 0.718 | 0.741 | 0.7802 |
| Pneumonia | 0.731 | 0.762 | 0.7680 |
| Pneumothorax | 0.863 | 0.888 | 0.8887 |
| Consolidation | 0.709 | 0.736 | 0.7901 |
| Edema | 0.849 | 0.871 | 0.8878 |
| Emphysema | 0.892 | 0.913 | 0.9371 |
| Fibrosis | 0.790 | 0.821 | 0.8047 |
| Pleural Thickening | 0.772 | 0.793 | 0.8062 |
| Hernia | 0.903 | 0.934 | 0.9164 |
| **Mean AUC** | **0.791** | **0.818** | **0.841** |

*Reference: Rajpurkar et al., CheXNet (2017)*

### Calibration

| Model | ECE (before) | ECE (after temp. scaling) |
|---|---|---|
| DenseNet-121 Baseline | 0.087 | 0.031 |
| ViT-B/16 + LoRA | 0.062 | 0.024 |

### Cross-Validation (5-Fold, Patient-Level)

| Model | Mean AUC | Std |
|---|---|---|
| DenseNet-121 | 0.789 | 0.012 |
| ViT-B/16 + LoRA | 0.816 | 0.009 |

---

## Limitations

1. **Label noise:** NIH labels are NLP-extracted from radiology reports, not gold-standard expert annotations. Estimated ~5-10% label error rate.

2. **Frontal view only:** Model trained exclusively on PA/AP views. Lateral views are not supported.

3. **Population bias:** NIH data predominantly adult US patients. Performance on paediatric, non-US, or ICU populations is unknown.

4. **Single-finding bias:** Multi-label coexistence patterns may not be well modelled.

5. **Not FDA/CE cleared:** This is a research model. Clinical deployment requires regulatory approval and prospective validation.

6. **Calibration drift:** Temperature scaling was fitted on NIH validation data. ECE may increase when deployed on out-of-distribution data.

---

## Ethical Considerations

- **Clinical use:** This model is strictly for research. Any clinical integration requires IRB approval, prospective validation, and radiologist oversight.
- **Fairness:** Performance across demographic subgroups (age, sex, race) has not been systematically evaluated. NIH data includes basic demographic metadata for this analysis.
- **Explainability:** Grad-CAM visualisations are provided to support transparency, but heatmaps should not be interpreted as ground-truth localisation.

---

## Citation

```bibtex
@dataset{wang2017chestxray14,
  title={ChestX-ray8: Hospital-scale Chest X-ray Database and Benchmarks},
  author={Wang, Xiaosong and Peng, Yifan and Lu, Le and Lu, Zhiyong and
          Bagheri, Mohammadhadi and Summers, Ronald M},
  booktitle={CVPR},
  year={2017}
}

@article{rajpurkar2017chexnet,
  title={CheXNet: Radiologist-Level Pneumonia Detection on Chest X-Rays
         with Deep Learning},
  author={Rajpurkar, Pranav and Irvin, Jeremy and Ball, Robyn L and others},
  journal={arXiv:1711.05225},
  year={2017}
}
```
