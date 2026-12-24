# BanglaGuard — Multi-Class Bangla Cyberbullying Detection System

**BanglaGuard** is an end-to-end Natural Language Processing (NLP) research project and real-time web moderation platform for detecting five categories of cyberbullying (`not bully`, `troll`, `sexual`, `religious`, `threat`) in Bengali social media comments.

Developed for **CSE 414: Natural Language Processing Lab** (Department of CSE, Green University of Bangladesh).

---

## Key Highlights

- **Leakage-Free Corpus Audit:** Deduplicated the 44,001-comment Bengali Facebook dataset (`bangla_online_comments_dataset.xlsx`, *arXiv:2106.04506*) to **43,406 unique comments** (removing 595 duplicate entries) with a fixed stratified **80% / 10% / 10%** split (`34,724 / 4,341 / 4,341`).
- **Bengali Unicode Tokenization Fix:** Eliminated silent word truncation caused by standard regex `\b` boundaries stripping trailing Bengali vowel signs (*kar/fala*, `U+09BE–U+09CD`) across **47.48%** of corpus tokens.
- **Hybrid Morphology-Aware Model (`BanglaGuard-SVM`):** Combines Bangla-safe Word n-grams `(1, 2)` + word-boundary Character n-grams `(3, 5)` with class-balanced weights and 3-fold Platt probability calibration — achieving **84.22% Test Accuracy**, **82.35% Macro F1**, **0.962 Macro ROC-AUC**, and **2.42 ms/comment** CPU inference latency.
- **12-Model Comparative Benchmark:** Evaluated Classical ML (`MultinomialNB`, `ComplementNB`, `Random Forest`, `Logistic Regression`, `LinearSVC`), PyTorch Sequence Deep Learning (`SimpleRNN`, `BiLSTM`, `BiGRU`), Subword ML, and Proposed Hybrid Ensemble models, plus a **Google Colab T4 GPU Notebook** with fine-tuned `csebuetnlp/banglabert`.
- **Standalone Real-Time Web App:** Interactive Flask web interface featuring Live Comment Detector, Batch CSV Moderation, 44k Dataset Explorer, and Model Analytics.

---

## Benchmark Summary (Unseen Test Set, N = 4,341)

| Model | Paradigm | Accuracy | Macro F1 | Weighted F1 | Threat F1 | CPU Latency |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| **BanglaGuard-SVM (Word+Char Cal. SVM)** | **Proposed Hybrid** | **84.22%** | **82.35%** | **84.10%** | 72.60% | **2.42 ms** |
| BanglaGuard-Ensemble (Soft-Voting) | Proposed Hybrid | 84.01% | 82.27% | 83.90% | 73.22% | 11.57 ms |
| Char-WB TF-IDF + Calibrated SVM | Subword ML | 84.15% | 82.21% | 84.03% | 72.05% | 1.58 ms |
| BanglaGuard-LR (Word+Char LogReg) | Proposed Hybrid | 83.23% | 81.77% | 83.21% | 73.87% | 3.17 ms |
| BiGRU (PyTorch) | Deep Learning | 79.27% | 78.80% | 79.35% | **74.52%** | 4.51 ms |
| BiLSTM (PyTorch) | Deep Learning | 79.31% | 78.47% | 79.28% | 73.14% | 1.26 ms |
| Logistic Regression (Word TF-IDF) | Classical ML | 79.01% | 78.07% | 79.06% | 72.28% | 1.22 ms |
| Linear SVM (Word TF-IDF) | Classical ML | 79.20% | 77.62% | 79.16% | 69.19% | 0.61 ms |
| SimpleRNN (PyTorch) | Deep Learning | 76.66% | 76.30% | 76.84% | 71.76% | 0.74 ms |
| Multinomial NB (Word TF-IDF) | Classical ML | 74.22% | 70.48% | 73.83% | 57.48% | 1.36 ms |

---

## Project Structure

```text
├── app.py                                           # Flask REST API & Web App server
├── train_local_model.py                             # Local model training & analytics generator
├── start_webapp.bat                                 # One-click Windows launcher
├── requirements.txt                                 # Python dependencies
├── bangla_online_comments_dataset.xlsx              # 44,001-comment Bangla dataset
├── CSE414_Bangla_Cyberbullying_Detection_Project.ipynb  # Complete Google Colab notebook (ML + RNN/LSTM/GRU + BanglaBERT + Gradio)
├── BanglaGuard_CSE414_Presentation.pptx             # 10-slide academic presentation
├── IEEE_Conference_Paper/                           # IEEEtran LaTeX source, BibTeX & 300-DPI figures
├── IEEE_Conference_Paper_Overleaf.zip               # Ready-to-upload Overleaf project archive
├── saved_models/                                    # Serialized local model & analytics JSON
├── templates/index.html                             # Web UI template
└── static/                                          # Web UI styles & JS logic
```

---

## Quick Start (Run Web App Locally)

1. **Install dependencies:**
   ```bash
   pip install -r requirements.txt
   ```

2. **Launch the web application:**
   ```bash
   python app.py
   ```
   Your browser will automatically open at `http://127.0.0.1:5000`.  
   *(Optional: run `python train_local_model.py` to retrain the local model from scratch.)*

---

## Team Members

- **Md. Ekra Islam Ohi** — ID: `232002068`
- **Ayshi Sarkar** — ID: `232002079`
- **Prosun**

---

## License

This project is licensed under the [MIT License](LICENSE).
