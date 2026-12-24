@echo off
cd /d "%~dp0"
echo ================================================================
echo   Starting BanglaGuard NLP — Cyberbullying Detection Web App
echo   CSE 414 Natural Language Processing Lab Project
echo ================================================================
if not exist "saved_models\bangla_tfidf_svm_model.joblib" (
    echo Local model not found. Training local model first...
    python train_local_model.py
)
python app.py
pause
