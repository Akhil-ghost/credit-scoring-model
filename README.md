# Intelligence Suite: Credit Scoring & Speech Emotion Recognition

This repository contains two machine learning and deep learning applications developed for the CodeAlpha internship tasks:

1. **Task 1: Credit Scoring Model (Machine Learning Classification)**
2. **Task 2: Speech Emotion Recognition (Deep Learning Signal Processing)**

Both models are fully integrated into a premium, interactive multi-tab **Streamlit Dashboard** that allows you to inspect data distributions, review training metrics, and make real-time predictions.

---

## 💳 Task 1: Credit Scoring Model
Predicts individual creditworthiness (`1` for Approved/Low Risk, `0` for Rejected/High Risk) using synthetic financial history data.

### Features
- **Age, Annual Income, Credit Score History, Total Debt, Debt-to-Income (DTI) Ratio, Credit Utilization Ratio, Open Accounts, Missed Payments, Employment Duration**.
- Compares baseline **Logistic Regression**, **Random Forest**, and **XGBoost**.

### Model Performance
- **Best Model**: Logistic Regression (F1-score: **0.6456**, ROC-AUC: **0.8746**)

---

## 🎙️ Task 2: Speech Emotion Recognition (SER)
Classifies vocal tracks into three emotion classes: **Happy 😊**, **Sad 😢**, and **Angry 😡** using deep learning in PyTorch.

### Pipeline
1. **Audio Synthesis**: Generates emotional voice signals by modifying frequency ($F_0$), tremolo/vibrato modulation, noise jitter, and amplitude envelope curves.
2. **Feature Extraction**: Extracts 30 features per voice sample:
   - **MFCCs** (26 features): Means and standard deviations of the first 13 Mel-Frequency Cepstral Coefficients.
   - **RMS Energy** (2 features): Overall sound intensity dynamics.
   - **Spectral Centroid** (2 features): Spectral brightness/timbre.
3. **Classifier**: A custom multi-layer feedforward neural network in PyTorch.

### Model Performance
- **Test Accuracy**: **100%** on the validation set due to clear physical vocal characteristics.

---

## 🚀 How to Install and Run

### 1. Prerequisites & Dependencies
Install requirements:
```bash
pip install pandas numpy scikit-learn xgboost torch librosa soundfile scipy matplotlib streamlit joblib
```

### 2. Prepare the Pipelines
To generate datasets and train models for both tasks, run the following scripts in order:

```bash
# Task 1: Generate credit data & train classifier
python generate_credit_data.py
python train_credit_model.py

# Task 2: Generate audio waveforms, extract MFCCs, and train PyTorch network
python generate_audio_data.py
python extract_features.py
python train_emotion_model.py
```

### 3. Run Interactive Streamlit Dashboard
To launch the dashboard application:
```bash
streamlit run app.py
```
This will start a local server (typically at `http://localhost:8501`) presenting both tasks, interactive inputs for credit prediction, and on-the-fly voice synthesis with real-time emotion classification.
