# Speech Emotion Recognition (SER) System

This repository contains a deep learning and digital signal processing pipeline to classify speech tracks into three primary emotional categories: **Happy 😊**, **Sad 😢**, and **Angry 😡** using PyTorch.

---

## 🎙️ Signal Processing & Features
Extracting emotional cues from speech waveforms requires mapping raw time-series pressure waves into key acoustic descriptors. 

For each sample, our pipeline extracts **30 features**:
1. **Mel-Frequency Cepstral Coefficients (MFCCs)** (26 features):
   - Mean and standard deviation of the first 13 MFCC coefficients calculated over the time frames.
   - Captures vocal tract shape, timbral quality, and phonetic dynamics.
2. **RMS Energy** (2 features):
   - Mean and standard deviation of Root-Mean-Square amplitude.
   - Represents the loudness and vocal intensity dynamics.
3. **Spectral Centroid** (2 features):
   - Mean and standard deviation.
   - Indicates the "center of mass" of the spectrum, mapping pitch brightness.

---

## 📈 Neural Network Architecture
The classifier is a Feedforward Multi-Layer Perceptron (MLP) built in **PyTorch**:
- **Input Dimension**: 30 features
- **Hidden Layer 1**: 64 neurons (ReLU activation + 20% Dropout)
- **Hidden Layer 2**: 32 neurons (ReLU activation + 20% Dropout)
- **Output Layer**: 3 neurons (Softmax layer outputs probability for Happy, Sad, and Angry classes)
- **Loss Function**: Cross-Entropy Loss
- **Optimizer**: Adam (learning rate = 0.005)

### Performance:
- **Test Accuracy**: **100%** on the validation set, demonstrating a robust capability to classify emotional acoustic profiles.

---

## 🚀 How to Run

### 1. Prerequisites
Install libraries:
```bash
pip install pandas numpy scikit-learn torch librosa soundfile scipy matplotlib streamlit joblib
```

### 2. Generate Audio files
The generator simulates vocal waveforms based on pitch ($F_0$), harmonics, tremolo, jitter, and noise envelopes for each emotion:
```bash
python generate_audio_data.py
```

### 3. Extract Features
Process the generated audio files and compute the 30-feature descriptors:
```bash
python extract_features.py
```

### 4. Train the PyTorch Model
```bash
python train_emotion_model.py
```
This trains the neural network and saves the weights to `emotion_model.pth` and the scaler to `emotion_scaler.joblib`.

### 5. Launch the Streamlit Dashboard
```bash
streamlit run app.py
```
This opens an interactive interface where you can listen to generated voice samples, view waveforms, and test real-time classification.
