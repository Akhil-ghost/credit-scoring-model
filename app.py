import streamlit as st
import pandas as pd
import numpy as np
import os
import json
import joblib
import torch
import torch.nn as nn
import matplotlib.pyplot as plt
import librosa
import scipy.io.wavfile as wav

# Define PyTorch Model (MLP Classifier) matching train_emotion_model.py
class EmotionMLP(nn.Module):
    def __init__(self, input_dim, hidden_dim1=64, hidden_dim2=32, num_classes=3):
        super(EmotionMLP, self).__init__()
        self.network = nn.Sequential(
            nn.Linear(input_dim, hidden_dim1),
            nn.ReLU(),
            nn.Dropout(0.2),
            nn.Linear(hidden_dim1, hidden_dim2),
            nn.ReLU(),
            nn.Dropout(0.2),
            nn.Linear(hidden_dim2, num_classes)
        )
        
    def forward(self, x):
        return self.network(x)

# Import functions directly from our files
from extract_features import extract_features_from_file
from generate_audio_data import create_synthetic_voice_wave

# Page Configuration
st.set_page_config(
    page_title="Speech Emotion Recognition Suite",
    page_icon="🎙️",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom Styling Injection
st.markdown("""
<style>
    @import url('https://fonts.googleapis.com/css2?family=Outfit:wght@300;400;600;800&display=swap');
    
    html, body, [class*="css"], .stMarkdown {
        font-family: 'Outfit', sans-serif;
    }
    
    .title-gradient {
        font-size: 2.8rem;
        font-weight: 800;
        background: linear-gradient(135deg, #9013FE, #4A90E2);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        margin-bottom: 0.2rem;
        letter-spacing: -1px;
    }
    
    .subtitle {
        font-size: 1.15rem;
        color: #6c757d;
        margin-bottom: 1.8rem;
        font-weight: 400;
    }
    
    .card {
        background-color: rgba(255, 255, 255, 0.05);
        border: 1px solid rgba(255, 255, 255, 0.1);
        border-radius: 12px;
        padding: 1.5rem;
        margin-bottom: 1rem;
        box-shadow: 0 4px 15px rgba(0, 0, 0, 0.1);
    }
</style>
""", unsafe_allow_html=True)

# Sidebar
st.sidebar.markdown("<h2 style='text-align: center; color: #9013FE;'>Control panel</h2>", unsafe_allow_html=True)
st.sidebar.markdown("This dashboard showcases the Speech Emotion Recognition model (Task 2).")
st.sidebar.markdown("---")
st.sidebar.markdown("### Technical Stack")
st.sidebar.info("""
- **Backend Framework**: Python
- **Deep Learning**: PyTorch CPU
- **Signal Processing**: Librosa, SciPy
- **Data Engineering**: Pandas, NumPy
- **Interactive UI**: Streamlit
""")

st.markdown("<div class='title-gradient'>Speech Emotion Recognition System</div>", unsafe_allow_html=True)
st.markdown("<div class='subtitle'>Real-time classification of emotions (Happy, Sad, Angry) from speech acoustic profiles using PyTorch Deep Learning.</div>", unsafe_allow_html=True)

# Load model and configurations
try:
    with open('emotion_metrics.json', 'r') as f:
        emotion_meta = json.load(f)
        history = emotion_meta['history']
        classification_rep = emotion_meta['classification_report']
        emotion_cm = np.array(emotion_meta['confusion_matrix'])
        accuracy_score_val = emotion_meta['accuracy']
        
    scaler_emotion = joblib.load('emotion_scaler.joblib')
    
    torch_model = EmotionMLP(input_dim=30)
    torch_model.load_state_dict(torch.load('emotion_model.pth'))
    torch_model.eval()
    
except Exception as e:
    st.error(f"Error loading models/configs. Error: {e}")
    st.stop()
    
tab_about_speech, tab_network_train, tab_real_time_ser = st.tabs([
    "🎙️ Acoustic Pipeline & Data", "📈 Neural Network Training Performance", "⚡ Real-Time Speech Emotion Predictor"
])

# Tab 1: Pipeline Details
with tab_about_speech:
    col_pp1, col_pp2 = st.columns([1, 1])
    with col_pp1:
        st.markdown("### Feature Extraction & Acoustic Science")
        st.markdown("""
        Extracting emotional nuances from audio requires mapping high-dimensional sound waveforms into a low-dimensional space of key acoustic descriptors. 
        
        Our processing pipeline extracts **30 features** for each speech file:
        
        1. **Mel-Frequency Cepstral Coefficients (MFCCs)** (26 features):
           - 13 MFCC means and 13 MFCC standard deviations calculated across time.
           - Captures the overall spectral envelope (timbre/vowels).
        2. **Root-Mean-Square (RMS) Energy** (2 features):
           - Mean and standard deviation of energy.
           - Represents loudness, intensity, and dynamics (e.g. Angry has high energy, Sad has low).
        3. **Spectral Centroid** (2 features):
           - Mean and standard deviation.
           - Reflects pitch brightness / sharpness.
        """)
        
    with col_pp2:
        st.markdown("### Emotional Voice Synthesis Profiles")
        st.markdown("""
        Our synthetic dataset simulates voice signals for three primary emotion categories based on voice pitch ($F_0$), harmonics, energy dynamics, and noise:
        
        - 😡 **Angry**: High fundamental pitch frequency, rapid frequency jitter/harshness, high energy, fast cadence (short duration).
        - 😢 **Sad**: Low pitch, slow/smooth vocal changes, quiet/soft volume envelopes, and slow pacing.
        - 😊 **Happy**: Playful frequency vibrato, sweeping pitch patterns, moderate-high volume, and moderate duration.
        """)
        
# Tab 2: Neural Network Performance
with tab_network_train:
    st.markdown(f"### PyTorch MLP Network Architecture")
    st.markdown("""
    The classifier is a Feedforward Multi-Layer Perceptron (MLP) built in **PyTorch**:
    - **Input Layer**: 30 features
    - **Hidden Layer 1**: 64 neurons (ReLU + Dropout 20%)
    - **Hidden Layer 2**: 32 neurons (ReLU + Dropout 20%)
    - **Output Layer**: 3 neurons (Softmax for class probabilities)
    """)
    
    col_metrics1, col_metrics2 = st.columns([1, 1.2])
    
    with col_metrics1:
        st.markdown("#### Training History curves")
        fig, ax1 = plt.subplots(figsize=(6, 3.5))
        ax1.plot(history['train_loss'], label='Train Loss', color='#9013FE', linewidth=2)
        ax1.plot(history['test_loss'], label='Test Loss', color='#4A90E2', linewidth=2, linestyle='--')
        ax1.set_xlabel('Epoch')
        ax1.set_ylabel('Cross-Entropy Loss')
        ax1.set_title('Loss Convergence')
        ax1.grid(True, alpha=0.3)
        ax1.legend()
        plt.tight_layout()
        st.pyplot(fig)
        
    with col_metrics2:
        st.markdown(f"#### Classification Performance (Test Acc: {accuracy_score_val*100:.1f}%)")
        report_df = pd.DataFrame(classification_rep).transpose()
        st.dataframe(report_df.style.format(precision=4), use_container_width=True)
        
        st.markdown("#### Test Confusion Matrix")
        fig_cm, ax_cm = plt.subplots(figsize=(4.5, 3))
        cax = ax_cm.matshow(emotion_cm, cmap=plt.cm.Purples, alpha=0.8)
        fig_cm.colorbar(cax)
        
        classes = ["happy", "sad", "angry"]
        for i in range(3):
            for j in range(3):
                ax_cm.text(j, i, str(emotion_cm[i, j]), va='center', ha='center', fontsize=12, fontweight='bold')
        ax_cm.set_xticklabels([''] + classes)
        ax_cm.set_yticklabels([''] + classes)
        ax_cm.set_xlabel('Predicted Class')
        ax_cm.set_ylabel('True Class')
        plt.tight_layout()
        st.pyplot(fig_cm)

# Tab 3: Real-Time Predictor
with tab_real_time_ser:
    st.markdown("### Live Acoustic Analysis")
    st.markdown("Select a sample, generate it on-the-fly, listen to it, visualize the signal, and run the classifier.")
    
    col_audio1, col_audio2 = st.columns([1, 1])
    
    with col_audio1:
        st.markdown("#### Step 1: Select Emotion & Duration")
        selected_emotion = st.selectbox("Select Emotion Profile to Synthesize", ["happy", "sad", "angry"])
        
        if selected_emotion == 'angry':
            default_duration = 1.3
        elif selected_emotion == 'sad':
            default_duration = 2.8
        else:
            default_duration = 1.8
            
        duration = st.slider("Audio Duration (seconds)", min_value=0.5, max_value=4.0, value=default_duration, step=0.1)
        
        gen_btn = st.button("Synthesize Audio Waveform", type="primary")
        
        if 'audio_path' not in st.session_state:
            st.session_state.audio_path = None
        if 'audio_emotion' not in st.session_state:
            st.session_state.audio_emotion = None
            
        if gen_btn:
            wave, sr = create_synthetic_voice_wave(selected_emotion, duration)
            temp_file = "temp_voice_sample.wav"
            wav.write(temp_file, sr, wave)
            st.session_state.audio_path = temp_file
            st.session_state.audio_emotion = selected_emotion
            st.success(f"Synthesized {duration:.1f}s '{selected_emotion}' audio wave successfully!")
            
        if st.session_state.audio_path and os.path.exists(st.session_state.audio_path):
            st.markdown("#### Step 2: Listen to Synthesized Voice Sample")
            st.audio(st.session_state.audio_path, format="audio/wav")
            
    with col_audio2:
        st.markdown("#### Step 3: Spectral & Waveform Visualization")
        if st.session_state.audio_path and os.path.exists(st.session_state.audio_path):
            y, sr = librosa.load(st.session_state.audio_path, sr=None)
            
            fig_wave, ax = plt.subplots(figsize=(6, 3.5))
            time_axis = np.linspace(0, len(y) / sr, len(y))
            ax.plot(time_axis, y, color='#9013FE', alpha=0.75)
            ax.set_title(f"Acoustic Waveform ({st.session_state.audio_emotion.capitalize()})", fontsize=10)
            ax.set_xlabel("Time (seconds)", fontsize=8)
            ax.set_ylabel("Amplitude", fontsize=8)
            ax.grid(True, alpha=0.3)
            plt.tight_layout()
            st.pyplot(fig_wave)
        else:
            st.info("Please generate an audio waveform to view its graphical representation.")
            
    st.markdown("---")
    
    if st.session_state.audio_path and os.path.exists(st.session_state.audio_path):
        st.markdown("### Step 4: Emotion Recognition Classification")
        predict_em_btn = st.button("Analyze Speech Signal", type="secondary")
        
        if predict_em_btn:
            features = extract_features_from_file(st.session_state.audio_path)
            
            if features is not None:
                features_reshaped = features.reshape(1, -1)
                features_scaled = scaler_emotion.transform(features_reshaped)
                
                with torch.no_grad():
                    input_tensor = torch.tensor(features_scaled, dtype=torch.float32)
                    logits = torch_model(input_tensor)
                    probs = nn.functional.softmax(logits, dim=1).numpy()[0]
                    
                predicted_class_idx = np.argmax(probs)
                emotions_list = ["happy", "sad", "angry"]
                predicted_emotion = emotions_list[predicted_class_idx]
                
                col_p1, col_p2 = st.columns([1, 1])
                
                with col_p1:
                    emoji_map = {"happy": "😊 Happy", "sad": "😢 Sad", "angry": "😡 Angry"}
                    st.markdown("#### Neural Network Recognition Result")
                    st.markdown(f"### Predicted Emotion: **{emoji_map[predicted_emotion]}**")
                    
                    if predicted_emotion == st.session_state.audio_emotion:
                        st.success("Correct classification!")
                    else:
                        st.warning("Mismatch in classification.")
                        
                with col_p2:
                    st.markdown("#### Prediction Confidence Distribution")
                    conf_df = pd.DataFrame({
                        'Emotion': ['Happy 😊', 'Sad 😢', 'Angry 😡'],
                        'Confidence Score': probs
                    })
                    st.bar_chart(conf_df.set_index('Emotion'))
