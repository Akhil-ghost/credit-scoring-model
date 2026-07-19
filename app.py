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
import soundfile as sf
import scipy.io.wavfile as wav

# Import the PyTorch MLP model from our training script
from train_emotion_model import EmotionMLP
from extract_features import extract_features_from_file
from generate_audio_data import create_synthetic_voice_wave

# Page Configuration
st.set_page_config(
    page_title="Intelligence Suite: ML & DL Showcase",
    page_icon="🤖",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom Styling Injection
st.markdown("""
<style>
    @import url('https://fonts.googleapis.com/css2?family=Outfit:wght@300;400;600;800&display=swap');
    
    /* Global Font overrides */
    html, body, [class*="css"], .stMarkdown {
        font-family: 'Outfit', sans-serif;
    }
    
    /* Header Gradient styling */
    .title-gradient {
        font-size: 2.8rem;
        font-weight: 800;
        background: linear-gradient(135deg, #4A90E2, #9013FE);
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
    
    /* Card design */
    .card {
        background-color: rgba(255, 255, 255, 0.05);
        border: 1px solid rgba(255, 255, 255, 0.1);
        border-radius: 12px;
        padding: 1.5rem;
        margin-bottom: 1rem;
        box-shadow: 0 4px 15px rgba(0, 0, 0, 0.1);
    }
    
    /* Highlight boxes */
    .highlight-value {
        font-size: 1.8rem;
        font-weight: 700;
        color: #4A90E2;
    }
</style>
""", unsafe_allow_html=True)

# ----------------- Side Bar -----------------
st.sidebar.markdown("<h2 style='text-align: center; color: #9013FE;'>Control Center</h2>", unsafe_allow_html=True)
st.sidebar.markdown("Select which Machine Learning showcase to view and interact with:")
app_mode = st.sidebar.radio(
    "Choose Task Dashboard",
    ["💳 Task 1: Credit Scoring Model", "🎙️ Task 2: Speech Emotion Recognition"]
)

st.sidebar.markdown("---")
st.sidebar.markdown("### Technical Stack")
st.sidebar.info("""
- **Backend Framework**: Python 3.14
- **Classical ML**: Scikit-Learn, XGBoost
- **Deep Learning**: PyTorch CPU
- **Signal Processing**: Librosa, SciPy
- **Data Engineering**: Pandas, NumPy
- **Interactive UI**: Streamlit
""")

# ----------------- Task 1: Credit Scoring Model -----------------
if app_mode == "💳 Task 1: Credit Scoring Model":
    st.markdown("<div class='title-gradient'>Credit Scoring Classification Model</div>", unsafe_allow_html=True)
    st.markdown("<div class='subtitle'>Predicting individual creditworthiness using financial history indicators.</div>", unsafe_allow_html=True)
    
    # Load data & metrics
    try:
        df_credit = pd.read_csv('credit_scoring_data.csv')
        with open('credit_metrics.json', 'r') as f:
            credit_meta = json.load(f)
            best_model_name = credit_meta['best_model_name']
            metrics_summary = credit_meta['metrics']
    except Exception as e:
        st.error(f"Error loading models or dataset. Please make sure training ran successfully. Error: {e}")
        st.stop()
        
    tab_overview, tab_training, tab_predictor = st.tabs([
        "📊 Dataset Overview", "🎯 Model Performance & Metrics", "🔮 Real-Time Creditworthiness Predictor"
    ])
    
    # Tab 1: Dataset Overview
    with tab_overview:
        col_desc, col_stats = st.columns([1, 1])
        with col_desc:
            st.markdown("### About the Credit Scoring Dataset")
            st.markdown("""
            A custom financial behavior dataset of **1,500 clients** was synthesized to build this credit score predictor. 
            The target variable `Creditworthy` classifies whether a client is a low credit risk (1) or a high credit risk/potential default (0).
            
            **Key Features Included:**
            - **Age**: Customer's age (18 - 75).
            - **Annual Income ($)**: Customer's annual earnings.
            - **Credit Score History**: Underlying rating indicator (300 - 850).
            - **Total Debt ($)**: Outstanding debt balance.
            - **Debt-to-Income (DTI) Ratio**: Calculated proportion of debt relative to annual income.
            - **Credit Utilization Ratio**: Ratio of credit spent to total limit available (0.0 - 1.0).
            - **Missed Payments (Last 2 Years)**: Total number of late repayments.
            - **Employment Duration (Years)**: Years spent in active employment.
            - **Open Accounts**: Number of active lines of credit.
            """)
            
            # Show class distribution
            counts = df_credit['Creditworthy'].value_counts()
            dist_df = pd.DataFrame({
                'Risk Class': ['High Risk (0)', 'Creditworthy (1)'],
                'Count': [counts.get(0, 0), counts.get(1, 0)],
                'Percentage': [f"{counts.get(0,0)/len(df_credit)*100:.1f}%", f"{counts.get(1,0)/len(df_credit)*100:.1f}%"]
            })
            st.markdown("#### Risk Class Distribution")
            st.dataframe(dist_df, use_container_width=True)
            
        with col_stats:
            st.markdown("### Dataset Sample Preview")
            st.dataframe(df_credit.head(8), use_container_width=True)
            
            # Simple Matplotlib distribution plots
            st.markdown("#### Credit Score History Distribution")
            fig, ax = plt.subplots(figsize=(6, 3))
            ax.hist(df_credit['Credit_Score_History'], bins=30, color='#4A90E2', edgecolor='white', alpha=0.8)
            ax.set_title("Distribution of Credit Scores", fontsize=10)
            ax.set_xlabel("Credit Score", fontsize=8)
            ax.set_ylabel("Frequency", fontsize=8)
            ax.grid(True, linestyle='--', alpha=0.3)
            plt.tight_layout()
            st.pyplot(fig)
            
    # Tab 2: Model Performance & Metrics
    with tab_training:
        st.markdown(f"### Model Training Results Summary")
        st.markdown(f"We trained three algorithms to predict creditworthiness. The best model selected by F1-Score is: **{best_model_name}**")
        
        # Display Metrics in columns
        model_names = list(metrics_summary.keys())
        cols = st.columns(len(model_names))
        
        for idx, name in enumerate(model_names):
            m = metrics_summary[name]
            with cols[idx]:
                st.markdown(f"""
                <div class='card'>
                    <h4 style='color: #4A90E2; margin-top: 0;'>{name}</h4>
                    <p style='margin: 3px 0;'>Accuracy: <b>{m['accuracy']:.4f}</b></p>
                    <p style='margin: 3px 0;'>Precision: <b>{m['precision']:.4f}</b></p>
                    <p style='margin: 3px 0;'>Recall: <b>{m['recall']:.4f}</b></p>
                    <p style='margin: 3px 0; color: #9013FE;'><b>F1-Score: {m['f1_score']:.4f}</b></p>
                    <p style='margin: 3px 0;'>ROC-AUC: <b>{m['roc_auc']:.4f}</b></p>
                </div>
                """, unsafe_allow_html=True)
                
        # Compare metrics visually using a bar chart
        st.markdown("### Comparative Performance Chart")
        metrics_df = pd.DataFrame({
            'Model': model_names,
            'Accuracy': [metrics_summary[n]['accuracy'] for n in model_names],
            'Precision': [metrics_summary[n]['precision'] for n in model_names],
            'Recall': [metrics_summary[n]['recall'] for n in model_names],
            'F1-Score': [metrics_summary[n]['f1_score'] for n in model_names],
            'ROC-AUC': [metrics_summary[n]['roc_auc'] for n in model_names]
        }).set_index('Model')
        
        st.bar_chart(metrics_df, height=300)
        
        # Plot Confusion Matrix for best model
        st.markdown("### Best Model Confusion Matrix")
        best_cm = np.array(metrics_summary[best_model_name]['confusion_matrix'])
        
        fig, ax = plt.subplots(figsize=(4, 3))
        cax = ax.matshow(best_cm, cmap=plt.cm.Blues, alpha=0.8)
        fig.colorbar(cax)
        
        for i in range(2):
            for j in range(2):
                ax.text(j, i, str(best_cm[i, j]), va='center', ha='center', fontsize=12, fontweight='bold')
                
        ax.set_xticklabels([''] + ['High Risk', 'Creditworthy'])
        ax.set_yticklabels([''] + ['High Risk', 'Creditworthy'])
        ax.set_xlabel('Predicted Label')
        ax.set_ylabel('True Label')
        ax.set_title(f"Confusion Matrix ({best_model_name})", fontsize=10)
        plt.tight_layout()
        st.pyplot(fig)
        
    # Tab 3: Real-Time Predictor
    with tab_predictor:
        st.markdown("### Test Custom Client Profile")
        st.markdown("Adjust parameters below to dynamically predict creditworthiness and calculate probability of approval.")
        
        form_col1, form_col2 = st.columns([1, 1])
        
        with form_col1:
            age = st.slider("Client Age", min_value=18, max_value=80, value=35, step=1)
            annual_income = st.number_input("Annual Income ($)", min_value=10000, max_value=500000, value=65000, step=5000)
            credit_score = st.slider("Credit Score History", min_value=300, max_value=850, value=650, step=10)
            total_debt = st.number_input("Total Debt ($)", min_value=0, max_value=300000, value=15000, step=1000)
            
        with form_col2:
            num_accounts = st.slider("Number of Open Credit Accounts", min_value=1, max_value=25, value=6, step=1)
            missed_payments = st.slider("Missed Payments (Last 2 Years)", min_value=0, max_value=10, value=0, step=1)
            employment_years = st.slider("Employment Duration (Years)", min_value=0.0, max_value=40.0, value=5.5, step=0.5)
            credit_utilization = st.slider("Credit Utilization Ratio", min_value=0.0, max_value=1.0, value=0.3, step=0.01)
            
        # Run inference
        # Load scaler & model
        scaler = joblib.load('credit_scaler.joblib')
        model = joblib.load('credit_model.joblib')
        
        # Features schema matching generate_credit_data
        # ['Age', 'Annual_Income', 'Credit_Score_History', 'Total_Debt', 'Debt_to_Income_Ratio', 
        #  'Number_of_Open_Accounts', 'Missed_Payments_Last_2_Years', 'Employment_Duration_Years', 'Credit_Utilization_Ratio']
        dti = round(total_debt / annual_income, 4) if annual_income > 0 else 0
        
        input_data = pd.DataFrame({
            'Age': [age],
            'Annual_Income': [annual_income],
            'Credit_Score_History': [credit_score],
            'Total_Debt': [total_debt],
            'Debt_to_Income_Ratio': [dti],
            'Number_of_Open_Accounts': [num_accounts],
            'Missed_Payments_Last_2_Years': [missed_payments],
            'Employment_Duration_Years': [employment_years],
            'Credit_Utilization_Ratio': [credit_utilization]
        })
        
        st.markdown("---")
        
        # Scaled prediction
        input_scaled = scaler.transform(input_data)
        
        # Depending on best model, we call predict and predict_proba
        # XGBoost works similarly to sklearn models
        prediction = model.predict(input_scaled)[0]
        probabilities = model.predict_proba(input_scaled)[0]
        prob_creditworthy = probabilities[1]
        
        predict_btn = st.button("Evaluate Creditworthiness Profile", type="primary")
        
        if predict_btn:
            # Displays
            col_res1, col_res2 = st.columns([1.5, 1])
            with col_res1:
                st.markdown("#### Evaluation Assessment Verdict")
                if prediction == 1:
                    st.success(f"### 🎉 Approved (Low Risk)\nThis client has a high probability of being creditworthy. Expected repayment rate is strong.")
                else:
                    st.error(f"### ⚠️ Rejected (High Risk)\nThis client displays high-risk financial markers. Credit application rejected.")
                    
            with col_res2:
                st.markdown("#### Creditworthiness Probability Gauge")
                # Show probability bar
                st.metric(label="Approval Probability", value=f"{prob_creditworthy * 100:.2f}%")
                st.progress(float(prob_creditworthy))
                st.caption("Threshold: 50.0% probability required for approval decision.")


# ----------------- Task 2: Speech Emotion Recognition -----------------
elif app_mode == "🎙️ Task 2: Speech Emotion Recognition":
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
        
        # Load weights into new model instance
        torch_model = EmotionMLP(input_dim=30)
        torch_model.load_state_dict(torch.load('emotion_model.pth'))
        torch_model.eval()
        
    except Exception as e:
        st.error(f"Error loading models/configs. Please run the training pipeline. Error: {e}")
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
            # Create Loss curve plot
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
            # Show Classification Report
            report_df = pd.DataFrame(classification_rep).transpose()
            st.dataframe(report_df.style.format(precision=4), use_container_width=True)
            
            # Confusion matrix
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
            
            # Generate WAV button
            gen_btn = st.button("Synthesize Audio Waveform", type="primary")
            
            # Use session state to store generated audio path
            if 'audio_path' not in st.session_state:
                st.session_state.audio_path = None
            if 'audio_emotion' not in st.session_state:
                st.session_state.audio_emotion = None
                
            if gen_btn:
                # Generate wave
                wave, sr = create_synthetic_voice_wave(selected_emotion, duration)
                temp_file = "temp_voice_sample.wav"
                wav.write(temp_file, sr, wave)
                st.session_state.audio_path = temp_file
                st.session_state.audio_emotion = selected_emotion
                st.success(f"Synthesized {duration:.1f}s '{selected_emotion}' audio wave successfully!")
                
            if st.session_state.audio_path and os.path.exists(st.session_state.audio_path):
                st.markdown("#### Step 2: Listen to Synthesized Voice Sample")
                # Play audio in streamlit
                st.audio(st.session_state.audio_path, format="audio/wav")
                
        with col_audio2:
            st.markdown("#### Step 3: Spectral & Waveform Visualization")
            if st.session_state.audio_path and os.path.exists(st.session_state.audio_path):
                # Load audio for plotting
                y, sr = librosa.load(st.session_state.audio_path, sr=None)
                
                # Plot waveform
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
                # Extract features
                features = extract_features_from_file(st.session_state.audio_path)
                
                if features is not None:
                    # Reshape for single sample prediction
                    features_reshaped = features.reshape(1, -1)
                    
                    # Scale features
                    features_scaled = scaler_emotion.transform(features_reshaped)
                    
                    # Pass through network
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
                        
                        # Match label check
                        if predicted_emotion == st.session_state.audio_emotion:
                            st.success("Correct classification! The model accurately recognized the synthesized voice properties.")
                        else:
                            st.warning("Mismatch in classification. The network interpreted these specific frequency/amplitude characteristics differently.")
                            
                    with col_p2:
                        st.markdown("#### Prediction Confidence Distribution")
                        conf_df = pd.DataFrame({
                            'Emotion': ['Happy 😊', 'Sad 😢', 'Angry 😡'],
                            'Confidence Score': probs
                        })
                        st.bar_chart(conf_df.set_index('Emotion'))
