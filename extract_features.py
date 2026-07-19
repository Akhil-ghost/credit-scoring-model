import os
import glob
import numpy as np
import pandas as pd
import librosa
import warnings

# Suppress librosa warnings about PySoundFile falling back to audioread
warnings.filterwarnings("ignore", category=UserWarning)

def extract_features_from_file(file_path):
    try:
        # Load audio file (librosa converts it to floating point and resamples to sr=22050 by default)
        y, sr = librosa.load(file_path, sr=None)
        
        # 1. Extract MFCCs (13 coefficients)
        mfccs = librosa.feature.mfcc(y=y, sr=sr, n_mfcc=13)
        
        # Calculate mean and standard deviation across time frames
        mfccs_mean = np.mean(mfccs, axis=1)
        mfccs_std = np.std(mfccs, axis=1)
        
        # 2. Extract RMS energy
        rms = librosa.feature.rms(y=y)
        rms_mean = np.mean(rms)
        rms_std = np.std(rms)
        
        # 3. Extract Spectral Centroid (pitch brightness indicator)
        centroid = librosa.feature.spectral_centroid(y=y, sr=sr)
        centroid_mean = np.mean(centroid)
        centroid_std = np.std(centroid)
        
        # Concatenate features into a single 1D array
        feature_vector = np.hstack([
            mfccs_mean,   # 13 features
            mfccs_std,    # 13 features
            rms_mean,     # 1 feature
            rms_std,      # 1 feature
            centroid_mean,# 1 feature
            centroid_std  # 1 feature
        ])
        
        return feature_vector
    except Exception as e:
        print(f"Error extracting features from {file_path}: {e}")
        return None

def process_dataset():
    base_dir = "audio_dataset"
    emotions = ["happy", "sad", "angry"]
    emotion_mapping = {"happy": 0, "sad": 1, "angry": 2}
    
    print(f"Extracting features from audio dataset in '{base_dir}'...")
    
    data = []
    
    for emotion in emotions:
        folder_path = os.path.join(base_dir, emotion, "*.wav")
        files = glob.glob(folder_path)
        print(f"Found {len(files)} files for emotion '{emotion}'")
        
        for f in files:
            features = extract_features_from_file(f)
            if features is not None:
                row = list(features) + [emotion_mapping[emotion], emotion]
                data.append(row)
                
    # Create feature column names
    num_mfcc = 13
    columns = (
        [f"mfcc_mean_{i}" for i in range(num_mfcc)] +
        [f"mfcc_std_{i}" for i in range(num_mfcc)] +
        ["rms_mean", "rms_std", "centroid_mean", "centroid_std"] +
        ["label", "emotion_name"]
    )
    
    df = pd.DataFrame(data, columns=columns)
    output_path = "speech_emotion_features.csv"
    df.to_csv(output_path, index=False)
    
    print(f"Features successfully extracted and saved to: {output_path}")
    print(f"Dataset shape: {df.shape}")
    print(f"Features preview:\n{df.head(2)}")

if __name__ == "__main__":
    process_dataset()
