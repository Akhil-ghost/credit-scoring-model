import numpy as np
import scipy.io.wavfile as wav
import os

def create_synthetic_voice_wave(emotion, duration, sr=22050):
    t = np.linspace(0, duration, int(sr * duration), endpoint=False)
    
    # Define emotional voice parameters
    if emotion == 'angry':
        # Angry: High pitch, rapid vibrato, loud, added noise for harshness
        base_f = np.random.uniform(280, 360)
        # Rapid vibrato (jitter)
        f_mod = 15 * np.sin(2 * np.pi * 12 * t) + np.random.normal(0, 5, size=t.shape)
        f_t = base_f + f_mod
        
        # Phase integration for frequency modulation
        phase = 2 * np.pi * np.cumsum(f_t) / sr
        # Waveform with rich harmonics
        wave = np.sin(phase) + 0.6 * np.sin(2 * phase) + 0.3 * np.sin(3 * phase)
        # Add high-frequency noise (roughness)
        noise = np.random.normal(0, 0.25, size=t.shape)
        wave = wave + noise
        
        # Envelope: aggressive start, quick decay
        envelope = np.ones_like(t)
        ramp_len = int(0.05 * sr)
        envelope[:ramp_len] = np.linspace(0, 1, ramp_len)
        decay_len = int(0.2 * sr)
        envelope[-decay_len:] = np.linspace(1, 0, decay_len)
        
        wave = wave * envelope * 0.7
        
    elif emotion == 'sad':
        # Sad: Low pitch, slow/subtle vibrato, soft/quiet, very clean/smooth
        base_f = np.random.uniform(110, 140)
        f_mod = 2 * np.sin(2 * np.pi * 2.5 * t)
        f_t = base_f + f_mod
        
        phase = 2 * np.pi * np.cumsum(f_t) / sr
        # Soft harmonics (damped higher frequencies)
        wave = np.sin(phase) + 0.3 * np.sin(2 * phase) + 0.05 * np.sin(3 * phase)
        
        # Envelope: slow attack, slow decay
        envelope = np.ones_like(t)
        ramp_len = int(0.3 * sr)
        envelope[:ramp_len] = np.linspace(0, 1, ramp_len)
        decay_len = int(0.4 * sr)
        envelope[-decay_len:] = np.linspace(1, 0, decay_len)
        
        wave = wave * envelope * 0.25
        
    elif emotion == 'happy':
        # Happy: Moderate-high pitch, musical vibrato (playful pitch changes), moderate volume
        base_f = np.random.uniform(200, 250)
        # Slow, expressive frequency modulation (intonation curve)
        f_mod = 25 * np.sin(2 * np.pi * 4 * t)
        # Let's add a slow upward/downward drift
        drift = 15 * np.sin(2 * np.pi * 0.5 * t)
        f_t = base_f + f_mod + drift
        
        phase = 2 * np.pi * np.cumsum(f_t) / sr
        # Rich but clean harmonics
        wave = np.sin(phase) + 0.5 * np.sin(2 * phase) + 0.25 * np.sin(3 * phase)
        
        # Envelope: moderate attack and decay
        envelope = np.ones_like(t)
        ramp_len = int(0.15 * sr)
        envelope[:ramp_len] = np.linspace(0, 1, ramp_len)
        decay_len = int(0.25 * sr)
        envelope[-decay_len:] = np.linspace(1, 0, decay_len)
        
        wave = wave * envelope * 0.45
        
    else:
        raise ValueError("Unknown emotion")
        
    # Clip to float32 range
    wave = np.clip(wave, -1.0, 1.0)
    # Convert to 16-bit PCM integer for standard WAV file format compatibility
    wave_int = (wave * 32767).astype(np.int16)
    return wave_int, sr

def generate_dataset(samples_per_emotion=40):
    base_dir = "audio_dataset"
    emotions = ["happy", "sad", "angry"]
    
    print(f"Generating synthetic speech audio files in '{base_dir}'...")
    
    for em in emotions:
        os.makedirs(os.path.join(base_dir, em), exist_ok=True)
        
    np.random.seed(42)
    
    for emotion in emotions:
        print(f"Generating {samples_per_emotion} files for emotion: '{emotion}'...")
        for i in range(samples_per_emotion):
            # Durations differ slightly to reflect emotion pace
            if emotion == 'angry':
                duration = np.random.uniform(1.0, 1.6)
            elif emotion == 'sad':
                duration = np.random.uniform(2.4, 3.2)
            else: # happy
                duration = np.random.uniform(1.5, 2.2)
                
            wave, sr = create_synthetic_voice_wave(emotion, duration, sr=22050)
            
            filename = os.path.join(base_dir, emotion, f"{emotion}_{i:03d}.wav")
            wav.write(filename, sr, wave)
            
    print("Audio dataset generation complete!")

if __name__ == "__main__":
    generate_dataset()
