# utils_audio.py
import os
import numpy as np
import librosa
import soundfile as sf
import matplotlib.pyplot as plt

def load_audio(path, sr=22050, duration=None):
    # returns mono signal
    y, _sr = librosa.load(path, sr=sr, mono=True, duration=duration)
    return y

def log_mel_spectrogram(y, sr=22050, n_mels=128, n_fft=2048, hop_length=512):
    # returns shape (n_mels, frames)
    S = librosa.feature.melspectrogram(y=y, sr=sr, n_mels=n_mels,
                                       n_fft=n_fft, hop_length=hop_length, power=2.0)
    S_db = librosa.power_to_db(S, ref=np.max)
    return S_db

def pad_or_truncate(y, sr, target_dur):
    target_len = int(sr * target_dur)
    if len(y) > target_len:
        return y[:target_len]
    elif len(y) < target_len:
        return np.pad(y, (0, target_len - len(y)), mode='constant')
    else:
        return y

def plot_mel(S_db, out_path=None):
    plt.figure(figsize=(6,4))
    librosa.display.specshow(S_db, sr=22050, x_axis='time', y_axis='mel')
    plt.colorbar(format='%+2.0f dB')
    if out_path:
        plt.savefig(out_path)
    else:
        plt.show()   

def save_npy(arr, path):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    np.save(path, arr)
