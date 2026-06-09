# data_prep.py
"""
Preprocess raw wav audio into log-mel spectrogram numpy arrays for training.
Usage:
  python data_prep.py --src_dir data/raw --out_dir data/processed --sr 22050 --dur 3.0
"""

import os
import argparse
import numpy as np
from tqdm import tqdm
from glob import glob
import librosa
from audiomentations import Compose, AddGaussianNoise, TimeStretch, PitchShift, Shift
from utils_audio import load_audio, log_mel_spectrogram, pad_or_truncate, save_npy

AUG_PIPE = Compose([
    AddGaussianNoise(min_amplitude=0.001, max_amplitude=0.015, p=0.5),
    TimeStretch(min_rate=0.8, max_rate=1.25, p=0.3),
    PitchShift(min_semitones=-2, max_semitones=2, p=0.3),
    Shift(min_shift=-0.5, max_shift=0.5, p=0.3),
])

def process_file(fp, sr=22050, dur=3.0, n_mels=128, augment=False, out_path=None):
    y = load_audio(fp, sr=sr, duration=dur)
    y = pad_or_truncate(y, sr, dur)
    if augment:
        y = AUG_PIPE(samples=y, sample_rate=sr)
    S_db = log_mel_spectrogram(y, sr=sr, n_mels=n_mels)
    if out_path:
        save_npy(S_db.astype(np.float32), out_path)
    return S_db

def walk_and_process(src_dir, out_dir, sr=22050, dur=3.0, augment_per=2):
    classes = [d for d in os.listdir(src_dir) if os.path.isdir(os.path.join(src_dir, d))]
    print("Classes:", classes)
    for cls in classes:
        in_files = glob(os.path.join(src_dir, cls, "*.wav"))
        os.makedirs(os.path.join(out_dir, cls), exist_ok=True)
        for i,fp in enumerate(tqdm(in_files, desc=f"Processing {cls}")):
            base = os.path.splitext(os.path.basename(fp))[0]
            outp = os.path.join(out_dir, cls, base + ".npy")
            process_file(fp, sr=sr, dur=dur, out_path=outp, augment=False)
            # create augmented versions if class is "fire" or to balance classes
            for a in range(augment_per):
                outp_aug = os.path.join(out_dir, cls, f"{base}_aug{a}.npy")
                process_file(fp, sr=sr, dur=dur, augment=True, out_path=outp_aug)

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--src_dir", required=True, help="raw data root (class subfolders)")
    parser.add_argument("--out_dir", required=True, help="output processed npy root")
    parser.add_argument("--sr", type=int, default=22050)
    parser.add_argument("--dur", type=float, default=3.0)
    args = parser.parse_args()
    walk_and_process(args.src_dir, args.out_dir, sr=args.sr, dur=args.dur)

