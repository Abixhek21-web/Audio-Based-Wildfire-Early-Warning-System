# Micro-Wildfire Early Detection (Audio-only)

Detect early fire crackle / micro-wildfire sounds using only audio.

## Project structure
data/
  raw/
    fire/        # .wav clips of small fire crackle/flame
    not_fire/    # .wav clips of background: wind, rain, animals, traffic
  processed/     # generated .npy spectrogram arrays (created by data_prep.py)
models/
  best_model.h5
logs/
  training_history.json
results/
  detections.csv

Scripts:
- data_prep.py      : Preprocess wav -> log-mel spectrograms + augment.
- train.py          : Train CNN on processed data.
- inference_realtime.py : Run real-time detection from microphone.
- utils_audio.py    : Helper functions.

## Quick start
1. Create venv and install:
