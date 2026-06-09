import numpy as np
from tensorflow.keras.models import load_model
from utils_audio import load_audio, pad_or_truncate, log_mel_spectrogram

model = load_model("models/best_model.h5")

y = load_audio("data/raw/fire/fire_0.wav", sr=22050)
y = pad_or_truncate(y, 22050, 3.0)

S = log_mel_spectrogram(y)
S = (S - S.min()) / (S.max() - S.min() + 1e-9)

probs = model.predict(S[np.newaxis, ...])[0]
print("Probabilities:", probs)
