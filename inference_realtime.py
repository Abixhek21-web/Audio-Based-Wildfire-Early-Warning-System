import argparse
import time
import numpy as np
import sounddevice as sd
import simpleaudio as sa
from collections import deque
from tensorflow.keras.models import load_model

from utils_audio import pad_or_truncate, log_mel_spectrogram

# ---------------- BEEP ALERT ---------------- #
def beep():
    fs = 44100
    duration = 0.3
    t = np.linspace(0, duration, int(fs * duration), False)
    tone = np.sin(1000 * t * 2 * np.pi)
    audio = (tone * 32767).astype(np.int16)
    sa.play_buffer(audio, 1, 2, fs)

# ---------------- AUDIO → MODEL INPUT ---------------- #
def audio_to_input(audio, sr, target_frames=130):
    S = log_mel_spectrogram(audio, sr=sr)
    S = (S - S.min()) / (S.max() - S.min() + 1e-9)

    # fix time dimension
    if S.shape[1] > target_frames:
        S = S[:, :target_frames]
    elif S.shape[1] < target_frames:
        pad = target_frames - S.shape[1]
        S = np.pad(S, ((0, 0), (0, pad)), mode="constant")

    return S[np.newaxis, ...]

# ---------------- MAIN ---------------- #
def main(args):
    print("[INFO] Loading model...")
    model = load_model(args.model)

    classes = ["fire", "not_fire"]
    fire_idx = classes.index("fire")
    not_fire_idx = classes.index("not_fire")

    # Environment-aware base threshold
    if args.env == "forest":
        base_threshold = 0.25
    elif args.env == "urban":
        base_threshold = 0.4
    else:
        base_threshold = 0.35

    print(f"[INFO] Environment: {args.env}")
    print(f"[INFO] Base threshold: {base_threshold}")

    sr = 22050
    samples = int(args.chunk * sr)

    fire_votes = deque(maxlen=3)
    fire_trend = deque(maxlen=3)

    print("[INFO] Real-time fire detection started (Ctrl+C to stop)")

    try:
        while True:
            # -------- RECORD AUDIO -------- #
            audio = sd.rec(samples, samplerate=sr, channels=1, dtype="float32")
            sd.wait()
            audio = audio.squeeze()

            # 🔥 BOOST MIC AUDIO (CRITICAL FIX)
            audio = audio * 5.0
            audio = np.clip(audio, -1.0, 1.0)

            # Pad / truncate
            audio = pad_or_truncate(audio, sr, args.chunk)

            # Energy for severity
            energy = float(np.mean(np.abs(audio)))

            # Model input
            inp = audio_to_input(audio, sr)
            probs = model.predict(inp, verbose=0)[0]

            fire_prob = float(probs[fire_idx])
            not_fire_prob = float(probs[not_fire_idx])

            # ----- Confidence smoothing ----- #
            fire_votes.append(fire_prob > base_threshold)
            stable_fire = sum(fire_votes) >= 2

            # ----- Early ignition (trend-based) ----- #
            fire_trend.append(fire_prob)
            early_ignition = (
                len(fire_trend) == 3 and
                fire_trend[0] < fire_trend[1] < fire_trend[2] and
                fire_trend[-1] > 0.25
            )

            # ----- Severity estimation ----- #
            if fire_prob > 0.7 and energy > 0.05:
                severity = "🔥🔥🔥 HIGH"
            elif fire_prob > 0.4:
                severity = "🔥🔥 MEDIUM"
            else:
                severity = "🔥 LOW"

            # ----- PRINT DEBUG INFO ----- #
            print(
                f"Fire: {fire_prob:.3f} | Not-fire: {not_fire_prob:.3f} | "
                f"Energy: {energy:.3f}"
            )

            # ----- FINAL DECISION ----- #
            if (fire_prob > not_fire_prob and stable_fire) or early_ignition:
                print(f"[ALERT] 🔥 Fire Detected | Severity: {severity}")
                beep()

            time.sleep(0.2)

    except KeyboardInterrupt:
        print("\n[INFO] Stopped.")

# ---------------- ARGUMENTS ---------------- #
if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", required=True, help="Path to trained model")
    parser.add_argument("--chunk", type=float, default=3.0, help="Audio chunk duration (seconds)")
    parser.add_argument("--env", default="forest", choices=["forest", "urban", "indoor"],
                        help="Environment type")

    args = parser.parse_args()
    main(args)
