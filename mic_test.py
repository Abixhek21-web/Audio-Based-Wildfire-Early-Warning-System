import sounddevice as sd
import numpy as np

sr = 22050
print("Recording 3 seconds... make noise")
audio = sd.rec(int(sr*3), samplerate=sr, channels=1, dtype='float32')
sd.wait()

print("Mean amplitude:", np.mean(np.abs(audio)))
print("Max amplitude:", np.max(np.abs(audio)))
