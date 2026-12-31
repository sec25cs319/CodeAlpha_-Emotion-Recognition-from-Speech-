import librosa, numpy as np

def extract(path, frames=130):
    y, sr = librosa.load(path, sr=16000)
    y, _ = librosa.effects.trim(y, top_db=30)
    m = librosa.feature.mfcc(y=y, sr=sr, n_mfcc=40).T[:frames]
    return np.pad(m, ((0, frames - len(m)), (0, 0))).astype("float32")
