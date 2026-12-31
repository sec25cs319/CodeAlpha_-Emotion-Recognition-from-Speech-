"""Usage: python predict.py clip.wav"""
import sys
import numpy as np, tensorflow as tf
from features import extract

n = np.load("norm.npz")
x = (extract(sys.argv[1]) - n["mean"]) / n["std"]
p = tf.keras.models.load_model("model.keras").predict(x[None], verbose=0)[0]
for i in p.argsort()[::-1]:
    print(f"{n['labels'][i]:10s} {p[i]:.1%}")
