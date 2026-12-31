"""Speech emotion recognition on EMO-DB: MFCC features + 1D CNN, tested on unseen speakers."""
import io, os, glob, zipfile, urllib.request
import numpy as np, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import tensorflow as tf
from tensorflow.keras import layers, models
from sklearn.metrics import classification_report, ConfusionMatrixDisplay
from features import extract

ZIP = "https://codeload.github.com/hkveeranki/speech-emotion-recognition/zip/refs/heads/master"

if not glob.glob("data/*/*.wav"):
    z = zipfile.ZipFile(io.BytesIO(urllib.request.urlopen(ZIP).read()))
    for n in z.namelist():
        if n.lower().endswith(".wav"):
            out = os.path.join("data", *n.split("/")[-2:])
            os.makedirs(os.path.dirname(out), exist_ok=True)
            open(out, "wb").write(z.read(n))

files = sorted(glob.glob("data/*/*.wav"))
labels = sorted({os.path.basename(os.path.dirname(f)) for f in files})
X = np.stack([extract(f) for f in files])
y = np.array([labels.index(os.path.basename(os.path.dirname(f))) for f in files])
speaker = np.array([os.path.basename(f)[:2] for f in files])   # EMO-DB: first two characters
test_speakers = sorted(set(speaker))[-2:]
test = np.isin(speaker, test_speakers)

mean, std = X[~test].mean((0, 1)), X[~test].std((0, 1)) + 1e-8
X = (X - mean) / std

tf.keras.utils.set_random_seed(42)
model = models.Sequential([
    layers.Input(X.shape[1:]),
    layers.Conv1D(64, 5, padding="same", activation="relu"), layers.BatchNormalization(), layers.MaxPooling1D(2),
    layers.Conv1D(128, 5, padding="same", activation="relu"), layers.BatchNormalization(), layers.MaxPooling1D(2),
    layers.Conv1D(128, 3, padding="same", activation="relu"), layers.GlobalAveragePooling1D(),
    layers.Dropout(0.4), layers.Dense(len(labels), activation="softmax"),
])
model.compile("adam", "sparse_categorical_crossentropy", metrics=["accuracy"])
weights = {i: (~test).sum() / (len(labels) * (y[~test] == i).sum()) for i in range(len(labels))}
model.fit(X[~test], y[~test], epochs=60, batch_size=32, class_weight=weights, verbose=0)

model.save("model.keras")
np.savez("norm.npz", mean=mean, std=std, labels=labels)
pred = model.predict(X[test], verbose=0).argmax(1)
report = (f"Unseen speakers {test_speakers}, {test.sum()} clips\nAccuracy: {(pred == y[test]).mean():.3f}\n\n"
          + classification_report(y[test], pred, labels=range(len(labels)), target_names=labels, zero_division=0))
print(report); open("results.txt", "w").write(report)
ConfusionMatrixDisplay.from_predictions(y[test], pred, labels=range(len(labels)), display_labels=labels, cmap="Blues")
plt.tight_layout(); plt.savefig("confusion_matrix.png", dpi=150)
