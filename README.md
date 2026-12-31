# Speech Emotion Recognition

Classifies angry, happy, neutral and sad speech using 40 MFCCs and a 1D CNN. Data: a 339-clip, four-emotion subset of EMO-DB (German), downloaded on first run from github.com/hkveeranki/speech-emotion-recognition. The last two speakers are held out for testing.

## Run
```
pip install -r requirements.txt
python main.py
python predict.py data/Angry/03a01Wa.wav
```

## Results
Accuracy: 0.781 on unseen speakers.

![Confusion matrix](confusion_matrix.png)

Limitations: small, acted, German-only dataset. Happy is often confused with other emotions.
