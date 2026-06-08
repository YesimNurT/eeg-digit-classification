# EEG Digit Classification — LSTM & EMD/HHT + 1D-CNN

> Decoding imagined digits (0–9) from 14-channel EMOTIV EPOC+ EEG using two complementary pipelines.

![Python](https://img.shields.io/badge/Python-3776AB?logo=python&logoColor=white)
![TensorFlow](https://img.shields.io/badge/TensorFlow-FF6F00?logo=tensorflow&logoColor=white)
![PyTorch](https://img.shields.io/badge/PyTorch-EE4C2C?logo=pytorch&logoColor=white)
![EEG](https://img.shields.io/badge/domain-EEG%20%2F%20Biosignals-2C5777)

<p align="center"><img src="assets/result.png" width="650"/></p>

## Overview
Two pipelines for classifying imagined digits from EMOTIV EPOC+ recordings (14 channels, 128 Hz, 2 s
trials):
1. **Normalization + LSTM** — studies how per-channel vs. global normalization affects recurrent modeling.
2. **EMD/HHT + 1D-CNN** — a signal-processing pipeline (filtering, band decomposition, Hilbert–Huang
   features) feeding a compact convolutional classifier.

Together they illustrate the difficulty of single-trial EEG decoding and the impact of preprocessing
choices on training stability.

## Approach
- **Track 1:** min-max / per-channel normalization, stacked and bidirectional LSTMs, Conv1D, dropout, early stopping; Random Forest baseline.
- **Track 2:** notch + band-pass filtering, six EEG sub-bands, Hilbert transform (IA/IP/IF), EMD + HHT features, z-score standardization, compact 1D-CNN (Conv-BN-ReLU + GlobalAvgPool).

## Dataset
Custom EMOTIV EPOC+ recordings (`EP1.01.txt`): 14 channels, digit labels 0–9.

## Tech stack
TensorFlow/Keras · PyTorch · PyEMD · SciPy · NumPy · pandas · scikit-learn

## Repository structure
```
EEG-Normalization_LSTM.ipynb            # normalization + LSTM experiments
EEGDigitClassification-EMD_HHT.ipynb    # EMD/HHT + 1D-CNN pipeline
README_eeg_normalization_lstm.md        # detailed notes (LSTM)
README-EMD-HHT.md                       # detailed notes (EMD/HHT)
```

## Author
Yeşim Nur Tortop · [GitHub](https://github.com/YesimNurT)
