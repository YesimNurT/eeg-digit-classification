# 🧠 EEG Normalization and LSTM-based Sequence Modeling

This project investigates the impact of **data normalization techniques** on the performance of **LSTM models** for EEG signal classification.  
EEG data, due to its high variability across subjects and sessions, requires careful preprocessing to enable robust temporal modeling with recurrent neural networks.  

---

## 📖 Abstract
Electroencephalography (EEG) provides non-invasive access to neural dynamics but presents challenges due to noise, inter-subject variability, and non-stationarity.  
This project systematically evaluates how different normalization strategies influence the effectiveness of **Long Short-Term Memory (LSTM)** networks in classifying EEG-based tasks.  
A pipeline was developed for data cleaning, normalization, sequence framing, and recurrent modeling, with performance evaluated using standard classification metrics.

---

## ⚙️ Methodology

### Data Preprocessing
- Removal of invalid or corrupted trials  
- Conversion of EEG recordings into structured event-level segments  
- Normalization techniques compared:
  - **Z-score normalization**
  - **Min-Max scaling**
  - **Per-channel normalization**
  - **Global dataset normalization**  


### Model Architecture
- **LSTM layers** with 50–100 hidden units  
- Stacked recurrent layers for sequence abstraction  
- Dropout for regularization  
- Dense output layer with softmax activation for classification tasks

### Training
- Loss: Cross-Entropy  
- Optimizer: Adam (lr=0.001, with scheduling)  
- Early stopping on validation loss  
- Evaluation: Accuracy, Precision, Recall, F1-score, Confusion Matrices

---

## 📊 Results
- **Normalization had a critical impact** on LSTM training stability and accuracy.  
- **Per-channel normalization** yielded the most stable convergence and highest classification scores.  
- **Global normalization** led to poor generalization across subjects due to inter-channel scale differences.  
- **Z-score scaling** provided competitive results but was sensitive to outliers.  
- Overall, **LSTM models outperformed simpler baselines** in capturing temporal EEG dependencies.  

---

## ⚠️ Limitations
- Dataset size may limit generalization across tasks and subjects  
- LSTMs require extensive tuning (hidden size, dropout, sequence length)  
- EEG preprocessing choices (filter design, artifact removal) strongly affect performance  

---





## 👥 Authors
- **Yeşim Nur Tortop** – MSc AI for Science & Technology  


*Project – EEG Normalization and LSTM Modeling*
