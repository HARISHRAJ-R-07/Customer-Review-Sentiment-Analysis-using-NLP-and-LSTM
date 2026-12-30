<div align="center">

# 🎬 Sentiment Analysis using NLP and LSTM

**Classifying movie reviews as Positive 😊 or Negative 😞 with Deep Learning**

![Python](https://img.shields.io/badge/Python-3776AB?logo=python&logoColor=white)
![TensorFlow](https://img.shields.io/badge/TensorFlow-FF6F00?logo=tensorflow&logoColor=white)
![scikit-learn](https://img.shields.io/badge/scikit--learn-F7931E?logo=scikitlearn&logoColor=white)
![Test Accuracy](https://img.shields.io/badge/Test%20Accuracy-83.5%25-brightgreen)

</div>

---

## 📌 Overview
Reading large volumes of reviews by hand is slow. This project builds an LSTM model that predicts the sentiment of a review automatically.

## 🗂️ Dataset
**IMDB Movie Reviews** (loaded from `tensorflow.keras.datasets`)

| Split | Reviews | Classes |
|---|---|---|
| Train (20% used for validation) | 25,000 | 12,500 positive / 12,500 negative |
| Test | 25,000 | 12,500 positive / 12,500 negative |

## 🧹 Preprocessing
1. Decode integer sequences back into text
2. Clean text (lowercase, remove tags, punctuation and numbers)
3. Tokenize and remove stopwords (keeping `not`, `no`, `nor`)
4. Word indexing (10,000-word limit) and sequence generation
5. Padding / truncating to 200 words

## 🔤 Text Representation
| Technique | What it captures |
|---|---|
| Bag of Words | Word counts |
| TF-IDF | Word importance |
| Word Embedding | Dense, learned word vectors |

Bag of Words and TF-IDF are implemented for comparison. The LSTM uses the learned embedding.

## 🧠 Model Architecture
```
Input (200) → Embedding (128) → LSTM (64) → Dropout (0.3) → Dense (32, ReLU) → Dense (1, Sigmoid)
```
**Optimizer:** Adam | **Loss:** Binary Cross-Entropy | **Epochs:** 10 | **Batch size:** 64 | **Parameters:** 1,331,521

## 📊 Results (Test Set)
| Accuracy | Precision | Recall | F1 Score |
|:---:|:---:|:---:|:---:|
| **83.50%** | **85.21%** | **81.08%** | **83.09%** |

## 📈 Visualizations
| Accuracy | Loss |
|:---:|:---:|
| ![Accuracy](images/training_vs_validation_accuracy.png) | ![Loss](images/training_vs_validation_loss.png) |

| Confusion Matrix | Actual vs Predicted |
|:---:|:---:|
| ![Confusion Matrix](images/confusion_matrix.png) | ![Actual vs Predicted](images/actual_vs_predicted.png) |

## 🔍 Performance Analysis
- **Overfitting:** training accuracy reached 98.4%, while validation accuracy stayed near 84%. Validation loss was lowest at epoch 6 and then increased.
- **Errors:** the model missed more positive reviews (2,365) than negative ones (1,759).
- **Sequence length:** reviews longer than 200 words are cut, so later opinions can be lost.
- **LSTM memory:** memory cells help the model use context from earlier words.
- **Limitations:** sarcasm, mixed opinions, unknown words, and models trained on movie reviews may not suit other review types.

## 🚀 How to Run
```bash
pip install -r requirements.txt
jupyter notebook NLP_Model_Sentiment_Analysis_using_LSTM.ipynb
```

## 🔮 Future Improvements
- Add Early Stopping
- Try pre-padding or `mask_zero=True`
- Compare with a TF-IDF + Logistic Regression baseline
- Try Bidirectional LSTM

## ✅ Conclusion
The LSTM model reached **83.5% test accuracy**. Controlling overfitting is the clearest next step.

---
**Author:** Harishraj
