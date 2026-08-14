# Sentiment Analysis

A notebook-based pipeline for classifying text sentiment using classical NLP feature extraction (TF-IDF, GloVe embeddings) and machine learning classifiers (Linear SVC, Random Forest, Logistic Regression).

## Overview

This project takes the `DailyDialog` dataset and builds several sentiment classification models, comparing different feature representations and algorithms to see which combination performs best.

## Pipeline

1. **Data Loading** — Reads `DailyDialog.csv` into a pandas DataFrame.
2. **Text Cleaning** — Removes special characters/numbers, lowercases, and collapses extra whitespace.
3. **Advanced Preprocessing** — Tokenization, stop-word removal, and lemmatization using NLTK.
4. **Feature Extraction**
   - **TF-IDF** (unigrams, max 5000 features)
   - **TF-IDF with bigrams** (unigrams + bigrams, max 5000 features)
   - **GloVe embeddings** (`glove.6B.100d`) — document vectors built by averaging word vectors
5. **Model Training & Evaluation** — Sentiment labels are label-encoded and data is split 80/20 (stratified). Models trained:
   - Linear SVC on TF-IDF
   - Random Forest on GloVe embeddings
   - Logistic Regression on TF-IDF
   - Logistic Regression on GloVe embeddings
   - Linear SVC on TF-IDF (unigram + bigram)

   Each model is evaluated with accuracy and a full classification report.

## Requirements

- Python 3
- pandas
- numpy
- scikit-learn
- nltk

Install dependencies:

```bash
pip install pandas numpy scikit-learn nltk
```

The notebook downloads required NLTK data automatically (`punkt`, `stopwords`, `wordnet`, `punkt_tab`).

## Data

- **Input file:** `DailyDialog.csv` (must be present in the working directory)
- **GloVe embeddings:** The notebook downloads `glove.6B.zip` from the Stanford NLP site and unzips it to obtain `glove.6B.100d.txt`. This is a ~800MB download.

## Usage

1. Place `DailyDialog.csv` in the project directory.
2. Open and run `SentimentAnalysis.ipynb` cell by cell (e.g. via Jupyter Notebook, JupyterLab, or Google Colab).
3. Review the printed accuracy and classification report after each model's training cell to compare performance across feature sets and algorithms.

## Results

Each model prints its own accuracy and per-class precision/recall/F1 scores, making it straightforward to compare:

- TF-IDF vs. GloVe as feature representations
- Linear SVC vs. Random Forest vs. Logistic Regression as classifiers
- Unigram-only vs. unigram+bigram TF-IDF features

## License

Add your license of choice here.
