# Bank Statement Loan Approval Classifier

> ML-based loan approval classification system that parses multi-bank statements (SBI, HDFC, YES Bank) to extract and analyze transaction patterns. Achieves high accuracy on 5,000+ financial records using deep learning and responsible AI practices.

---

## Overview

This project was developed during an internship at **Tata Consultancy Services (TCS)**. It automates the end-to-end pipeline of extracting financial data from bank statements and predicting personal loan approval using a neural network classifier.

---

## Features

- **Multi-bank PDF Parsing** — Supports SBI, HDFC, and YES Bank statements via OCR (Tesseract) and table extraction (Camelot)
- **Transaction Classification** — Rule-based labeling of transactions (UPI, NEFT, IMPS, ATM, food, travel, shopping, etc.)
- **Cash Flow Analysis** — Computes weighted inflow/outflow scores to assess financial health
- **Loan Approval Prediction** — ANN classifier trained on 5,000+ records from the Universal Bank dataset
- **Responsible AI** — Bias reduced to ~10% through systematic preprocessing and iterative pipeline improvements

---

## Project Structure
├── class.py              # SBI statement parser + transaction classifier
├── try2.py               # YES Bank statement parser + transaction classifier
├── model2.py             # ANN model training, evaluation, and metrics
├── UniversalBank.csv     # Training dataset (5000+ records)
├── modelloss.png         # Training vs validation loss curve
├── conf_matrix.png       # Confusion matrix on test set
└── README.md

---

## Model Architecture

- **Type:** Sequential ANN (Keras/TensorFlow)
- **Layers:** Dense(250) → Dropout → Dense(500) × 3 → Dense(250) → Softmax(2)
- **Loss:** Categorical Crossentropy
- **Optimizer:** Adam
- **Metrics:** F1 Score, Precision, Recall, Accuracy

---

## Results

| Metric    | Score  |
|-----------|--------|
| Accuracy  | ~96%   |
| F1 Score  | High   |
| Model Bias| ~10%   |

---

## Tech Stack

`Python` `TensorFlow/Keras` `scikit-learn` `pandas` `NumPy` `Camelot` `Tesseract OCR` `pdf2image` `Seaborn` `Matplotlib`

---
