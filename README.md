## Author - Syed Muhib Ali Jaffri
Machine Learning Practitioner

Focus: Applied ML & Real-world Problems

# Loan Default Risk Prediction using XGBoost
## Project Overview
This project builds a machine learning pipeline to predict **loan default likelihood** using **XGBoost**. The dataset is highly imbalanced, so the project focuses on handling imbalance, tuning the threshold, and optimizing model performance.

---

##  Dataset

- Source: Kaggle – All Lending Club Loan Dataset
- [All Lending Club Loan Dataset](https://www.kaggle.com/wordsforthewise/lending-club)
- Target column:
  - `Class = 1` → Charged Off & Late (31-120 days)
  - `Class = 0` → Fully Paid
- Moderate class imbalance (only ~20.4% default loans)

This dataset has two files , use only the accepted file for model training the rejected file is a description of all the columns. 
- `accepted_2007_to_2018Q4.csv`.
- `rejected_2007_to_2018Q4.csv`.

---

## Models Used
- Logistic Regression (Baseline)
- XGBoost Classifier (Final model)

---

## Project Highlights


* **Class Imbalance Handling:** Scale_pos_weight + threshold tuning
* **Evaluation Metrics:** ROC-AUC, PR-AUC, F1, Recall, Confusion Matrix
* **Threshold Optimization:** Custom decision threshold set to **0.47** to maximize recall while balancing precision.
* **Feature Engineering:** Encoding + Imputing missing values + Data cleaning

---

## Workflow & Project Structure

1. Load dataset
2. Data Cleaning 
3. Handle class imbalance
4. Preprocessing using pipeline
5. Train/test split
6. Train XGBoost model
7. Hyperparameter tuning
8. Threshold tuning
9. Model evaluation


---

## Final Model (XGBoost Classifier) Performance

| Metric               | Score                          |
| -------------------- | ------------------------------ |
| **ROC-AUC**          | 0.67                           |
| **PR-AUC**           | 0.30                           |
| **F1 (Test)**        | 0.45                           |
| **Recall (Test)**    | 0.70                           |
| **Confusion Matrix** | [[27453, 15011], [3291, 7613]] |

The model prioritizes **recall**, making it suitable for domains where catching defaulters is critical despite some false positives.

---

## Key Insights
- Accuracy alone is misleading for imbalanced datasets

- XGBoost with imbalance handling, hyperparameter tuning and threshold tuning outperformed baseline models

---
##  Future Improvements

* Try ensemble models
* Perform deeper feature engineering
* Try SMOTE or advanced sampling
* Try calibration to improve precision

---
