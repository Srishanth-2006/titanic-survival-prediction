# Titanic - Machine Learning from Disaster (Top 15% Solution)

This repository contains my optimized machine learning solution for the Kaggle Titanic competition, achieving an **82.00% accuracy score** on the test split. 

## 🚀 Project Overview
The goal of this project is to predict passenger survival using engineering and hyperparameter optimization techniques on standard tabular data.

## 📊 The Breakthrough Strategy (79% to 82%)
To break the standard performance plateau, this solution implements:
* **Feature Scaling:** Applied `StandardScaler` to handle magnitude disparities between features like `Fare` and `Age`.
* **Regularization Selection:** Used `GridSearchCV` to determine that an **$L_1$ (Lasso) penalty** via the `liblinear` solver yielded the cleanest feature selection by zeroing out noisy indicators.
* **Class Balancing:** Addressed data skew by tuning the `class_weight` parameter to ensure high recall for the minority survival class.

## 🛠️ Hyperparameters Used
* **Model:** Logistic Regression
* **Solver:** `liblinear`
* **Penalty:** `l1` (Lasso)
* **C (Inverse Regularization Strength):** `1.0`
* **Tolerance (tol):** `1e-4`
* **Max Iterations:** `1000`

## 📈 Results
* **Baseline Accuracy:** ~79.3%
* **Optimized Accuracy:** **82.00%**

## 💻 How to Run
1. Clone the repository: `git clone https://github.com/YOUR_USERNAME/titanic-survival-prediction.git`
2. Install dependencies: `pip install -r requirements.txt`
3. Run the notebook in `/notebooks` or execute `python src/train.py`