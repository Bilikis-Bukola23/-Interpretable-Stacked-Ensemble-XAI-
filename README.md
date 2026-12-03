# Interpretable Stacked Ensemble Machine Learning for Imbalanced Tabular Prediction

A leakage-free, calibrated, and explainable machine learning framework combining heterogeneous gradient-boosted ensembles with out-of-fold threshold optimization and game-theoretic feature attributions (**TreeSHAP**).

## Overview
Standard binary classifiers trained on severely imbalanced tabular datasets (such as employee attrition or risk prediction) often suffer from data leakage during resampling and poorly calibrated default probability thresholds ($\tau = 0.50$). This repository implements a rigorous, leak-free validation pipeline developed during my MSc Computer Science research at **Al-Hikmah University, Ilorin**.

## Key Methodology
1. **Leakage-Free Stratified Cross-Validation:** Hybrid resampling (`SMOTE–Tomek`) is encapsulated strictly inside each training fold (`imblearn.pipeline.Pipeline`), keeping validation folds untouched.
2. **Heterogeneous Level-0 Stacking:** Combines `XGBoost`, `LightGBM`, and `CatBoost` base learners using out-of-fold probability predictions fed into a regularized meta-learner.
3. **Out-of-Fold MCC & Cost-Matrix Threshold Calibration:** Searches decision thresholds $\tau \in [0.10, 0.90]$ out-of-fold to maximize the Matthews Correlation Coefficient (MCC) and align predictions with asymmetric misclassification costs.
4. **Game-Theoretic Explainability (TreeSHAP):** Computes exact TreeSHAP values to rank global feature importance and provide human-understandable decision buffers for individual predictions.

## Benchmark Results (16.1% Minority Class Imbalance)
* **ROC-AUC:** `0.798`
* **Accuracy:** `86.39%`
* **Calibration Advantage:** Substantial improvement in minority-class F1 and MCC over uncalibrated default thresholding ($\tau = 0.50$).

## Quick Start
```bash
pip install numpy pandas scikit-learn imbalanced-learn xgboost lightgbm catboost shap
python stacked_ensemble_xai_pipeline.py
```

## Author
**Bilikis Bukola Kadir-Ibrahim**  
MSc Computer Science (Al-Hikmah University, Ilorin) | MSc & BSc Mathematics (University of Ilorin)  
Email: bilikiskadir@gmail.com
