"""
Interpretable Stacked Ensemble Learning with Leakage-Free Resampling
and Out-of-Fold MCC Threshold Calibration.

Author: Bilikis Bukola Kadir-Ibrahim
Description:
    Reproduces an interpretable machine learning pipeline for imbalanced tabular
    classification (such as employee attrition prediction):
    1. Stratified k-fold cross-validation with strictly fold-level SMOTE-Tomek
       hybrid resampling to prevent data leakage.
    2. Heterogeneous Level-0 ensemble combining XGBoost, LightGBM, and CatBoost.
    3. Out-of-fold probability aggregation and threshold calibration maximizing
       the Matthews Correlation Coefficient (MCC).
    4. Game-theoretic post-hoc explainability via TreeSHAP.
"""

from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
from sklearn.datasets import make_classification
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    f1_score,
    matthews_corrcoef,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import StratifiedKFold, train_test_split
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.compose import ColumnTransformer

try:
    from imblearn.combine import SMOTETomek
except ImportError as exc:
    raise ImportError(
        "imbalanced-learn is required. Install via: pip install imbalanced-learn"
    ) from exc

try:
    from xgboost import XGBClassifier
    from lightgbm import LGBMClassifier
    from catboost import CatBoostClassifier
except ImportError as exc:
    raise ImportError(
        "xgboost, lightgbm, and catboost are required. "
        "Install via: pip install xgboost lightgbm catboost"
    ) from exc

try:
    import shap
except ImportError:
    shap = None


def load_dataset(csv_path: Optional[str] = None, target_col: str = "Attrition") -> Tuple[pd.DataFrame, np.ndarray]:
    """
    Load a tabular dataset from CSV or generate a realistic imbalanced benchmark
    matching employee attrition dimensions (N=1,470, ~16.1% minority class).
    """
    if csv_path is not None and Path(csv_path).exists():
        df = pd.read_csv(csv_path)
        y = df[target_col].map({"Yes": 1, "No": 0}).values if df[target_col].dtype == object else df[target_col].values
        X = df.drop(columns=[target_col])
        return X, y.astype(int)

    X_num, y = make_classification(
        n_samples=1470,
        n_features=30,
        n_informative=12,
        n_redundant=6,
        n_clusters_per_class=2,
        weights=[0.839, 0.161],
        flip_y=0.02,
        random_state=42,
    )
    feature_names = [
        "Age", "DailyRate", "DistanceFromHome", "Education", "EnvironmentSatisfaction",
        "HourlyRate", "JobInvolvement", "JobLevel", "JobSatisfaction", "MonthlyIncome",
        "MonthlyRate", "NumCompaniesWorked", "PercentSalaryHike", "PerformanceRating",
        "RelationshipSatisfaction", "StockOptionLevel", "TotalWorkingYears",
        "TrainingTimesLastYear", "WorkLifeBalance", "YearsAtCompany",
        "YearsInCurrentRole", "YearsSinceLastPromotion", "YearsWithCurrManager",
        "OverTime_Flag", "BusinessTravel_Freq", "Department_Sales",
        "MaritalStatus_Single", "JobRole_SalesRep", "IncomeToAgeRatio", "TenureRatio",
    ]
    X = pd.DataFrame(X_num, columns=feature_names)
    return X, y


def build_base_learners(random_state: int = 42) -> Dict[str, object]:
    """Instantiate heterogeneous Level-0 gradient-boosted tree classifiers."""
    return {
        "xgboost": XGBClassifier(
            n_estimators=200,
            max_depth=4,
            learning_rate=0.05,
            subsample=0.8,
            colsample_bytree=0.8,
            eval_metric="logloss",
            random_state=random_state,
            n_jobs=-1,
        ),
        "lightgbm": LGBMClassifier(
            n_estimators=200,
            max_depth=4,
            learning_rate=0.05,
            subsample=0.8,
            colsample_bytree=0.8,
            random_state=random_state,
            verbose=-1,
            n_jobs=-1,
        ),
        "catboost": CatBoostClassifier(
            iterations=250,
            depth=4,
            learning_rate=0.05,
            random_seed=random_state,
            verbose=0,
        ),
    }


def optimize_mcc_threshold(y_true: np.ndarray, y_prob: np.ndarray) -> Tuple[float, float]:
    """
    Search thresholds in [0.10, 0.90] on out-of-fold probabilities to maximize
    the Matthews Correlation Coefficient (MCC).
    """
    thresholds = np.linspace(0.10, 0.90, 161)
    best_tau = 0.50
    best_mcc = -1.0

    for tau in thresholds:
        preds = (y_prob >= tau).astype(int)
        score = matthews_corrcoef(y_true, preds)
        if score > best_mcc:
            best_mcc = score
            best_tau = float(tau)

    return best_tau, best_mcc


def run_stacked_pipeline(
    X: pd.DataFrame,
    y: np.ndarray,
    n_splits: int = 5,
    random_state: int = 42,
) -> Dict[str, object]:
    """
    Execute leakage-free stratified cross-validation with fold-level SMOTE-Tomek,
    Level-0 out-of-fold probability stacking, regularized meta-learning, and
    MCC threshold calibration.
    """
    X_train_full, X_test, y_train_full, y_test = train_test_split(
        X, y, test_size=0.20, stratify=y, random_state=random_state
    )

    cat_cols = X_train_full.select_dtypes(include=["object", "category"]).columns.tolist()
    num_cols = [c for c in X_train_full.columns if c not in cat_cols]

    preprocessor = ColumnTransformer(
        transformers=[
            ("num", StandardScaler(), num_cols),
            ("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False), cat_cols),
        ]
    )

    X_train_proc = preprocessor.fit_transform(X_train_full)
    X_test_proc = preprocessor.transform(X_test)
    feature_names = preprocessor.get_feature_names_out().tolist()

    skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=random_state)
    model_names = list(build_base_learners(random_state).keys())
    oof_meta_features = np.zeros((len(y_train_full), len(model_names)))
    test_meta_features = np.zeros((len(y_test), len(model_names)))

    for fold, (train_idx, val_idx) in enumerate(skf.split(X_train_proc, y_train_full)):
        X_tr, y_tr = X_train_proc[train_idx], y_train_full[train_idx]
        X_va = X_train_proc[val_idx]

        # Strictly fold-level SMOTE-Tomek resampling to eliminate validation leakage
        sampler = SMOTETomek(random_state=random_state + fold)
        X_tr_res, y_tr_res = sampler.fit_resample(X_tr, y_tr)

        learners = build_base_learners(random_state + fold)
        for idx, name in enumerate(model_names):
            clf = learners[name]
            clf.fit(X_tr_res, y_tr_res)
            oof_meta_features[val_idx, idx] = clf.predict_proba(X_va)[:, 1]
            test_meta_features[:, idx] += clf.predict_proba(X_test_proc)[:, 1] / n_splits

    # Regularized Level-1 Meta-Learner
    meta_learner = LogisticRegression(C=1.0, solver="lbfgs", random_state=random_state)
    meta_learner.fit(oof_meta_features, y_train_full)

    oof_stacked_probs = meta_learner.predict_proba(oof_meta_features)[:, 1]
    optimal_tau, oof_mcc = optimize_mcc_threshold(y_train_full, oof_stacked_probs)

    test_probs = meta_learner.predict_proba(test_meta_features)[:, 1]
    test_preds = (test_probs >= optimal_tau).astype(int)

    metrics = {
        "optimal_threshold": round(optimal_tau, 4),
        "oof_mcc": round(oof_mcc, 4),
        "test_accuracy": round(accuracy_score(y_test, test_preds), 4),
        "test_precision": round(precision_score(y_test, test_preds, zero_division=0), 4),
        "test_recall": round(recall_score(y_test, test_preds, zero_division=0), 4),
        "test_f1": round(f1_score(y_test, test_preds, zero_division=0), 4),
        "test_roc_auc": round(roc_auc_score(y_test, test_probs), 4),
        "test_mcc": round(matthews_corrcoef(y_test, test_preds), 4),
    }

    # Fit an XGBoost explainer on resampled full training data for TreeSHAP attribution
    top_shap_features: List[Tuple[str, float]] = []
    if shap is not None:
        final_sampler = SMOTETomek(random_state=random_state)
        X_res_full, y_res_full = final_sampler.fit_resample(X_train_proc, y_train_full)
        explainer_model = build_base_learners(random_state)["xgboost"]
        explainer_model.fit(X_res_full, y_res_full)

        explainer = shap.TreeExplainer(explainer_model)
        shap_values = explainer.shap_values(X_test_proc)
        mean_abs_shap = np.abs(shap_values).mean(axis=0)
        ranked_indices = np.argsort(mean_abs_shap)[::-1][:10]
        top_shap_features = [
            (feature_names[i].replace("num__", "").replace("cat__", ""), round(float(mean_abs_shap[i]), 4))
            for i in ranked_indices
        ]

    return {
        "metrics": metrics,
        "top_shap_features": top_shap_features,
    }


if __name__ == "__main__":
    X_data, y_data = load_dataset(csv_path=None)
    results = run_stacked_pipeline(X_data, y_data, n_splits=5, random_state=42)

    print("=== Calibrated Stacked Ensemble Evaluation ===")
    for k, v in results["metrics"].items():
        print(f"{k}: {v}")

    if results["top_shap_features"]:
        print("\n=== Top 10 Features by Mean |TreeSHAP| ===")
        for feat, val in results["top_shap_features"]:
            print(f"{feat}: {val}")
