import os
from pathlib import Path
import warnings

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold, learning_curve


warnings.filterwarnings("ignore")


DATA_PATH = "data/telecom_churn.csv"
PLOT_PATH = "learning_curve.png"
ANALYSIS_PATH = "analysis.md"


def find_target_column(df: pd.DataFrame) -> str:
    """
    Try to find the churn target column automatically.
    Falls back to the last column if no common target name is found.
    """
    candidate_names = [
        "churn",
        "Churn",
        "target",
        "Target",
        "label",
        "Label",
        "Exited",
        "exit",
        "Class",
        "class",
    ]

    for col in candidate_names:
        if col in df.columns:
            return col

    return df.columns[-1]


def encode_target(y: pd.Series) -> pd.Series:
    """
    Convert common yes/no or true/false target formats to 0/1.
    """
    if y.dtype == "O" or str(y.dtype).startswith("category"):
        y_clean = y.astype(str).str.strip().str.lower()

        mapping = {
            "yes": 1,
            "true": 1,
            "1": 1,
            "churn": 1,
            "left": 1,
            "y": 1,
            "no": 0,
            "false": 0,
            "0": 0,
            "stay": 0,
            "retained": 0,
            "n": 0,
        }

        unique_values = set(y_clean.unique())
        if unique_values.issubset(set(mapping.keys())):
            return y_clean.map(mapping).astype(int)

        # Fallback: factorize if binary but not standard labels
        if y_clean.nunique() == 2:
            codes, uniques = pd.factorize(y_clean)
            return pd.Series(codes, index=y.index)

    return y.astype(int)


def build_pipeline(X: pd.DataFrame) -> Pipeline:
    """
    Build preprocessing + logistic regression pipeline.
    Handles numeric and categorical columns automatically.
    """
    numeric_features = X.select_dtypes(include=["number"]).columns.tolist()
    categorical_features = X.select_dtypes(exclude=["number"]).columns.tolist()

    numeric_transformer = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
        ]
    )

    categorical_transformer = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("onehot", OneHotEncoder(handle_unknown="ignore")),
        ]
    )

    preprocessor = ColumnTransformer(
        transformers=[
            ("num", numeric_transformer, numeric_features),
            ("cat", categorical_transformer, categorical_features),
        ]
    )

    model = LogisticRegression(
        max_iter=2000,
        solver="liblinear",
        class_weight="balanced",
        random_state=42,
    )

    pipeline = Pipeline(
        steps=[
            ("preprocessor", preprocessor),
            ("model", model),
        ]
    )

    return pipeline


def interpret_learning_curves(
    train_mean: np.ndarray,
    val_mean: np.ndarray,
    train_std: np.ndarray,
    val_std: np.ndarray,
) -> str:
    """
    Generate a concise diagnostic analysis from the learning-curve shape.
    This is heuristic-based so the user still has a polished written analysis ready.
    """
    final_train = float(train_mean[-1])
    final_val = float(val_mean[-1])
    gap = final_train - final_val
    val_gain = float(val_mean[-1] - val_mean[0])
    val_stability = float(val_std[-1])

    # Heuristic diagnosis
    if gap > 0.10:
        diagnosis = "high variance (overfitting)"
        data_help = (
            "Collecting more data would likely help because there is still a noticeable "
            "gap between the training and validation curves, which suggests the model is "
            "learning the training data better than it generalizes."
        )
        complexity_help = (
            "Increasing model complexity is unlikely to be the first fix, because the current "
            "pattern already suggests variance rather than bias. A better next step would be "
            "to keep the model controlled and improve generalization through more data, "
            "feature engineering, or stronger regularization tuning."
        )
        next_step = (
            "My recommended next step is to tune regularization strength and inspect feature "
            "quality, while also collecting more data if possible."
        )
    elif gap < 0.05 and final_val < 0.70:
        diagnosis = "high bias (underfitting)"
        data_help = (
            "Collecting more data is unlikely to produce a large improvement because the "
            "training and validation curves have already converged at a relatively modest level. "
            "That usually means the model is capacity-limited."
        )
        complexity_help = (
            "Increasing model complexity would likely help because the model appears too simple "
            "to capture the underlying decision boundary. Options include polynomial features, "
            "interaction terms, or switching to a more flexible model such as tree-based methods."
        )
        next_step = (
            "My recommended next step is to try a more expressive model or richer feature "
            "representation rather than focusing on more data."
        )
    else:
        diagnosis = "mild bias with limited variance"
        data_help = (
            "Collecting more data may help a little, but the curves appear to be approaching "
            "a plateau, so the gain is likely to be incremental rather than dramatic."
        )
        complexity_help = (
            "A modest increase in model flexibility or better feature engineering may help, "
            "especially if important nonlinear relationships are currently missing."
        )
        next_step = (
            "My recommended next step is to test feature engineering and compare logistic "
            "regression against a slightly more flexible baseline such as a random forest "
            "or gradient boosting model."
        )

    stability_sentence = (
        f"The validation standard deviation near the largest training size is approximately "
        f"{val_stability:.3f}, which "
        + (
            "suggests reasonably stable performance across folds."
            if val_stability < 0.03
            else "indicates some instability across folds and should be monitored."
        )
    )

    analysis = f"""# Learning Curve Analysis

I used **average precision** as the scoring metric because the telecom churn dataset is class-imbalanced, and accuracy can be misleading in that setting. Average precision summarizes the precision-recall tradeoff across thresholds and gives a more informative view of minority-class performance than plain accuracy. The learning curves suggest that the logistic regression model is showing **{diagnosis}**. At the largest training size, the training score is **{final_train:.3f}** and the validation score is **{final_val:.3f}**, giving a gap of **{gap:.3f}**. {stability_sentence}

{data_help} {complexity_help} {next_step}
"""
    return analysis


def main() -> None:
    data_path = Path(DATA_PATH)

    if not data_path.exists():
        raise FileNotFoundError(
            f"Dataset not found at '{DATA_PATH}'. Make sure telecom_churn.csv is inside the data/ folder."
        )

    df = pd.read_csv(data_path)
    target_col = find_target_column(df)

    X = df.drop(columns=[target_col])
    y = encode_target(df[target_col])

    if y.nunique() != 2:
        raise ValueError(
            f"Target column '{target_col}' is not binary after encoding. Unique values: {sorted(y.unique())}"
        )

    pipeline = build_pipeline(X)

    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)

    # Average precision is appropriate for imbalanced binary classification
    train_sizes = np.linspace(0.1, 1.0, 5)

    train_sizes_abs, train_scores, val_scores = learning_curve(
        estimator=pipeline,
        X=X,
        y=y,
        cv=cv,
        scoring="average_precision",
        train_sizes=train_sizes,
        n_jobs=-1,
        shuffle=True,
        random_state=42,
    )

    train_mean = train_scores.mean(axis=1)
    train_std = train_scores.std(axis=1)
    val_mean = val_scores.mean(axis=1)
    val_std = val_scores.std(axis=1)

    # Plot
    plt.figure(figsize=(10, 6))
    plt.plot(train_sizes_abs, train_mean, marker="o", linewidth=2, label="Training Score")
    plt.fill_between(
        train_sizes_abs,
        train_mean - train_std,
        train_mean + train_std,
        alpha=0.2,
    )

    plt.plot(train_sizes_abs, val_mean, marker="o", linewidth=2, label="Validation Score")
    plt.fill_between(
        train_sizes_abs,
        val_mean - val_std,
        val_mean + val_std,
        alpha=0.2,
    )

    plt.title("Learning Curve: Logistic Regression on Telecom Churn")
    plt.xlabel("Training Set Size")
    plt.ylabel("Average Precision")
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(PLOT_PATH, dpi=300)
    plt.close()

    analysis = interpret_learning_curves(train_mean, val_mean, train_std, val_std)

    with open(ANALYSIS_PATH, "w", encoding="utf-8") as f:
        f.write(analysis)

    print("Done.")
    print(f"Target column used: {target_col}")
    print(f"Plot saved to: {PLOT_PATH}")
    print(f"Analysis saved to: {ANALYSIS_PATH}")
    print("\nLearning curve summary:")
    for size, tr, va in zip(train_sizes_abs, train_mean, val_mean):
        print(f"Train size={size:>5} | train={tr:.4f} | validation={va:.4f}")


if __name__ == "__main__":
    main()