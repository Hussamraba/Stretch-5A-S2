# Stretch-5A-S2 — Learning Curves Diagnostic

This project uses `sklearn.model_selection.learning_curve` to diagnose whether a logistic regression model on the telecom churn dataset is suffering from high bias or high variance.

## Objective

The goal is to generate a learning curve plot showing:

- Training set size on the x-axis
- Model score on the y-axis
- Separate curves for training and validation performance
- Confidence bands showing ±1 standard deviation across folds

The project also includes a short written analysis connecting the learning curve shape to the bias-variance tradeoff.

## Why Average Precision?

The telecom churn dataset is class-imbalanced, so **accuracy is not the best metric** because a model can achieve high accuracy by favoring the majority class.  
This project uses **average precision** instead, which is more appropriate for imbalanced binary classification because it reflects the precision-recall tradeoff and focuses more on minority-class detection quality.

## Files

- `learning_curve.py` — main script
- `learning_curve.png` — generated plot
- `analysis.md` — generated written analysis
- `data/telecom_churn.csv` — dataset

## Setup

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt