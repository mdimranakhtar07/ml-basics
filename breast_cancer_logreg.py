"""Regularized logistic regression with GridSearchCV."""
import numpy as np
from sklearn.datasets import load_breast_cancer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GridSearchCV
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler


def main():
    X, y = load_breast_cancer(return_X_y=True)
    pipe = Pipeline([("sc", StandardScaler()), ("lr", LogisticRegression(solver="liblinear", max_iter=1000))])
    params = {"lr__C": np.logspace(-2, 2, 10), "lr__penalty": ["l1", "l2"]}
    gs = GridSearchCV(pipe, params, cv=5, scoring="roc_auc", n_jobs=-1)
    gs.fit(X, y)
    print(f"best auc: {gs.best_score_:.4f}")
    print(f"best params: {gs.best_params_}")


if __name__ == "__main__":
    main()
