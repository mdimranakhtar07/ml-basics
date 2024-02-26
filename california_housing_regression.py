"""California housing — compare linear, ridge, and gradient boosting."""
import numpy as np
from sklearn.datasets import fetch_california_housing
from sklearn.ensemble import GradientBoostingRegressor
from sklearn.linear_model import LinearRegression, Ridge
from sklearn.model_selection import cross_val_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler


def main():
    X, y = fetch_california_housing(return_X_y=True)
    models = {
        "linear": make_pipeline(StandardScaler(), LinearRegression()),
        "ridge": make_pipeline(StandardScaler(), Ridge(alpha=1.0)),
        "gbr": GradientBoostingRegressor(n_estimators=300, max_depth=3, random_state=0),
    }
    for name, m in models.items():
        r2 = cross_val_score(m, X, y, cv=5, scoring="r2")
        print(f"{name:7s}  r2={np.mean(r2):.3f} +/- {np.std(r2):.3f}")


if __name__ == "__main__":
    main()
