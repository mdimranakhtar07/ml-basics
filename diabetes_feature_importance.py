"""Random forest feature importance on the diabetes dataset."""
from sklearn.datasets import load_diabetes
from sklearn.ensemble import RandomForestRegressor


def main():
    data = load_diabetes()
    X, y = data.data, data.target
    rf = RandomForestRegressor(n_estimators=500, random_state=0)
    rf.fit(X, y)
    pairs = sorted(zip(data.feature_names, rf.feature_importances_), key=lambda p: -p[1])
    for name, imp in pairs:
        print(f"{name:4s}  {imp:.3f}")


if __name__ == "__main__":
    main()
