"""Logistic regression on iris. Goal: understand the whole train/eval flow."""
from sklearn.datasets import load_iris
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report


def main():
    X, y = load_iris(return_X_y=True)
    X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.2, random_state=0, stratify=y)

    model = LogisticRegression(max_iter=500)
    model.fit(X_tr, y_tr)
    print(classification_report(y_te, model.predict(X_te)))


if __name__ == "__main__":
    main()
