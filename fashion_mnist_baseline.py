"""MLP baseline on fashion-MNIST using sklearn. Slow but educational."""
from sklearn.datasets import fetch_openml
from sklearn.model_selection import train_test_split
from sklearn.neural_network import MLPClassifier
from sklearn.preprocessing import StandardScaler


def main():
    X, y = fetch_openml("Fashion-MNIST", version=1, return_X_y=True, as_frame=False)
    X = X / 255.0
    X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.2, random_state=0)
    sc = StandardScaler().fit(X_tr)

    mlp = MLPClassifier(hidden_layer_sizes=(128, 64), max_iter=20, random_state=0)
    mlp.fit(sc.transform(X_tr), y_tr)
    print(f"train: {mlp.score(sc.transform(X_tr), y_tr):.3f}")
    print(f"test:  {mlp.score(sc.transform(X_te), y_te):.3f}")


if __name__ == "__main__":
    main()
