"""k-NN on sklearn digits. Sweep k to see the bias/variance tradeoff."""
import numpy as np
from sklearn.datasets import load_digits
from sklearn.neighbors import KNeighborsClassifier
from sklearn.model_selection import cross_val_score


def main():
    X, y = load_digits(return_X_y=True)
    for k in [1, 3, 5, 7, 11, 21]:
        scores = cross_val_score(KNeighborsClassifier(n_neighbors=k), X, y, cv=5)
        print(f"k={k:2d}  cv_acc={np.mean(scores):.3f} +/- {np.std(scores):.3f}")


if __name__ == "__main__":
    main()
