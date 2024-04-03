"""k-means on wine features. Use elbow method to pick k."""
import numpy as np
from sklearn.cluster import KMeans
from sklearn.datasets import load_wine
from sklearn.preprocessing import StandardScaler


def main():
    X, _y = load_wine(return_X_y=True)
    X = StandardScaler().fit_transform(X)

    inertias = []
    for k in range(1, 11):
        km = KMeans(n_clusters=k, n_init=10, random_state=0)
        km.fit(X)
        inertias.append(km.inertia_)
    for k, inertia in enumerate(inertias, 1):
        print(f"k={k:2d}  inertia={inertia:.1f}")


if __name__ == "__main__":
    main()
