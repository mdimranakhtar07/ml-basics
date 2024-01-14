# ml-basics

Small ML experiments while learning scikit-learn, pandas, and numpy. Each file is a self-contained script using a classic dataset.

## Scripts
- `iris_classifier.py` — logistic regression on iris
- `titanic_pipeline.py` — preprocessing + RF on titanic
- `california_housing_regression.py` — linear & tree models on housing
- `digits_knn.py` — k-NN on MNIST-like digits
- `breast_cancer_logreg.py` — regularized logreg with CV
- `wine_clustering.py` — k-means on wine features
- `diabetes_feature_importance.py` — feature importance with a random forest
- `fashion_mnist_baseline.py` — MLP baseline on fashion-MNIST
- `text_classifier_tfidf.py` — tfidf + logreg for newsgroups

## Run
```
pip install -r requirements.txt
python iris_classifier.py
```
