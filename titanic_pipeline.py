"""Titanic with a sklearn Pipeline. Proper preprocessing that doesn't leak."""
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.model_selection import cross_val_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler


NUM = ["Age", "Fare", "SibSp", "Parch"]
CAT = ["Sex", "Embarked", "Pclass"]


def build_pipeline() -> Pipeline:
    num = Pipeline([("imp", SimpleImputer(strategy="median")), ("sc", StandardScaler())])
    cat = Pipeline(
        [("imp", SimpleImputer(strategy="most_frequent")), ("oh", OneHotEncoder(handle_unknown="ignore"))]
    )
    pre = ColumnTransformer([("num", num, NUM), ("cat", cat, CAT)])
    return Pipeline([("pre", pre), ("clf", RandomForestClassifier(n_estimators=300, random_state=0))])


def main(path: str = "data/titanic.csv"):
    df = pd.read_csv(path)
    X = df[NUM + CAT]
    y = df["Survived"]
    pipe = build_pipeline()
    scores = cross_val_score(pipe, X, y, cv=5, scoring="accuracy")
    print(f"cv_acc={scores.mean():.3f} +/- {scores.std():.3f}")


if __name__ == "__main__":
    main()
