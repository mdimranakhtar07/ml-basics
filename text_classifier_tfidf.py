"""tfidf + logreg on 20 newsgroups subset."""
from sklearn.datasets import fetch_20newsgroups
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report
from sklearn.pipeline import Pipeline


CATS = ["alt.atheism", "soc.religion.christian", "comp.graphics", "sci.med"]


def main():
    tr = fetch_20newsgroups(subset="train", categories=CATS)
    te = fetch_20newsgroups(subset="test", categories=CATS)
    pipe = Pipeline(
        [
            ("tfidf", TfidfVectorizer(min_df=2, max_df=0.9, ngram_range=(1, 2))),
            ("clf", LogisticRegression(max_iter=1000)),
        ]
    )
    pipe.fit(tr.data, tr.target)
    print(classification_report(te.target, pipe.predict(te.data), target_names=tr.target_names))


if __name__ == "__main__":
    main()
