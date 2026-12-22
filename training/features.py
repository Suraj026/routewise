import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.pipeline import FeatureUnion, make_pipeline
from sklearn.preprocessing import FunctionTransformer, StandardScaler


def length_features(texts):
    return np.array([[len(text), len(text.split())] for text in texts], dtype=float)


def build_features() -> FeatureUnion:
    return FeatureUnion(
        [
            (
                "tfidf",
                TfidfVectorizer(
                    lowercase=True,
                    ngram_range=(1, 1),
                    norm="l2",
                ),
            ),
            (
                "lengths",
                make_pipeline(
                    FunctionTransformer(
                        length_features,
                        validate=False,
                    ),
                    StandardScaler(),
                ),
            ),
        ]
    )
