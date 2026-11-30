from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler


CATEGORICAL_FEATURES = ["SEX", "EDUCATION", "MARRIAGE"]


def build_preprocessor(numerical_features):
    return ColumnTransformer(
        transformers=[
            ("num", StandardScaler(), numerical_features),
            (
                "cat",
                OneHotEncoder(handle_unknown="ignore"),
                CATEGORICAL_FEATURES,
            ),
        ]
    )


def build_logistic_regression(numerical_features):
    return Pipeline(
        steps=[
            ("preprocessor", build_preprocessor(numerical_features)),
            (
                "model",
                LogisticRegression(max_iter=1000, random_state=42),
            ),
        ]
    )


def build_random_forest(numerical_features):
    return Pipeline(
        steps=[
            ("preprocessor", build_preprocessor(numerical_features)),
            (
                "model",
                RandomForestClassifier(
                    n_estimators=200,
                    random_state=42,
                    n_jobs=-1,
                ),
            ),
        ]
    )
