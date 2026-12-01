import pandas as pd

from sklearn.base import BaseEstimator, TransformerMixin


class TitanicPreprocessor(BaseEstimator, TransformerMixin):

    TITLE_MAPPING = {
    "Mr": "Mr", "Miss": "Miss", "Mrs": "Mrs", "Master": "Master",
    "Dr": "Rare", "Rev": "Rare", "Col": "Rare", "Mlle": "Miss",
    "Mme": "Mrs", "Ms": "Miss", "Major": "Rare", "Lady": "Rare",
    "the Countess": "Rare", "Don": "Rare", "Sir": "Rare",
    "Capt": "Rare", "Jonkheer": "Rare", "Dona": "Rare",
    }

    TITLE_ENCODE_MAP = {
        'Mr': 0,
        'Miss': 1,
        'Mrs': 2,
        'Master': 3,
        'Rare': 4
    }

    SEX_MAP = {
        'male': 0,
        'female': 1
    }

    FEATURES = [
        "Pclass", "Sex", "Age", "Fare",
        "FamilySize", "IsAlone", "Title_encoded",
        "Embarked_Q", "Embarked_S"
    ]

    def _extract_title(self, name_series):
        titles = name_series.apply(
            lambda name: (
                str(name).split(",")[1].split(".")[0].strip()
                if "," in str(name) and "." in str(name)
                else "Rare"
            )
        )
        return titles.map(self.TITLE_MAPPING).fillna("Rare")

    # learn statistics from training data
    def fit(self, X, y=None):
        df = X.copy()

        df["Title"] = self._extract_title(df["Name"])

        self.title_age_medians_ = (
            df.groupby("Title")["Age"].median().to_dict()
        )

        self.global_age_median_ = float(df["Age"].median())
        self.fare_median_ = float(df["Fare"].median())

        return self

    # Apply what we learned
    def transform(self, X):
        df = X.copy()

        df["Title"] = self._extract_title(df["Name"])

        df["Title_encoded"] = (
            df["Title"].map(self.TITLE_ENCODE_MAP).fillna(4).astype(int)
        )

        df["Age"] = (
            df["Age"]
            .fillna(df["Title"].map(self.title_age_medians_))
            .fillna(self.global_age_median_)
        )

        df["Fare"] = df["Fare"].fillna(self.fare_median_)
        df["Embarked"] = df["Embarked"].fillna("S")

        df["FamilySize"] = df["SibSp"] + df["Parch"] + 1
        df["IsAlone"] = (df["FamilySize"] == 1).astype(int)

        df["Sex"] = df["Sex"].map(self.SEX_MAP).fillna(0).astype(int)

        df["Embarked_Q"] = (df["Embarked"] == "Q").astype(int)
        df["Embarked_S"] = (df["Embarked"] == "S").astype(int)

        return df[self.FEATURES]