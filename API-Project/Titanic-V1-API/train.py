import json 
from pathlib import Path

import joblib
import pandas as pd
import sklearn

from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression

from app.preprocessor import TitanicPreprocessor

# Paths
BASE_DIR = Path(__file__).resolve().parent

DATA_PATH = BASE_DIR / "data" / "train.csv"
ARTIFACTS_DIR = BASE_DIR / "artifacts"

ARTIFACTS_DIR.mkdir(parents=True, exist_ok=True)

MODEL_PATH = ARTIFACTS_DIR / "titanic_v1.joblib"
METADATA_PATH = ARTIFACTS_DIR / "metadata.json"


# Load dataset
df = pd.read_csv(DATA_PATH)

# Separate features and target
y = df['Survived']
X = df.drop(columns=['Survived']) 

print(df.shape)
print(X.shape)
print(y.shape)

X_train, X_test, y_train, y_test = train_test_split(
    X, y, 
    test_size=0.2,
    random_state=42,
    stratify=y
) 

print("X_train:", X_train.shape)
print("X_test:", X_test.shape)
print("y_train:", y_train.shape)
print("y_test:", y_test.shape)


# Assemble and train the Pipeline
pipeline = Pipeline([
    ("preprocessor", TitanicPreprocessor()),
    ("scaler", StandardScaler()),
    ("classifier", LogisticRegression(
        C=1.0,
        max_iter=1000,
        random_state=42
    ))
])

# Train the pipeline
pipeline.fit(X_train, y_train) 

# Evaluate accuracy
test_acc = accuracy_score(y_test, pipeline.predict(X_test))

print(f"Test Accuracy: {test_acc:.4f}")

# Saving the trained Pipeline
joblib.dump(pipeline, MODEL_PATH)

print(f"Model saved at: {MODEL_PATH}")

# Metadata
metadata = {
    "model_version": "v1",
    "algorithm": "LogisticRegression",
    "features": TitanicPreprocessor.FEATURES,
    "raw_inputs": [
        "Pclass", "Name", "Sex", "Age",
        "SibSp", "Parch", "Fare", "Embarked"
    ],
    "test_accuracy": round(float(test_acc), 4),
    "sklearn_version": sklearn.__version__
}

with open(METADATA_PATH, "w") as f:
    json.dump(metadata, f, indent=2)

print(f"Metadata saved at: {METADATA_PATH}")