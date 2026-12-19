
import pandas as pd
import joblib
from pathlib import Path

from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report

DATA_DIR = Path("dataset")
MODEL_DIR = Path("model")
MODEL_DIR.mkdir(exist_ok=True)

data = []

for letter in ["A", "B", "C"]:
    file_path = DATA_DIR / f"{letter}.csv"

    if not file_path.exists():
        raise FileNotFoundError(f"Missing file: {file_path}")

    df = pd.read_csv(file_path, header=None)
    data.append(df)

dataset = pd.concat(data, ignore_index=True)

if dataset.shape[1] != 127:
    raise ValueError("Dataset must contain 127 columns.")

X = dataset.iloc[:, 1:].values
y = dataset.iloc[:, 0].values

print("Dataset shape:", dataset.shape)
print("\nSamples per letter:")
print(dataset.iloc[:, 0].value_counts())

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42,
    stratify=y
)

model = RandomForestClassifier(
    n_estimators=150,
    random_state=42,
    class_weight="balanced"
)

print("\nTraining model...")

model.fit(X_train, y_train)

predictions = model.predict(X_test)

accuracy = accuracy_score(y_test, predictions)

print("\nModel accuracy:", round(accuracy * 100, 2), "%")

print("\nClassification Report:")
print(classification_report(
    y_test,
    predictions,
    zero_division=0
))

joblib.dump(model, MODEL_DIR / "sign_model.pkl")

print("\nModel saved successfully!")
print("Location: model/sign_model.pkl")
