from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from scipy.io import arff
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    ConfusionMatrixDisplay
)

# Locate and load the dataset
project_root = Path(__file__).resolve().parent.parent
data_folder = (
    project_root / "data" / "raw"
    / "Scenario_A2" / "Scenario A2-ARFF"
)

files = list(data_folder.glob("*15s-NO-VPN.arff"))

if not files:
    raise FileNotFoundError("Dataset not found.")

data, _ = arff.loadarff(files[0])
df = pd.DataFrame(data)
df["class1"] = df["class1"].str.decode("utf-8")

X = df.drop(columns=["class1"])
y = df["class1"]

X = X.replace([np.inf, -np.inf], np.nan)

X_train, X_test, y_train, y_test = train_test_split(
    X, y,
    test_size=0.2,
    random_state=42,
    stratify=y
)

# Fill missing values using training set medians
medians = X_train.median().fillna(0)
X_train = X_train.fillna(medians)
X_test = X_test.fillna(medians)

model = RandomForestClassifier(
    n_estimators=100,
    random_state=42,
    n_jobs=-1
)

model.fit(X_train, y_train)

# Evaluate model performance
predictions = model.predict(X_test)
accuracy = accuracy_score(y_test, predictions)
report = classification_report(y_test, predictions)

print(f"Accuracy: {accuracy:.4f}")
print("\nClassification Report:")
print(report)

results_folder = project_root / "results"
results_folder.mkdir(exist_ok=True)

# Plot confusion matrix
fig, ax = plt.subplots(figsize=(10, 8))

ConfusionMatrixDisplay.from_predictions(
    y_test,
    predictions,
    ax=ax,
    cmap="Blues",
    xticks_rotation=45
)

plt.title("Encrypted Traffic Activity Classification")
plt.tight_layout()

plt.savefig(
    results_folder / "confusion_matrix_15s_nonvpn.png",
    dpi=300,
    bbox_inches="tight"
)

plt.show()

# Save classification results
with open(results_folder / "random_forest_15s_nonvpn.txt", "w") as f:
    f.write(f"Accuracy: {accuracy:.4f}\n\n")
    f.write("Classification Report:\n")
    f.write(report)