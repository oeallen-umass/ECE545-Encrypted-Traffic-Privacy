from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.dummy import DummyClassifier
from sklearn.metrics import accuracy_score, f1_score, classification_report

project_root = Path(__file__).resolve().parent.parent
input_file = project_root / "data" / "processed" / "own_traffic_features.csv"

results_folder = project_root / "results"
results_folder.mkdir(exist_ok=True)

df = pd.read_csv(input_file)

# Separate features and activity labels
X = df.drop(columns=["Capture", "Activity", "Window"])
y = df["Activity"]

X = X.replace([np.inf, -np.inf], np.nan)

# Split flows randomly into training and testing sets
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42,
    stratify=y
)

# Fill missing values using training set medians
medians = X_train.median().fillna(0)
X_train = X_train.fillna(medians)
X_test = X_test.fillna(medians)

baseline = DummyClassifier(strategy="most_frequent")
baseline.fit(X_train, y_train)
baseline_predictions = baseline.predict(X_test)

model = RandomForestClassifier(
    n_estimators=100,
    random_state=42,
    n_jobs=-1
)

model.fit(X_train, y_train)
predictions = model.predict(X_test)

accuracy = accuracy_score(y_test, predictions)
macro_f1 = f1_score(y_test, predictions, average="macro")

baseline_accuracy = accuracy_score(y_test, baseline_predictions)
baseline_f1 = f1_score(
    y_test, baseline_predictions, average="macro"
)

print("Random 80/20 Split")
print(f"Training samples: {len(X_train)}")
print(f"Testing samples: {len(X_test)}")
print(f"Baseline accuracy: {baseline_accuracy:.4f}")
print(f"Baseline macro F1: {baseline_f1:.4f}")
print(f"Accuracy: {accuracy:.4f}")
print(f"Macro F1: {macro_f1:.4f}")

print("\nClassification Report:")
print(classification_report(y_test, predictions))

# Load capture-separated results
capture_results = pd.read_csv(
    results_folder / "own_traffic_classification.csv"
)

weights = capture_results["Testing Samples"]

capture_accuracy = np.average(
    capture_results["Accuracy"], weights=weights
)

capture_baseline = np.average(
    capture_results["Baseline Accuracy"], weights=weights
)

# Compare evaluation methods
results = pd.DataFrame([
    {
        "Evaluation": "Random Split",
        "Baseline Accuracy": baseline_accuracy,
        "Accuracy": accuracy
    },
    {
        "Evaluation": "Capture-Separated",
        "Baseline Accuracy": capture_baseline,
        "Accuracy": capture_accuracy
    }
])

print("\nEvaluation Comparison:")
print(results.to_string(index=False))

results.to_csv(
    results_folder / "split_comparison.csv",
    index=False
)

ax = results.plot(
    x="Evaluation",
    y=["Baseline Accuracy", "Accuracy"],
    kind="bar",
    figsize=(8, 6),
    rot=0
)

ax.set_title("Traffic Classification by Evaluation Method")
ax.set_ylabel("Accuracy")
ax.set_ylim(0, 1)

plt.tight_layout()

plt.savefig(
    results_folder / "split_comparison.png",
    dpi=300,
    bbox_inches="tight"
)

plt.show()