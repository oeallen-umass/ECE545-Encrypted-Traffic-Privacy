from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.model_selection import LeaveOneGroupOut
from sklearn.ensemble import RandomForestClassifier
from sklearn.dummy import DummyClassifier
from sklearn.metrics import (
    accuracy_score,
    f1_score,
    classification_report,
    ConfusionMatrixDisplay
)

project_root = Path(__file__).resolve().parent.parent
input_file = project_root / "data" / "processed" / "own_traffic_features.csv"

results_folder = project_root / "results"
results_folder.mkdir(exist_ok=True)

df = pd.read_csv(input_file)

# Group captures by collection round
groups = df["Capture"].str.rsplit("_", n=1).str[-1]

X = df.drop(columns=["Capture", "Activity", "Window"])
y = df["Activity"]

X = X.replace([np.inf, -np.inf], np.nan)

splitter = LeaveOneGroupOut()

results = []
all_labels = []
all_predictions = []

# Evaluate on unseen capture rounds
for train_index, test_index in splitter.split(X, y, groups):
    X_train = X.iloc[train_index].copy()
    X_test = X.iloc[test_index].copy()
    y_train = y.iloc[train_index]
    y_test = y.iloc[test_index]

    test_round = groups.iloc[test_index].iloc[0]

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

    baseline_accuracy = accuracy_score(
        y_test, baseline_predictions
    )
    baseline_f1 = f1_score(
        y_test, baseline_predictions, average="macro"
    )

    results.append({
        "Test Round": test_round,
        "Training Samples": len(X_train),
        "Testing Samples": len(X_test),
        "Baseline Accuracy": baseline_accuracy,
        "Baseline Macro F1": baseline_f1,
        "Accuracy": accuracy,
        "Macro F1": macro_f1
    })

    all_labels.extend(y_test)
    all_predictions.extend(predictions)

    print(f"\nTest round: {test_round}")
    print(f"Training samples: {len(X_train)}")
    print(f"Testing samples: {len(X_test)}")
    print(f"Baseline accuracy: {baseline_accuracy:.4f}")
    print(f"Baseline macro F1: {baseline_f1:.4f}")
    print(f"Accuracy: {accuracy:.4f}")
    print(f"Macro F1: {macro_f1:.4f}")

# Summarize results across rounds
results_df = pd.DataFrame(results)

mean_accuracy = results_df["Accuracy"].mean()
mean_f1 = results_df["Macro F1"].mean()

overall_accuracy = accuracy_score(all_labels, all_predictions)
overall_f1 = f1_score(
    all_labels, all_predictions, average="macro"
)

report = classification_report(all_labels, all_predictions)

print(f"\nMean round accuracy: {mean_accuracy:.4f}")
print(f"Mean round macro F1: {mean_f1:.4f}")
print(f"Overall accuracy: {overall_accuracy:.4f}")
print(f"Overall macro F1: {overall_f1:.4f}")

print("\nClassification Report:")
print(report)

# Save results
results_df.to_csv(
    results_folder / "own_traffic_classification.csv",
    index=False
)

with open(results_folder / "own_traffic_report.txt", "w") as f:
    f.write(f"Mean round accuracy: {mean_accuracy:.4f}\n")
    f.write(f"Mean round macro F1: {mean_f1:.4f}\n")
    f.write(f"Overall accuracy: {overall_accuracy:.4f}\n")
    f.write(f"Overall macro F1: {overall_f1:.4f}\n\n")
    f.write("Classification Report:\n")
    f.write(report)

# Plot confusion matrix
fig, ax = plt.subplots(figsize=(8, 6))

ConfusionMatrixDisplay.from_predictions(
    all_labels,
    all_predictions,
    ax=ax,
    cmap="Blues"
)

ax.set_title("Personal Traffic Activity Classification")
plt.tight_layout()

plt.savefig(
    results_folder / "own_traffic_confusion_matrix.png",
    dpi=300,
    bbox_inches="tight"
)

# Plot performance across rounds
ax = results_df.plot(
    x="Test Round",
    y=["Baseline Accuracy", "Accuracy", "Macro F1"],
    kind="bar",
    figsize=(9, 6),
    rot=0
)

ax.set_title("Personal Traffic Classification by Capture Round")
ax.set_ylabel("Score")
ax.set_ylim(0, 1)

plt.tight_layout()

plt.savefig(
    results_folder / "own_traffic_comparison.png",
    dpi=300,
    bbox_inches="tight"
)

plt.show()