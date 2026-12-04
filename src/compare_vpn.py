from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from scipy.io import arff
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, f1_score, classification_report

# Locate datasets
project_root = Path(__file__).resolve().parent.parent
data_folder = (
    project_root / "data" / "raw"
    / "Scenario_A2" / "Scenario A2-ARFF"
)

results_folder = project_root / "results"
results_folder.mkdir(exist_ok=True)

datasets = {
    "Non-VPN": "*15s-NO-VPN.arff",
    "VPN": "*15s-VPN.arff"
}

results = []
class_results = []

# Train and evaluate each dataset
for dataset_name, pattern in datasets.items():
    files = list(data_folder.glob(pattern))

    if not files:
        raise FileNotFoundError(f"Dataset not found: {pattern}")

    data, _ = arff.loadarff(files[0])
    df = pd.DataFrame(data)
    df["class1"] = df["class1"].str.decode("utf-8")

    # Remove VPN prefix to match activity labels
    df["class1"] = df["class1"].str.replace(
        "VPN-", "", regex=False
    )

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
    predictions = model.predict(X_test)

    accuracy = accuracy_score(y_test, predictions)
    macro_f1 = f1_score(y_test, predictions, average="macro")

    results.append({
        "Dataset": dataset_name,
        "Accuracy": accuracy,
        "Macro F1": macro_f1,
        "Samples": len(df)
    })

    report = classification_report(
        y_test, predictions, output_dict=True
    )

    for activity in sorted(y.unique()):
        class_results.append({
            "Dataset": dataset_name,
            "Activity": activity,
            "Precision": report[activity]["precision"],
            "Recall": report[activity]["recall"],
            "F1": report[activity]["f1-score"]
        })

    print(f"\n{dataset_name}")
    print(f"Samples: {len(df)}")
    print(f"Accuracy: {accuracy:.4f}")
    print(f"Macro F1: {macro_f1:.4f}")
    print(classification_report(y_test, predictions))

# Save results
results_df = pd.DataFrame(results)
class_df = pd.DataFrame(class_results)

results_df.to_csv(
    results_folder / "vpn_comparison_15s.csv",
    index=False
)

class_df.to_csv(
    results_folder / "vpn_class_performance_15s.csv",
    index=False
)

# Plot classification performance
ax = results_df.plot(
    x="Dataset",
    y=["Accuracy", "Macro F1"],
    kind="bar",
    figsize=(8, 6),
    rot=0
)

ax.set_title("VPN vs Non-VPN Activity Classification (15s)")
ax.set_ylabel("Score")
ax.set_xlabel("")
ax.set_ylim(0, 1)
ax.legend(loc="upper right")

plt.tight_layout()
plt.savefig(
    results_folder / "vpn_comparison_15s.png",
    dpi=300,
    bbox_inches="tight"
)
plt.show()