from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from scipy.io import arff
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, f1_score

# Locate dataset and results folders
project_root = Path(__file__).resolve().parent.parent
data_folder = (
    project_root / "data" / "raw"
    / "Scenario_A2" / "Scenario A2-ARFF"
)

results_folder = project_root / "results"
results_folder.mkdir(exist_ok=True)

windows = [15, 30, 60, 120]
traffic_types = {
    "Non-VPN": "NO-VPN",
    "VPN": "VPN"
}

results = []

# Evaluate each observation window for both traffic types
for traffic_name, file_suffix in traffic_types.items():
    for window in windows:
        pattern = f"*{window}s-{file_suffix}.arff"
        files = list(data_folder.glob(pattern))

        if len(files) != 1:
            raise FileNotFoundError(
                f"Expected one file matching {pattern}, found {len(files)}"
            )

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
            "Traffic": traffic_name,
            "Window (s)": window,
            "Samples": len(df),
            "Accuracy": accuracy,
            "Macro F1": macro_f1
        })

        print(
            f"{traffic_name:8s} | {window:3d}s | "
            f"Samples: {len(df):5d} | "
            f"Accuracy: {accuracy:.4f} | "
            f"Macro F1: {macro_f1:.4f}"
        )

# Save results
results_df = pd.DataFrame(results)
results_df.to_csv(
    results_folder / "window_comparison.csv",
    index=False
)

# Plot classification performance across windows
fig, axes = plt.subplots(1, 2, figsize=(13, 5))

for traffic_name in traffic_types:
    subset = results_df[
        results_df["Traffic"] == traffic_name
    ].sort_values("Window (s)")

    axes[0].plot(
        subset["Window (s)"],
        subset["Accuracy"],
        marker="o",
        label=traffic_name
    )

    axes[1].plot(
        subset["Window (s)"],
        subset["Macro F1"],
        marker="o",
        label=traffic_name
    )

axes[0].set_title("Classification Accuracy")
axes[1].set_title("Macro F1 Score")

for ax in axes:
    ax.set_xlabel("Observation Window (seconds)")
    ax.set_ylabel("Score")
    ax.set_xticks(windows)
    ax.set_ylim(0, 1)
    ax.grid(alpha=0.3)
    ax.legend()

fig.suptitle("Effect of Observation Window on Traffic Classification")
plt.tight_layout()

plt.savefig(
    results_folder / "window_comparison.png",
    dpi=300,
    bbox_inches="tight"
)
plt.show()