from pathlib import Path
import time
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from scipy.io import arff
from sklearn.model_selection import train_test_split
from sklearn.dummy import DummyClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import accuracy_score, f1_score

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

models = {
    "Dummy Baseline": DummyClassifier(strategy="most_frequent"),

    "Logistic Regression": make_pipeline(
        StandardScaler(),
        LogisticRegression(max_iter=3000)
    ),

    "Random Forest": RandomForestClassifier(
        n_estimators=100,
        random_state=42,
        n_jobs=-1
    )
}

# Train and evaluate each model
results = []

for name, model in models.items():
    start_time = time.perf_counter()
    model.fit(X_train, y_train)
    training_time = time.perf_counter() - start_time

    predictions = model.predict(X_test)

    accuracy = accuracy_score(y_test, predictions)
    macro_f1 = f1_score(y_test, predictions, average="macro")

    results.append({
        "Model": name,
        "Accuracy": accuracy,
        "Macro F1": macro_f1,
        "Training Time (s)": training_time
    })

    print(f"\n{name}")
    print(f"Accuracy: {accuracy:.4f}")
    print(f"Macro F1: {macro_f1:.4f}")
    print(f"Training Time: {training_time:.2f} seconds")

# Save results
results_folder = project_root / "results"
results_folder.mkdir(exist_ok=True)

results_df = pd.DataFrame(results)

results_df.to_csv(
    results_folder / "model_comparison_15s_nonvpn.csv",
    index=False
)

# Plot model performance
ax = results_df.plot(
    x="Model",
    y=["Accuracy", "Macro F1"],
    kind="bar",
    figsize=(10, 6),
    rot=0
)

ax.set_title("Model Comparison - 15s Non-VPN Traffic")
ax.set_ylabel("Score")
ax.set_xlabel("")
ax.set_ylim(0, 1)
ax.legend(loc="upper left")

plt.tight_layout()
plt.savefig(
    results_folder / "model_comparison_15s_nonvpn.png",
    dpi=300,
    bbox_inches="tight"
)
plt.show()