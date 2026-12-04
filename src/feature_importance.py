from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from scipy.io import arff
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.inspection import permutation_importance
from sklearn.metrics import accuracy_score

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

accuracy = accuracy_score(y_test, model.predict(X_test))
print(f"Model accuracy: {accuracy:.4f}")

# Measure accuracy loss when each feature is shuffled
importance = permutation_importance(
    model,
    X_test,
    y_test,
    scoring="accuracy",
    n_repeats=5,
    random_state=42,
    n_jobs=-1
)

importance_df = pd.DataFrame({
    "Feature": X.columns,
    "Importance": importance.importances_mean,
    "Std": importance.importances_std
}).sort_values("Importance", ascending=False)

print("\nTop 10 features:")
print(importance_df.head(10).to_string(index=False))

# Save results
results_folder = project_root / "results"
results_folder.mkdir(exist_ok=True)

importance_df.to_csv(
    results_folder / "feature_importance_15s_nonvpn.csv",
    index=False
)

# Plot top 10 features
top_features = importance_df.head(10).sort_values("Importance")

plt.figure(figsize=(10, 6))

plt.barh(
    top_features["Feature"],
    top_features["Importance"]
)

plt.xlabel("Decrease in Accuracy When Feature Is Shuffled")
plt.title("Feature Importance - 15s Non-VPN Traffic")
plt.tight_layout()

plt.savefig(
    results_folder / "feature_importance_15s_nonvpn.png",
    dpi=300,
    bbox_inches="tight"
)

plt.show()