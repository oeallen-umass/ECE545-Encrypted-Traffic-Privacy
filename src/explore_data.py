from pathlib import Path
from scipy.io import arff
import pandas as pd

# Locate Scenario A2 datasets
data_folder = (
    Path(__file__).resolve().parent.parent
    / "data" / "raw" / "Scenario_A2" / "Scenario A2-ARFF"
)

files = sorted(data_folder.glob("*.arff"))

for file in files:
    print(f"\nFile: {file.name}")

    data, _ = arff.loadarff(file)
    df = pd.DataFrame(data)

    # Decode byte strings
    for column in df.select_dtypes(include=["object"]).columns:
        df[column] = df[column].map(
            lambda value: value.decode("utf-8")
            if isinstance(value, bytes) else value
        )

    print("Shape:", df.shape)
    print("Columns:", df.columns.tolist())

    print("\nClass distribution:")
    print(df.iloc[:, -1].value_counts())