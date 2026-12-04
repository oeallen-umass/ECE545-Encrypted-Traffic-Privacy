# Analyzing Privacy in Encrypted Network Traffic

ECE 545 – Final Project  
University of Massachusetts Amherst  
Oisin Allen and William Lewis

## Overview

This project uses machine learning to investigate whether network activity can be identified using traffic metadata without decrypting packet contents.

Experiments are conducted using the ISCXVPN2016 public dataset and independently collected Wireshark captures.

## Requirements

- Python 3.12
- Wireshark / TShark 4.6.10 (required for raw packet processing)

Install Python dependencies:

```powershell
python -m pip install -r requirements.txt
```

## Project Structure

```text
ECE545-Encrypted-Traffic-Privacy/
├── data/
│   └── processed/    # Extracted traffic features
├── results/          # Experimental results and graphs
├── src/              # Python scripts
├── .gitignore
├── README.md
└── requirements.txt
```

## Dataset

The public dataset is available from the University of New Brunswick:

https://www.unb.ca/cic/datasets/vpn.html

Place the Scenario A2 dataset in:

```text
data/raw/Scenario_A2/Scenario A2-ARFF/
```

Personal packet captures, if available, should be stored in:

```text
data/raw/own_captures/
├── browsing/
├── streaming/
└── voip/
```

Personal captures are named using their activity and collection round, such as `browsing_A.pcapng`.

Raw datasets and packet captures are excluded from version control. Processed personal traffic datasets are included in the repository.

## Running the Project

Run all commands from the project root.

### Public Dataset Experiments

```powershell
python src/explore_data.py
python src/train_model.py
python src/compare_models.py
python src/feature_importance.py
python src/compare_vpn.py
python src/compare_windows.py
```

### Personal Traffic Processing

To extract features from raw packet captures, configure the TShark installation path in `src/process_captures.py` and run:

```powershell
python src/process_captures.py
```

Enter the capture device MAC address when prompted.

This step can be skipped when using the processed datasets included in the repository.

### Personal Traffic Experiments

```powershell
python src/classify_own_traffic.py
python src/compare_splits.py
python src/classify_windows.py
```

Processed datasets are saved in `data/processed/`. Experimental metrics, classification reports, and graphs are saved in `results/`.