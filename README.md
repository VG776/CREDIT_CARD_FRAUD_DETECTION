# Credit Card Fraud Detection

A hybrid **Linear Algebra & Machine Learning** credit card fraud detection system combining **QR Decomposition (Gram-Schmidt)**, **Eigenanalysis**, and **scikit-learn** classification, served through a **Flask** web interface.

---

## Overview

This project investigates credit card transaction fraud from both a numerical linear algebra perspective (matrix conditioning, orthogonal basis projection via Gram-Schmidt QR decomposition, and eigenvalue/PCA structure) and a supervised ML perspective, complete with a Flask frontend for interactive fraud risk scoring.

### Architecture

```mermaid
flowchart LR
    DATA["Transaction Dataset<br/>(data/dataset.csv)"] --> LA["Linear Algebra Pipeline<br/>(QR / Gram-Schmidt / Eigenanalysis)"]
    LA --> ML["Fraud Classification Model<br/>(models/fraud_detection_model.pkl)"]
    ML --> API["Flask Web App<br/>(frontend/app.py)"]
```

---

## Analysis Visualization

![Fraud Analysis](report/fraud_analysis.png)

---

## Repository Structure

```text
CREDIT_CARD_FRAUD_DETECTION/
├── data/                  # Transaction dataset, QR matrices & prediction arrays
├── frontend/
│   ├── static/            # CSS & JS assets
│   ├── templates/         # HTML templates
│   └── app.py             # Flask inference server
├── models/
│   └── fraud_detection_model.pkl
├── notebooks/             # Step-by-step Linear Algebra & ML notebooks
├── report/                # Analysis plots & documentation
├── quickstart.py          # Quick verification & inference script
├── requirements.txt       # Python dependencies
├── run_frontend.sh        # Frontend launch script
├── LICENSE                # MIT License
└── README.md
```

---

## Setup & Usage

```bash
pip install -r requirements.txt
python3 quickstart.py
```

To launch the Flask web interface:
```bash
bash run_frontend.sh
```

---

## Author & License
- **Author**: [VG776](https://github.com/VG776)
- **License**: [MIT](LICENSE)
