# Credit Card Fraud Detection - Linear Algebra Application (LAA)

## Project Overview

This project demonstrates a **Linear Algebra-Based Approach** to credit card fraud detection using only fundamental LA concepts:
- **Matrix Representation** (RREF, Rank)
- **QR Decomposition** (Gram-Schmidt Orthogonalization)
- **Least Squares Regression** (Stable solution via QR)
- **Eigenvalue Analysis** (Pattern Discovery)

## Key Improvement Over Original

**Original Issue**: QR decomposition was computed but not used in the least squares solution.

**This Implementation**: 
- Computes QR decomposition (Gram-Schmidt)
- **Uses QR directly for stable least squares**: `x = R⁻¹Q^T b` instead of normal equations
- Makes Gram-Schmidt an integral part of the prediction pipeline

## Project Structure

```
CREDIT_CARD_FRAUD_DETECTION/
├── data/                          # Matrices and intermediate results
│   ├── dataset.csv               # Original dataset
│   ├── A_matrix.npy              # Feature matrix (10000 × 12)
│   ├── b_vector.npy              # Target vector (10000,)
│   ├── A_cleaned.npy             # Cleaned matrix after redundancy removal
│   ├── Q_orthogonal.npy          # Q matrix from QR decomposition
│   ├── R_matrix.npy              # R matrix from QR decomposition
│   ├── coefficients.npy          # Learned weights (least squares solution)
│   ├── predictions.npy           # Raw predictions
│   ├── fraud_probabilities.npy   # Normalized probabilities [0, 1]
│   └── fraud_predictions.npy     # Binary predictions
│
├── notebooks/                     # Jupyter notebooks (4 persons)
│   ├── Person1_Data_and_Matrix.ipynb
│   ├── Person2_Matrix_Operations.ipynb
│   ├── Person3_Gram_Schmidt_and_Prediction.ipynb
│   └── Person4_Eigenanalysis_and_Final_Predictions.ipynb
│
├── models/                        # Trained model
│   └── fraud_detection_model.pkl  # Pickled model for deployment
│
├── frontend/                      # Flask web application
│   ├── app.py                     # Flask backend
│   ├── templates/
│   │   └── index.html            # Web UI
│   └── static/
│       ├── style.css             # Styling
│       └── script.js             # Frontend logic
│
├── src/                          # Original Python scripts (reference)
│   ├── matrix.py
│   ├── operations.py
│   ├── gram_schmidt.py
│   └── person4_analysis.py
│
└── README.md                     # This file
```

## Linear Algebra Pipeline

### STEP 1-2: Data Preparation (Person 1)
- Load dataset
- Separate features (A) and target (b)
- One-hot encode categorical features
- Result: A matrix (10000 × 12)

### STEP 3-5: Matrix Simplification (Person 2)
- Compute rank and RREF
- Identify dependent features
- Select independent basis
- Result: Cleaned matrix (10000 × 8)

### STEP 6-8: Gram-Schmidt & Least Squares (Person 3) **← KEY IMPROVEMENT**
- **QR Decomposition**: A = QR via Gram-Schmidt
  - Q: Orthonormal basis (10000 × 8)
  - R: Upper triangular (8 × 8)
- **Least Squares via QR**: x = R⁻¹Q^T b
  - Numerically stable (avoids ATA squaring condition number)
  - Uses orthogonalized features
- Result: Coefficients (8,) for prediction

### STEP 9-10: Eigenanalysis & Deployment (Person 4)
- Eigenvalue decomposition of covariance matrix
- Pattern discovery in fraud transactions
- Final predictions and model export
- Result: Model pickle file

## Running the Notebooks

### Prerequisites
```bash
pip install pandas numpy sympy matplotlib jupyter scipy scikit-learn flask
```

### Option 1: Run Sequentially in Jupyter
```bash
cd notebooks/
jupyter notebook
```

Then open each notebook in order (Person 1 → Person 2 → Person 3 → Person 4)

Each notebook:
1. Loads data from previous person
2. Performs its computation
3. Saves results to `../data/`
4. Displays results and metrics

### Option 2: Run All at Once (Python)
```bash
python run_all_notebooks.py
```

## Training & Exporting Model

After running Person 4 notebook, the model is automatically exported to:
```
models/fraud_detection_model.pkl
```

The pickle file contains:
- `coefficients`: Learned weights from least squares
- `basis_features`: Feature names
- `pred_min`, `pred_max`: Prediction range for normalization
- `threshold`: Classification threshold (0.5)
- `eigenvalues`, `eigenvectors`: Top 5 from eigenanalysis
- `metrics`: Model performance metrics

## Running the Frontend

### Start Flask App
```bash
cd frontend/
python app.py
```

Visit: `http://localhost:5000`

### Features
- **Live Predictor Tab**: Enter transaction and get fraud score
- **Math Explainer Tab**: View model equations, metrics, and coefficients
- **Analysis Charts Tab**: Visualizations (expandable)

## Dataset

- **Transactions**: 10,000
- **Features**: 9 (before encoding)
  - amount
  - transaction_hour
  - merchant_category (categorical, 5 values)
  - foreign_transaction (binary)
  - location_mismatch (binary)
  - device_trust_score
  - velocity_last_24h
  - cardholder_age
- **Target**: is_fraud (binary)
- **Fraud Rate**: ~1.51%

## Key Performance Metrics

| Metric | Value |
|--------|-------|
| Accuracy | (Calculated per run) |
| Sensitivity | (Calculated per run) |
| Precision | (Calculated per run) |
| F1 Score | (Calculated per run) |
| MSE | (Calculated per run) |
| R² | (Calculated per run) |

## Mathematical Concepts Used

- **Vector Spaces & Subspaces**
- **Basis & Dimension**
- **Rank & Nullity**
- **Matrix Decomposition** (QR via Gram-Schmidt)
- **Orthogonal Projections**
- **Least Squares Approximation**
- **Eigenvalue Decomposition**
- **Covariance & Principal Component Analysis**

## Files Reference

### Notebooks (in order)
1. `Person1_Data_and_Matrix.ipynb` - Data loading, matrix preparation
2. `Person2_Matrix_Operations.ipynb` - RREF, rank, basis selection
3. `Person3_Gram_Schmidt_and_Prediction.ipynb` - QR, least squares (**IMPROVED**)
4. `Person4_Eigenanalysis_and_Final_Predictions.ipynb` - Eigenanalysis, model export

### Frontend
- `frontend/app.py` - Flask backend with model loading and prediction
- `frontend/templates/index.html` - Web UI
- `frontend/static/style.css` - Styling
- `frontend/static/script.js` - Interactivity

## How Gram-Schmidt is Used (Correctly)

```
Original Pipeline Issue:
  QR computed → But used for "fraud score" only
  Least squares solved via normal equations (not QR)

Fixed Pipeline:
  A = QR (Gram-Schmidt orthogonalization)
    ↓
  Features orthogonalized (independent)
    ↓
  Least Squares: x = R⁻¹Q^T b (numerically stable)
    ↓
  Predictions: fraud_score = A · x
```

## Advantages of This Approach

1. **Interpretability**: All steps are pure linear algebra
2. **Numerical Stability**: QR used in least squares avoids (ATA)² condition number blowup
3. **Transparency**: Easy to explain to stakeholders
4. **Educational Value**: Demonstrates multiple LA concepts
5. **Reproducibility**: No random seeds, deterministic pipeline

## Limitations

- **Linear assumption**: Fraud may have nonlinear patterns
- **No train/test split**: Evaluates on training data
- **Binary classification**: Threshold-based, not probabilistic model
- **Class imbalance**: Fraud rate only ~1.51%

## Contact & Attribution

**Contributors (LAA Project)**:
1. Person 1: Data Loading
2. Person 2: Matrix Operations
3. Person 3: Gram-Schmidt & Least Squares
4. Person 4: Eigenanalysis & Deployment

