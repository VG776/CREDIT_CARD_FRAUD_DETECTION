## 🎯 Project Structure at a Glance

```
CREDIT_CARD_FRAUD_DETECTION/
│
├── 📊 data/                          (Intermediate matrices & original dataset)
│   ├── dataset.csv                   Original 10,000 transactions
│   ├── A_matrix.npy                  Features after one-hot encoding (10000×12)
│   ├── b_vector.npy                  Target variable (is_fraud)
│   ├── A_cleaned.npy                 Independent features only (10000×8)
│   ├── Q_orthogonal.npy              Orthonormal basis from QR
│   ├── R_matrix.npy                  Upper triangular from QR
│   ├── coefficients.npy              Learned weights (final predictions based on this)
│   ├── predictions.npy               Raw fraud scores
│   ├── fraud_probabilities.npy       Normalized [0,1]
│   └── fraud_predictions.npy         Binary predictions
│
├── 📓 notebooks/                     (4 Jupyter Notebooks - Run in order!)
│   ├── Person1_Data_and_Matrix.ipynb
│   │   ├─→ Load dataset → Create matrix A, vector b
│   │   └─→ Output: A_matrix.npy, b_vector.npy
│   │
│   ├── Person2_Matrix_Operations.ipynb
│   │   ├─→ Compute rank (8 independent features out of 12)
│   │   ├─→ RREF computation for basis selection
│   │   └─→ Output: A_cleaned.npy (10000×8)
│   │
│   ├── Person3_Gram_Schmidt_and_Prediction.ipynb ⭐ KEY
│   │   ├─→ QR Decomposition (Gram-Schmidt)
│   │   ├─→ Least Squares via QR: x = R^{-1} Q^T b
│   │   ├─→ Generate predictions
│   │   └─→ Output: coefficients.npy, Q, R, predictions
│   │
│   └── Person4_Eigenanalysis_and_Final_Predictions.ipynb
│       ├─→ Eigenvalues & Eigenvectors
│       ├─→ Fraud pattern detection
│       ├─→ Model metrics
│       └─→ Output: fraud_detection_model.pkl ✓
│
├── 🎯 models/                        (Trained model for deployment)
│   └── fraud_detection_model.pkl     Contains: coefficients, features, metrics, eigenvalues
│
├── 🌐 frontend/                      (Flask web application)
│   ├── app.py                        Flask backend (loads model, makes predictions)
│   ├── templates/
│   │   └── index.html                Web UI (3 tabs: Predictor, Explainer, Charts)
│   └── static/
│       ├── style.css                 Dark theme styling
│       └── script.js                 AJAX interactivity
│
├── 📖 Documentation
│   ├── README_NOTEBOOKS.md           Technical details of pipelines
│   ├── IMPLEMENTATION_SUMMARY.md     What was built and why
│   ├── QUICKSTART.md                 Setup & run instructions
│   └── PROJECT_STRUCTURE.md          This file
│
├── requirements.txt                  Python dependencies
├── quickstart.py                     Helper script (optional)
└── src/                              Original Python scripts (reference only)

```

## 🔄 Data Flow Pipeline

```
┌─────────────────────────────────────────────────────────────────┐
│ Step 1: PERSON 1 - Data & Matrix Preparation                   │
├─────────────────────────────────────────────────────────────────┤
│  CSV Dataset                                                    │
│  10,000 rows × 10 features                                     │
│         ↓                                                       │
│  Extract: A_features (10000×12 after encoding)                 │
│           b_target (10000,)                                    │
│         ↓                                                       │
│  SAVES: A_matrix.npy, b_vector.npy                             │
└─────────────────────────────────────────────────────────────────┘
                         ↓
┌─────────────────────────────────────────────────────────────────┐
│ Step 2: PERSON 2 - Matrix Operations & Cleanup                 │
├─────────────────────────────────────────────────────────────────┤
│  LOAD: A_matrix.npy (10000×12)                                  │
│         ↓                                                       │
│  Compute: Rank = 8 (not full rank)                             │
│           RREF to find pivot columns                           │
│           4 redundant features detected                        │
│         ↓                                                       │
│  Remove dependency → Clean matrix (10000×8)                    │
│         ↓                                                       │
│  SAVES: A_cleaned.npy                                          │
└─────────────────────────────────────────────────────────────────┘
                         ↓
┌─────────────────────────────────────────────────────────────────┐
│ Step 3: PERSON 3 - Gram-Schmidt & Least Squares (KEY!) ⭐      │
├─────────────────────────────────────────────────────────────────┤
│  LOAD: A_cleaned.npy (10000×8)                                  │
│         b_vector.npy                                           │
│         ↓                                                       │
│  ┌──────────────────────────────────────┐                      │
│  │ QR DECOMPOSITION (Gram-Schmidt)      │                      │
│  │ A = Q·R where Q^T Q = I              │                      │
│  │ Q: 10000×8 (orthonormal)             │                      │
│  │ R: 8×8 (upper triangular)            │                      │
│  └──────────────────────────────────────┘                      │
│         ↓                                                       │
│  ┌──────────────────────────────────────┐                      │
│  │ LEAST SQUARES VIA QR (NOT NORMAL EQ!)│                      │
│  │ Solve: R·x = Q^T·b                   │                      │
│  │ x = R^{-1}·Q^T·b  (STABLE!) ✓        │                      │
│  └──────────────────────────────────────┘                      │
│         ↓                                                       │
│  Get coefficients (8,)                                         │
│  Make predictions: fraud_score = A·x                           │
│         ↓                                                       │
│  SAVES: Q_orthogonal.npy, R_matrix.npy,                        │
│          coefficients.npy, predictions.npy                     │
└─────────────────────────────────────────────────────────────────┘
                         ↓
┌─────────────────────────────────────────────────────────────────┐
│ Step 4: PERSON 4 - Eigenanalysis & Model Export               │
├─────────────────────────────────────────────────────────────────┤
│  LOAD: All outputs from previous steps                          │
│         ↓                                                       │
│  Eigenvalue Decomposition:                                      │
│  - Compute covariance matrix                                    │
│  - Find eigenvalues & eigenvectors                              │
│  - Identify fraud patterns                                      │
│         ↓                                                       │
│  Performance Metrics:                                           │
│  - Accuracy, Sensitivity, Precision, F1                        │
│  - MSE, RMSE, R²                                                │
│         ↓                                                       │
│  EXPORT MODEL:                                                  │
│  ✓ fraud_detection_model.pkl                                   │
│    Contains:                                                    │
│    - coefficients                                               │
│    - basis_features                                             │
│    - eigenvalues, eigenvectors                                  │
│    - metrics                                                    │
│    - pred_min, pred_max, threshold                              │
└─────────────────────────────────────────────────────────────────┘
                         ↓
┌─────────────────────────────────────────────────────────────────┐
│ Step 5: FRONTEND - Web Interface                               │
├─────────────────────────────────────────────────────────────────┤
│  LOAD: fraud_detection_model.pkl                                │
│         ↓                                                       │
│  ┌──────────────────────────────────────┐                      │
│  │ WEB INTERFACE (Flask + HTML)         │                      │
│  │ http://localhost:5000                │                      │
│  │                                      │                      │
│  │ Tab 1: Live Predictor               │                      │
│  │ - Input 8 features                  │                      │
│  │ - Get fraud probability              │                      │
│  │ - See top contributors               │                      │
│  │                                      │                      │
│  │ Tab 2: Math Explainer               │                      │
│  │ - View equations                     │                      │
│  │ - Model metrics                      │                      │
│  │ - Feature importance                 │                      │
│  │                                      │                      │
│  │ Tab 3: Analysis Charts              │                      │
│  │ - Visualizations                     │                      │
│  └──────────────────────────────────────┘                      │
└─────────────────────────────────────────────────────────────────┘
```

## 🎓 Linear Algebra Concepts Used

| Concept | Location | Purpose |
|---------|----------|---------|
| **Vector Spaces** | All | Underlying framework |
| **Matrix Rank** | Person 2 | Find independent features |
| **RREF** | Person 2 | Identify basis vectors |
| **QR Decomposition** | Person 3 | Gram-Schmidt orthogonalization |
| **Orthonormal Basis** | Person 3 | Independent features |
| **Least Squares** | Person 3 | Optimal prediction weights |
| **Eigenvalues** | Person 4 | Pattern importance |
| **Eigenvectors** | Person 4 | Fraud pattern directions |
| **PCA** | Person 4 | Dimensionality & variance |

## 📊 Model Characteristics

- **Type**: Linear Regression (applied to classification)
- **Input Features**: 8 independent features
- **Output**: Fraud probability [0, 1]
- **Threshold**: 0.5 (configurable)
- **Training Data**: 10,000 transactions (fraud rate ~1.51%)
- **Prediction Method**: `fraud_prob = sigmoid_like((raw_score - min) / (max - min))`

## 🔑 Key Files to Understand

1. **Person3_Gram_Schmidt_and_Prediction.ipynb** ← **Start here for improvements**
   - Shows how QR decomposition is used properly
   - Demonstrates numerical stability benefits
   - Explains why this is better than normal equations

2. **app.py** ← Flask backend
   - How model is loaded
   - How predictions are made
   - How to transform user input

3. **index.html** ← Web UI structure
   - 3 tabs with different info
   - Input form layout
   - Results display

---

**This structure ensures:**
✓ Clear separation of concerns
✓ Reproducible pipeline
✓ Easy to understand flow
✓ Simple to extend/modify
✓ Deployable to production
