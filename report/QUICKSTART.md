# Quick Setup Guide

## 1️⃣ Install Dependencies (1 minute)
```bash
cd ~/Documents/LAA_CREDIT_CARD/CREDIT_CARD_FRAUD_DETECTION
pip install -r requirements.txt
```

## 2️⃣ Run Notebooks Sequentially (20-30 minutes)
```bash
cd notebooks/
jupyter notebook
```

**Important**: Run each notebook in order and execute ALL cells:
1. **Person1_Data_and_Matrix.ipynb**
   - Loads dataset
   - Creates feature matrix A and target vector b
   - Saves to `../data/`

2. **Person2_Matrix_Operations.ipynb**
   - Computes rank and RREF
   - Identifies independent features
   - Creates cleaned matrix
   - Saves to `../data/`

3. **Person3_Gram_Schmidt_and_Prediction.ipynb** ⭐ **KEY NOTEBOOK**
   - QR decomposition (Gram-Schmidt)
   - Least squares via QR ← **THIS IS THE FIX**
   - Generates predictions
   - Saves Q, R, coefficients

4. **Person4_Eigenanalysis_and_Final_Predictions.ipynb**
   - Eigenvalue decomposition
   - Pattern detection
   - Model pickle export
   - **GENERATES** `models/fraud_detection_model.pkl`

✅ **Check**: After Person 4, verify `models/fraud_detection_model.pkl` exists

## 3️⃣ Start Web Frontend (2 minutes)
```bash
cd frontend/
python app.py
```

Open browser: **http://localhost:5000**

### Frontend Tabs:

**Tab 1: Live Predictor**
- Enter transaction details
- Get fraud probability
- See contributing features

**Tab 2: Math Explainer**
- View model equations
- Check metrics
- See top features

**Tab 3: Analysis Charts**
- Visualizations (expandable)

## 📊 Expected Output Flow

```
INPUT: Transaction details
  ↓
Person1: Load & prepare
  ↓
Person2: Clean & reduce
  ↓
Person3: QR + Least Squares
  ↓
Person4: Eigenanalysis + Model Export
  ↓
Frontend: Load model + Predict
  ↓
OUTPUT: Fraud probability (0-100%) with top features
```

## 🔧 Troubleshooting

**Issue**: "Model not found" when starting frontend
- **Solution**: Ensure all 4 notebooks were run successfully
- Check: `models/fraud_detection_model.pkl` exists
- Check: `models/` folder is at project root

**Issue**: Matrix shape mismatch errors in notebooks
- **Solution**: Run notebooks sequentially in order (1→2→3→4)
- Don't skip any cells
- Wait for each to complete before starting next

**Issue**: Port 5000 already in use
- **Solution**: Kill process: `lsof -i :5000` then `kill -9 <PID>`
- Or change port in `app.py`: `app.run(..., port=5001)`

## 📁 What Gets Created

After running all notebooks:
```
data/
  ├── A_matrix.npy              ← Person 1 output
  ├── b_vector.npy              ← Person 1 output
  ├── A_cleaned.npy             ← Person 2 output
  ├── Q_orthogonal.npy          ← Person 3 output
  ├── R_matrix.npy              ← Person 3 output
  ├── coefficients.npy          ← Person 3 output
  ├── predictions.npy           ← Person 3 output
  └── ... (other matrices)

models/
  └── fraud_detection_model.pkl ← Person 4 output (REQUIRED for frontend)
```

## ⚙️ Key Improvement (Person 3 Notebook)

**What Changed:**
```python
# OLD (Original project):
x = (A.T @ A)^{-1} @ A.T @ b  # Normal equations (unstable)

# NEW (This implementation):
Q, R = qr(A)                   # Gram-Schmidt
x = solve(R, Q.T @ b)          # QR-based (stable) ✓
```

This makes Gram-Schmidt orthogonalization actually meaningful!

## 🎯 Common Questions

**Q: Can I skip any notebook?**
A: No, they must run in order 1→2→3→4

**Q: How long do notebooks take?**
A: ~2-3 minutes total (Person 3 has SymPy RREF which is slow)

**Q: Can I modify features in the frontend?**
A: The 8 features match the trained model. Changing input fields requires retraining

**Q: Is the model trained on the entire dataset?**
A: Yes (no train/test split) - this is educational not production

**Q: Can I add new visualizations?**
A: Yes! Use `frontend/static/` to add charts (plotly recommended)

## 📚 Documentation Files

- `README_NOTEBOOKS.md` - Detailed technical documentation
- `IMPLEMENTATION_SUMMARY.md` - What was built and why
- `QUICKSTART.md` - This file

---

**Ready to go!** 🚀

Start with: `cd notebooks && jupyter notebook`
