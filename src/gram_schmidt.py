import numpy as np
import pandas as pd
import os
from matrix import A_matrix, b_vector, A

def gram_schmidt_orthogonalization(A_matrix):
    """
    STEP 6: Gram-Schmidt Orthogonalization via QR Decomposition
    Uses NumPy's optimized QR decomposition (Gram-Schmidt variant).
    
    Purpose: Create orthogonal basis, make features independent
    Example: Amount and transaction frequency correlation → separated
    
    Returns: Q (orthogonal matrix), R (upper triangular matrix)
    A = Q * R where Q is orthogonal and R is upper triangular
    """
    # Use NumPy's QR decomposition (optimized Gram-Schmidt)
    Q, R = np.linalg.qr(A_matrix, mode='reduced')
    
    return Q, R


def projection_onto_fraud_space(Q, transactions_data, new_transaction_idx):
    """
    STEP 7: Projection onto Fraud Space
    Measures how close a transaction is to the fraud pattern.
    
    Meaning: "How close is this transaction to fraud behavior?"
    Uses the orthogonal basis from Gram-Schmidt decomposition.
    """
    # Get the orthogonal coefficients from the QR decomposition
    # Reconstruct which shows the "magnitude" in orthogonal space
    transaction_projection = Q[new_transaction_idx, :]
    
    # Fraud score: magnitude indicates deviation from fraud space
    fraud_score = np.linalg.norm(transaction_projection)
    
    return fraud_score


def least_squares_prediction(A_matrix, b_vector):
    """
    STEP 8: Prediction using Least Squares
    Solves: x = (A^T A)^{-1} A^T b
    
    Purpose: Predict fraud probability and missing values
    Formula: x = (A^T A)^{-1} A^T b
    
    Returns: Coefficient vector for optimal fraud prediction model
    """
    # Calculate A^T A (Gram matrix)
    ATA = np.dot(A_matrix.T, A_matrix)
    
    # Calculate A^T b
    ATb = np.dot(A_matrix.T, b_vector)
    
    # Solve: x = (A^T A)^{-1} A^T b
    try:
        x = np.linalg.solve(ATA, ATb)
    except np.linalg.LinAlgError:
        # If singular, use pseudoinverse
        x = np.dot(np.linalg.pinv(ATA), ATb)
    
    return x


def predict_fraud_probability(transaction, coefficients):
    """
    Predict fraud probability for a single transaction using least squares coefficients.
    
    Prediction = transaction · coefficients
    Formula: probability = transaction · x, where x from least squares solution
    Clipped to [0, 1] for probability interpretation
    """
    prediction = np.dot(transaction, coefficients)
    # Clip to [0, 1] for probability
    probability = max(0, min(1, prediction))
    return probability


def run_analysis():
    """Main analysis pipeline for Person 3: Gram-Schmidt, Projection, Least Squares"""
    
    print("\n" + "="*70)
    print(" PERSON 3 — CORE MATH: GRAM-SCHMIDT, PROJECTION, LEAST SQUARES ")
    print("="*70)
    
    # --- STEP 6: Gram-Schmidt Orthogonalization via QR Decomposition ---
    print(f"\n[STEP 6] Orthogonalization (Gram-Schmidt QR Decomposition)...")
    print(f"-> Input Matrix Shape: {A_matrix.shape} (10,000 transactions × 12 features)")
    print(f"-> Purpose: Create orthogonal basis, separate correlated features")
    
    Q, R = gram_schmidt_orthogonalization(A_matrix)
    
    print(f"✓ Q matrix (orthogonal transactions): {Q.shape}")
    print(f"✓ R matrix (feature transformation): {R.shape}")
    
    # Verify orthogonality
    orthogonality_check = np.dot(Q.T, Q)
    is_orthogonal = np.allclose(orthogonality_check, np.eye(Q.shape[1]), atol=1e-8)
    cond_number = np.linalg.cond(A_matrix)
    
    print(f"✓ Orthogonality verified: {is_orthogonal}")
    print(f"✓ Condition number of A: {cond_number:.2f} (lower = more stable)")
    print(f"-> Interpretation: Correlated features separated into orthogonal basis")
    
    # --- STEP 7: Projection onto Fraud Space ---
    print(f"\n[STEP 7] Projection onto Fraud Space...")
    print(f"-> Meaning: 'How close is this transaction to fraud behavior?'")
    print(f"-> Projects transactions onto orthogonal basis via QR decomposition")
    
    # Test with sample transactions
    test_indices = [0, 100, 500]  # Sample transactions
    
    print(f"\n-> Analyzing {len(test_indices)} sample transactions:")
    fraud_scores_list = []
    
    for idx in test_indices:
        fraud_score = projection_onto_fraud_space(Q, A_matrix, idx)
        actual_label = b_vector[idx]
        
        fraud_scores_list.append(fraud_score)
        
        label_str = "FRAUD" if actual_label == 1 else "LEGITIMATE"
        print(f"\n   Transaction {idx}:")
        print(f"   - Actual Label: {label_str}")
        print(f"   - Fraud Score (projection magnitude): {fraud_score:.4f}")
    
    avg_fraud_score = np.mean(fraud_scores_list)
    print(f"\n   Average Fraud Score: {avg_fraud_score:.4f}")
    
    # --- STEP 8: Least Squares Prediction ---
    print(f"\n[STEP 8] Least Squares Prediction Model...")
    print(f"-> Formula: x = (A^T A)^{{-1}} A^T b")
    print(f"-> Purpose: Find optimal coefficients to predict fraud probability")
    
    # Calculate least squares solution
    coefficients = least_squares_prediction(A_matrix, b_vector)
    
    print(f"\n✓ Optimal coefficients calculated ({len(coefficients)} features):")
    feature_names = A.columns.tolist()
    
    # Show top coefficients
    coeff_importance = list(zip(feature_names, coefficients, np.abs(coefficients)))
    coeff_importance.sort(key=lambda x: x[2], reverse=True)
    
    print(f"\n-> Top 5 Important Fraud Indicators:")
    for i, (feature, coef, abs_coef) in enumerate(coeff_importance[:5], 1):
        direction = "↑ increases" if coef > 0 else "↓ decreases"
        print(f"   {i}. {feature}: {coef:.6f} ({direction} fraud likelihood)")
    
    # Make predictions on entire dataset
    predictions = np.dot(A_matrix, coefficients)
    
    # Calculate model performance
    residuals = predictions - b_vector
    mse = np.mean(residuals**2)
    rmse = np.sqrt(mse)
    r_squared = 1 - (np.sum(residuals**2) / np.sum((b_vector - np.mean(b_vector))**2))
    
    print(f"\n-> Model Performance Metrics:")
    print(f"   - Mean Squared Error (MSE): {mse:.6f}")
    print(f"   - Root Mean Squared Error (RMSE): {rmse:.6f}")
    print(f"   - R² Score: {r_squared:.6f}")
    
    # --- Predictions on Test Transactions ---
    print(f"\n[PREDICTIONS] Testing on {len(test_indices)} sample transactions:")
    
    correct_predictions = 0
    
    for idx in test_indices:
        actual = b_vector[idx]
        predicted_prob = predict_fraud_probability(A_matrix[idx], coefficients)
        predicted_label = 1 if predicted_prob > 0.5 else 0
        is_correct = "✓" if predicted_label == actual else "✗"
        
        actual_str = "FRAUD" if actual == 1 else "LEGITIMATE"
        pred_str = "FRAUD" if predicted_label == 1 else "LEGITIMATE"
        
        print(f"\n   Transaction {idx}: {is_correct}")
        print(f"   - Actual: {actual_str}")
        print(f"   - Predicted: {pred_str}")
        print(f"   - Fraud Probability: {predicted_prob:.4f}")
        
        if predicted_label == actual:
            correct_predictions += 1
    
    accuracy = correct_predictions / len(test_indices) * 100
    print(f"\n   Sample Accuracy: {accuracy:.1f}%")
    
    # --- Save Results ---
    print(f"\n[SAVING] Orthogonal basis, R matrix, and prediction coefficients...")
    base_dir = os.path.dirname(os.path.abspath(__file__))
    
    np.save(os.path.join(base_dir, "..", "data", "Q_orthogonal.npy"), Q)
    np.save(os.path.join(base_dir, "..", "data", "R_matrix.npy"), R)
    np.save(os.path.join(base_dir, "..", "data", "coefficients.npy"), coefficients)
    np.save(os.path.join(base_dir, "..", "data", "predictions.npy"), predictions)
    
    print(f"✓ Q matrix saved: Q_orthogonal.npy (Orthogonal basis)")
    print(f"✓ R matrix saved: R_matrix.npy (Feature transformation)")
    print(f"✓ Coefficients saved: coefficients.npy (Least squares solution)")
    print(f"✓ Predictions saved: predictions.npy (Model predictions)")
    
    print("\n" + "="*70)
    print(" ✅ PERSON 3 ANALYSIS COMPLETE")
    print("="*70)
    print("\n📊 Summary:")
    print(f"   - Gram-Schmidt Orthogonalization: ✓ Complete")
    print(f"   - Fraud Space Projection: ✓ Complete")
    print(f"   - Least Squares Prediction: ✓ Complete")
    print(f"   - Model Accuracy (sample): {accuracy:.1f}%")
    print("="*70 + "\n")
    
    return Q, R, coefficients, predictions


if __name__ == "__main__":
    run_analysis()
