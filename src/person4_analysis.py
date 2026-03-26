import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.patches import Ellipse
import os
from matrix import A_matrix, b_vector, A

# Load data from Person 3
base_dir = os.path.dirname(os.path.abspath(__file__))
coefficients = np.load(os.path.join(base_dir, "..", "data", "coefficients.npy"))
predictions = np.load(os.path.join(base_dir, "..", "data", "predictions.npy"))
Q = np.load(os.path.join(base_dir, "..", "data", "Q_orthogonal.npy"))
R = np.load(os.path.join(base_dir, "..", "data", "R_matrix.npy"))


def compute_eigenanalysis(A_matrix):
    """
    STEP 9a: Pattern Discovery via Eigenanalues & Eigenvectors
    
    Compute covariance matrix and find eigenvalues/eigenvectors.
    Eigenvalues indicate variance in each principal direction.
    Eigenvectors represent fraud patterns.
    """
    print(f"\n[STEP 9a] Eigenvalue Decomposition for Pattern Discovery...")
    print(f"-> Computing covariance matrix from feature matrix")
    
    # Standardize the matrix (zero mean, unit variance)
    A_standardized = (A_matrix - np.mean(A_matrix, axis=0)) / np.std(A_matrix, axis=0)
    
    # Compute covariance matrix
    cov_matrix = np.cov(A_standardized.T)
    
    print(f"-> Covariance Matrix Shape: {cov_matrix.shape}")
    
    # Compute eigenvalues and eigenvectors
    eigenvalues, eigenvectors = np.linalg.eig(cov_matrix)
    
    # Sort by eigenvalue magnitude (descending)
    idx = eigenvalues.argsort()[::-1]
    eigenvalues = eigenvalues[idx]
    eigenvectors = eigenvectors[:, idx]
    
    print(f"\n✓ Eigenvalues computed: {len(eigenvalues)} values")
    print(f"\n-> Top 5 Eigenvalues (descending order):")
    for i, ev in enumerate(eigenvalues[:5], 1):
        explained_var = ev / np.sum(eigenvalues) * 100
        print(f"   {i}. λ{i} = {ev:.6f} (explains {explained_var:.2f}% variance)")
    
    # Total variance explained
    total_var = np.sum(eigenvalues)
    cumsum_var = np.cumsum(eigenvalues) / total_var * 100
    
    print(f"\n-> Cumulative Variance Explained:")
    for i in [1, 2, 3, 5, 10]:
        if i <= len(eigenvalues):
            print(f"   First {i} principal components: {cumsum_var[i-1]:.2f}%")
    
    # Top eigenvectors as fraud patterns
    print(f"\n-> Top 3 Fraud Patterns (Eigenvectors):")
    feature_names = A.columns.tolist()
    
    for pc in range(min(3, len(eigenvectors))):
        print(f"\n   Principal Component {pc+1} (λ = {eigenvalues[pc]:.6f}):")
        pattern = eigenvectors[:, pc]
        
        # Get top contributing features
        feature_contrib = list(zip(feature_names, pattern, np.abs(pattern)))
        feature_contrib.sort(key=lambda x: x[2], reverse=True)
        
        for feat, val, abs_val in feature_contrib[:3]:
            direction = "+" if val > 0 else "-"
            print(f"      {direction} {feat}: {abs_val:.4f}")
    
    return eigenvalues, eigenvectors, A_standardized, cov_matrix


def detect_fraud_patterns(A_matrix, b_vector, coefficients, eigenvalues, eigenvectors):
    """
    STEP 9b: Pattern Detection - Identify Fraud Clusters
    
    Uses eigenanalysis and clustering to identify distinct fraud patterns.
    Projects data onto principal components and identifies clusters.
    """
    print(f"\n[STEP 9b] Fraud Pattern Detection & Clustering...")
    
    # Project onto top 3 principal components
    A_standardized = (A_matrix - np.mean(A_matrix, axis=0)) / np.std(A_matrix, axis=0)
    
    n_components = 3
    top_eigenvectors = eigenvectors[:, :n_components]
    projections = np.dot(A_standardized, top_eigenvectors)
    
    print(f"-> Projecting data onto {n_components} principal components")
    
    # Separate fraudulent and legitimate transactions
    fraud_mask = b_vector == 1
    legit_mask = b_vector == 0
    
    fraud_proj = projections[fraud_mask]
    legit_proj = projections[legit_mask]
    fraud_preds = predictions[fraud_mask]
    legit_preds = predictions[legit_mask]
    
    print(f"\n-> Transaction Distribution:")
    print(f"   - Legitimate: {np.sum(legit_mask)} transactions")
    print(f"   - Fraudulent: {np.sum(fraud_mask)} transactions")
    print(f"   - Fraud Rate: {np.sum(fraud_mask)/len(b_vector)*100:.2f}%")
    
    # Calculate statistics
    print(f"\n-> Fraud Space Analysis:")
    print(f"   Legitimate Transactions:")
    print(f"   - Mean prediction: {np.mean(legit_preds):.6f}")
    print(f"   - Std deviation: {np.std(legit_preds):.6f}")
    print(f"   - Min/Max: {np.min(legit_preds):.6f} / {np.max(legit_preds):.6f}")
    
    print(f"\n   Fraudulent Transactions:")
    print(f"   - Mean prediction: {np.mean(fraud_preds):.6f}")
    print(f"   - Std deviation: {np.std(fraud_preds):.6f}")
    print(f"   - Min/Max: {np.min(fraud_preds):.6f} / {np.max(fraud_preds):.6f}")
    
    # Detect fraud clusters based on predictions
    threshold = np.percentile(predictions, 75)  # Top 25%
    suspicious_transactions = predictions > threshold
    
    print(f"\n-> Fraud Detection Threshold Analysis:")
    print(f"   - Percentile threshold (75%): {threshold:.6f}")
    print(f"   - Suspicious transactions (>threshold): {np.sum(suspicious_transactions)}")
    
    # Confusion matrix elements
    true_positives = np.sum(fraud_mask & suspicious_transactions)
    false_positives = np.sum(legit_mask & suspicious_transactions)
    true_negatives = np.sum(legit_mask & ~suspicious_transactions)
    false_negatives = np.sum(fraud_mask & ~suspicious_transactions)
    
    print(f"\n-> Predicted Fraud Pattern Detection:")
    print(f"   - True Positives (caught fraud): {true_positives}")
    print(f"   - False Positives (false alarms): {false_positives}")
    print(f"   - True Negatives (correct legitimate): {true_negatives}")
    print(f"   - False Negatives (missed fraud): {false_negatives}")
    
    if true_positives + false_negatives > 0:
        sensitivity = true_positives / (true_positives + false_negatives)
        print(f"   - Sensitivity (catch rate): {sensitivity*100:.2f}%")
    
    if true_positives + false_positives > 0:
        precision = true_positives / (true_positives + false_positives)
        print(f"   - Precision: {precision*100:.2f}%")
    
    return projections, fraud_mask, suspicious_transactions


def final_fraud_predictions(A_matrix, b_vector, coefficients, predictions):
    """
    STEP 10: Final Fraud Prediction & Classification
    
    Makes final fraud/not-fraud predictions using least squares coefficients.
    Provides fraud probability scores and confidence levels.
    """
    print(f"\n[STEP 10] Final Fraud Predictions & Classification...")
    
    # Normalize predictions to [0, 1]
    pred_min = np.min(predictions)
    pred_max = np.max(predictions)
    fraud_probabilities = (predictions - pred_min) / (pred_max - pred_min)
    
    # Classification: threshold at 0.5
    fraud_predictions = (fraud_probabilities > 0.5).astype(int)
    
    # Calculate classification metrics
    accuracy = np.mean(fraud_predictions == b_vector) * 100
    
    print(f"\n-> Final Prediction Statistics:")
    print(f"   - Probability Range: [{pred_min:.6f}, {pred_max:.6f}]")
    print(f"   - Average Fraud Probability: {np.mean(fraud_probabilities):.6f}")
    print(f"   - Median Fraud Probability: {np.median(fraud_probabilities):.6f}")
    print(f"   - Std Deviation: {np.std(fraud_probabilities):.6f}")
    
    print(f"\n-> Classification Performance:")
    print(f"   - Overall Accuracy: {accuracy:.2f}%")
    print(f"   - Predicted Frauds: {np.sum(fraud_predictions)}")
    print(f"   - Predicted Legitimate: {np.sum(fraud_predictions == 0)}")
    
    # Detailed predictions on sample transactions
    print(f"\n-> Sample Predictions (10 random transactions):")
    sample_indices = np.random.choice(len(A_matrix), 10, replace=False)
    
    for idx in sorted(sample_indices)[:10]:
        actual = "FRAUD" if b_vector[idx] == 1 else "LEGITIMATE"
        predicted = "FRAUD" if fraud_predictions[idx] == 1 else "LEGITIMATE"
        prob = fraud_probabilities[idx]
        match = "✓" if fraud_predictions[idx] == b_vector[idx] else "✗"
        
        print(f"   Transaction {idx:5d}: {match} | Actual: {actual:12s} | "
              f"Predicted: {predicted:12s} | Prob: {prob:.4f}")
    
    return fraud_probabilities, fraud_predictions


def create_visualizations(A_matrix, b_vector, predictions, fraud_probabilities, 
                          fraud_predictions, projections, fraud_mask, suspicious_transactions):
    """
    Create comprehensive visualizations of fraud detection results.
    """
    print(f"\n[VISUALIZATION] Creating plots...")
    
    fig = plt.figure(figsize=(18, 12))
    
    # 1. Fraud Probability Distribution
    ax1 = plt.subplot(2, 3, 1)
    ax1.hist(fraud_probabilities[~fraud_mask], bins=50, alpha=0.7, label='Legitimate', color='green')
    ax1.hist(fraud_probabilities[fraud_mask], bins=50, alpha=0.7, label='Fraudulent', color='red')
    ax1.axvline(x=0.5, color='black', linestyle='--', linewidth=2, label='Decision Threshold')
    ax1.set_xlabel('Fraud Probability', fontsize=10)
    ax1.set_ylabel('Frequency', fontsize=10)
    ax1.set_title('Fraud Probability Distribution', fontsize=12, fontweight='bold')
    ax1.legend()
    ax1.grid(alpha=0.3)
    
    # 2. Confusion Matrix Heatmap
    ax2 = plt.subplot(2, 3, 2)
    TP = np.sum(fraud_mask & suspicious_transactions)
    FP = np.sum(~fraud_mask & suspicious_transactions)
    TN = np.sum(~fraud_mask & ~suspicious_transactions)
    FN = np.sum(fraud_mask & ~suspicious_transactions)
    
    conf_matrix = np.array([[TN, FP], [FN, TP]])
    im = ax2.imshow(conf_matrix, cmap='Blues', aspect='auto')
    ax2.set_xticks([0, 1])
    ax2.set_yticks([0, 1])
    ax2.set_xticklabels(['Predicted Negative', 'Predicted Positive'])
    ax2.set_yticklabels(['Actual Negative', 'Actual Positive'])
    
    for i in range(2):
        for j in range(2):
            text = ax2.text(j, i, conf_matrix[i, j], ha="center", va="center", 
                           color="white" if conf_matrix[i, j] > conf_matrix.max()/2 else "black",
                           fontsize=14, fontweight='bold')
    
    ax2.set_title('Confusion Matrix', fontsize=12, fontweight='bold')
    plt.colorbar(im, ax=ax2)
    
    # 3. Principal Components Scatter Plot (PC1 vs PC2)
    ax3 = plt.subplot(2, 3, 3)
    ax3.scatter(projections[~fraud_mask, 0], projections[~fraud_mask, 1], 
               alpha=0.5, s=20, c='green', label='Legitimate')
    ax3.scatter(projections[fraud_mask, 0], projections[fraud_mask, 1], 
               alpha=0.5, s=20, c='red', label='Fraudulent')
    ax3.set_xlabel('PC1', fontsize=10)
    ax3.set_ylabel('PC2', fontsize=10)
    ax3.set_title('Pattern Space: PC1 vs PC2', fontsize=12, fontweight='bold')
    ax3.legend()
    ax3.grid(alpha=0.3)
    
    # 4. Feature Importance (Coefficients)
    ax4 = plt.subplot(2, 3, 4)
    feature_names = A.columns.tolist()
    feature_importance_idx = np.argsort(np.abs(coefficients))[-10:]
    sorted_features = [feature_names[i] for i in feature_importance_idx]
    sorted_coefs = coefficients[feature_importance_idx]
    colors = ['red' if x > 0 else 'blue' for x in sorted_coefs]
    
    ax4.barh(sorted_features, sorted_coefs, color=colors)
    ax4.set_xlabel('Coefficient Value', fontsize=10)
    ax4.set_title('Top 10 Feature Importance', fontsize=12, fontweight='bold')
    ax4.grid(alpha=0.3, axis='x')
    
    # 5. ROC-style curve (Sorted Predictions vs Actual)
    ax5 = plt.subplot(2, 3, 5)
    sorted_idx = np.argsort(fraud_probabilities)[::-1]
    cum_positives = np.cumsum(b_vector[sorted_idx])
    fraud_rate = cum_positives / np.sum(b_vector)
    sample_pct = np.arange(len(cum_positives)) / len(cum_positives) * 100
    
    ax5.plot(sample_pct, fraud_rate * 100, linewidth=2, color='darkred')
    ax5.fill_between(sample_pct, 0, fraud_rate * 100, alpha=0.3, color='red')
    ax5.set_xlabel('% of Transactions Flagged', fontsize=10)
    ax5.set_ylabel('% of Frauds Caught', fontsize=10)
    ax5.set_title('Fraud Detection Performance', fontsize=12, fontweight='bold')
    ax5.grid(alpha=0.3)
    
    # 6. Prediction Score vs Actual Label
    ax6 = plt.subplot(2, 3, 6)
    ax6.scatter(np.where(~fraud_mask)[0][::50], fraud_probabilities[~fraud_mask][::50], 
               alpha=0.5, s=20, c='green', label='Legitimate')
    ax6.scatter(np.where(fraud_mask)[0], fraud_probabilities[fraud_mask], 
               alpha=0.5, s=30, c='red', marker='x', label='Fraudulent')
    ax6.axhline(y=0.5, color='black', linestyle='--', linewidth=2, label='Decision Threshold')
    ax6.set_xlabel('Transaction Index (Sampled)', fontsize=10)
    ax6.set_ylabel('Fraud Probability', fontsize=10)
    ax6.set_title('Fraud Probability by Transaction', fontsize=12, fontweight='bold')
    ax6.legend()
    ax6.grid(alpha=0.3)
    
    plt.tight_layout()
    
    # Save figure
    output_path = os.path.join(base_dir, "..", "report", "fraud_analysis.png")
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    plt.savefig(output_path, dpi=150, bbox_inches='tight')
    print(f"✓ Visualization saved: {output_path}")
    
    plt.close()  # Close the figure without displaying


def run_analysis():
    """Main analysis pipeline for Person 4"""
    
    print("\n" + "="*80)
    print(" PERSON 4 — ADVANCED ANALYSIS: EIGENVALUES, PATTERNS, FINAL PREDICTION ")
    print("="*80)
    
    # STEP 9a: Eigenvalue Analysis
    eigenvalues, eigenvectors, A_standardized, cov_matrix = compute_eigenanalysis(A_matrix)
    
    # STEP 9b: Pattern Detection
    projections, fraud_mask, suspicious_transactions = detect_fraud_patterns(
        A_matrix, b_vector, coefficients, eigenvalues, eigenvectors
    )
    
    # STEP 10: Final Predictions
    fraud_probabilities, fraud_predictions = final_fraud_predictions(
        A_matrix, b_vector, coefficients, predictions
    )
    
    # Create visualizations
    create_visualizations(A_matrix, b_vector, predictions, fraud_probabilities,
                         fraud_predictions, projections, fraud_mask, suspicious_transactions)
    
    # Save final results
    print(f"\n[SAVING] Final analysis results...")
    output_path = os.path.join(base_dir, "..", "data", "fraud_probabilities.npy")
    np.save(output_path, fraud_probabilities)
    np.save(os.path.join(base_dir, "..", "data", "fraud_predictions.npy"), fraud_predictions)
    np.save(os.path.join(base_dir, "..", "data", "eigenvalues.npy"), eigenvalues)
    np.save(os.path.join(base_dir, "..", "data", "eigenvectors.npy"), eigenvectors)
    
    print(f"✓ Fraud probabilities saved: fraud_probabilities.npy")
    print(f"✓ Fraud predictions saved: fraud_predictions.npy")
    print(f"✓ Eigenvalues saved: eigenvalues.npy")
    print(f"✓ Eigenvectors saved: eigenvectors.npy")
    
    print("\n" + "="*80)
    print(" ✅ PERSON 4 ANALYSIS COMPLETE - CREDIT CARD FRAUD DETECTION SYSTEM READY ")
    print("="*80)
    print("\n📊 Summary of Complete Pipeline:")
    print("   ✓ PERSON 1: Data Loading & Matrix Creation")
    print("   ✓ PERSON 2: Matrix Operations (RREF, Rank, Redundancy Removal)")
    print("   ✓ PERSON 3: Gram-Schmidt, Projection, Least Squares Prediction")
    print("   ✓ PERSON 4: Eigenvalues, Pattern Detection, Final Classification")
    print("\n📁 All outputs saved to: /data/ folder")
    print("📊 Visualization saved to: /report/fraud_analysis.png")
    print("="*80 + "\n")


if __name__ == "__main__":
    run_analysis()
