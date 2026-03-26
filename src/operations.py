import numpy as np
import sympy
import pandas as pd
import os
from matrix import A_matrix, b_vector, A

def run_analysis():
    print("\n" + "="*60)
    print(" CREDIT CARD FRAUD DETECTION: LINEAR ALGEBRA PIPELINE ")
    print("="*60)

    # --- STEPS 1 & 2: Data Representation ---
    print(f"\n[PHASE 1] Initializing Data Matrix...")
    print(f"-> Feature Matrix (A): {A_matrix.shape[0]} transactions, {A_matrix.shape[1]} features")
    print(f"-> Target Vector (b): {len(b_vector)} fraud labels")

    # --- STEP 3: Matrix Simplification ---
    print(f"\n[PHASE 2] Simplifying Matrix (Gaussian Elimination)...")
    
    # Convert to SymPy for exact RREF calculation
    A_sympy = sympy.Matrix(A_matrix)
    rref_matrix, pivot_indices = A_sympy.rref()
    
    print("-> RREF Calculation Complete.")

    # --- STEP 4: Structure of Space ---
    print(f"\n[PHASE 3] Analyzing Vector Space...")
    rank = len(pivot_indices)
    num_features = A_matrix.shape[1]
    
    print(f"-> Rank of Matrix: {rank}")
    
    if rank == num_features:
        print("-> Result: Full Rank (No linear redundancy found).")
    else:
        print(f"-> Result: {num_features - rank} redundant dimensions identified.")

    # --- STEP 5: Redundancy Removal & Basis Selection ---
    print(f"\n[PHASE 4] Selecting Basis Vectors...")
    all_features = A.columns.tolist()
    basis_set = [all_features[i] for i in pivot_indices]
    
    print("-> Important Fraud Indicators (Independent Basis):")
    for i, feature in enumerate(basis_set, 1):
        print(f"   {i}. {feature}")

    # Create the final cleaned matrix for the next teammate (Person 3)
    cleaned_A = A_matrix[:, pivot_indices]
    
    # Save the results using absolute path
    base_dir = os.path.dirname(os.path.abspath(__file__))
    output_path = os.path.join(base_dir, "..", "data", "cleaned_matrix.npy")
    np.save(output_path, cleaned_A)
    
    print(f"\n[SUCCESS] Cleaned Matrix {cleaned_A.shape} saved to /data/ folder.")
    print("="*60 + "\n")

if __name__ == "__main__":
    run_analysis()