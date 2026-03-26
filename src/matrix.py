import pandas as pd
import numpy as np
import os

base_dir = os.path.dirname(os.path.abspath(__file__))
dataset_path = os.path.join(base_dir, "..", "data", "dataset.csv")

# STEP 1: Load the full dataset
df = pd.read_csv(dataset_path)

# STEP 2: Matrix Representation
df = df.drop(columns=["transaction_id"], errors='ignore')

# Separate target vector b and feature matrix A
b_vector = df["is_fraud"].values
A = df.drop(columns=["is_fraud"])

# Convert all categorical features to numeric dummies dynamically
A = pd.get_dummies(A)

# Convert the entire dataset to a NumPy matrix
A_matrix = A.astype(float).values

print("--- Person 1: Data Loaded ---")
print(f"Full Matrix A Shape: {A_matrix.shape}") 
print(f"Full Target Vector b Shape: {b_vector.shape}")