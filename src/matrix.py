import pandas as pd
import numpy as np
import os

# Step 1: Load dataset 
df = pd.read_csv("data/dataset.csv")

# Step 2: Remove unnecessary column (if exists)
df = df.drop(columns=["transaction_id"], errors='ignore')

# Step 3: Separate target (fraud column)
b = df["is_fraud"]

# Step 4: Feature matrix
A = df.drop(columns=["is_fraud"])

# Step 5: Convert categorical data to numeric
A = pd.get_dummies(A)

# Step 6: Convert to NumPy arrays (FIXED)
A_matrix = A.astype(float).values
b_vector = b.values

# Step 7: Output info
print("\nFeature Matrix Shape (A):", A_matrix.shape)
print("Target Vector Shape (b):", b_vector.shape)

print("\nFirst 5 rows of A:")
print(A_matrix[:5])

print("\nFirst 5 values of b:")
print(b_vector[:5])

# Step 8: Compute rank of matrix
rank = np.linalg.matrix_rank(A_matrix)

print("\nRank of matrix A:", rank)

# Step 9: Number of features (columns)
num_features = A_matrix.shape[1]

print("Number of features:", num_features)

# Step 10: Redundancy check
if rank < num_features:
    print("\nSome features are redundant (linearly dependent).")
else:
    print("\nAll features are independent.")