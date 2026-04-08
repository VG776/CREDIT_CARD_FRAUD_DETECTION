#!/usr/bin/env python3
"""
LAA Fraud Detection - Quick Start Script
========================================

This script provides a simple way to run the entire LAA pipeline without manual notebook execution.

Usage:
    python quickstart.py
"""

import os
import sys
import subprocess
import json

def print_header(text):
    print("\n" + "="*70)
    print(f"  {text}")
    print("="*70 + "\n")

def main():
    print_header("Linear Algebra-Based Fraud Detection System")
    
    # Check if we're in the right directory
    if not os.path.exists('data') or not os.path.exists('notebooks'):
        print("❌ Error: Please run this from the project root directory")
        sys.exit(1)
    
    print("✓ Project structure verified")
    print("\nAvailable options:")
    print("  1. Run all notebooks sequentially")
    print("  2. Start Flask frontend (requires trained model)")
    print("  3. Check model status")
    print("  4. View model metrics")
    print("\nEnter choice (1-4) or 'q' to quit: ", end='')
    
    choice = input().strip().lower()
    
    if choice == '1':
        run_notebooks()
    elif choice == '2':
        start_frontend()
    elif choice == '3':
        check_model()
    elif choice == '4':
        view_metrics()
    elif choice == 'q':
        print("\nGoodbye!")
    else:
        print("\n❌ Invalid choice")

def run_notebooks():
    print_header("Running Notebooks")
    
    notebooks = [
        'notebooks/Person1_Data_and_Matrix.ipynb',
        'notebooks/Person2_Matrix_Operations.ipynb',
        'notebooks/Person3_Gram_Schmidt_and_Prediction.ipynb',
        'notebooks/Person4_Eigenanalysis_and_Final_Predictions.ipynb'
    ]
    
    print("To run notebooks:")
    print("  jupyter notebook\n")
    print("Then open each notebook and run all cells in order:\n")
    for i, nb in enumerate(notebooks, 1):
        person = nb.split['Person'][1].split('_')[0]
        print(f"  {i}. {nb}")
    
    print("\nOr use nbconvert:")
    for nb in notebooks:
        print(f"  jupyter nbconvert --to notebook --execute {nb}")

def start_frontend():
    print_header("Starting Flask Frontend")
    
    if not os.path.exists('models/fraud_detection_model.pkl'):
        print("❌ Model not found. Please run all notebooks first.")
        print("   Run: python quickstart.py → Option 1")
        return
    
    print("Starting Flask app...")
    print("Visit: http://localhost:5000\n")
    
    os.chdir('frontend')
    try:
        subprocess.run([sys.executable, 'app.py'])
    except KeyboardInterrupt:
        print("\n\nFrontend stopped")
    finally:
        os.chdir('..')

def check_model():
    print_header("Model Status Check")
    
    model_path = 'models/fraud_detection_model.pkl'
    
    if os.path.exists(model_path):
        print(f"✓ Model file found: {model_path}")
        print(f"  Size: {os.path.getsize(model_path) / 1024:.1f} KB")
        print(f"  Last modified: (check file date)")
    else:
        print(f"❌ Model not found at {model_path}")
        print("   Run notebooks first to generate model")
    
    # Check intermediate matrices
    print("\nIntermediate matrices:")
    files = [
        'A_matrix.npy',
        'b_vector.npy',
        'A_cleaned.npy',
        'Q_orthogonal.npy',
        'R_matrix.npy',
        'coefficients.npy',
        'predictions.npy'
    ]
    
    for f in files:
        path = os.path.join('data', f)
        status = "✓" if os.path.exists(path) else "✗"
        print(f"  {status} {f}")

def view_metrics():
    print_header("Model Metrics")
    
    model_path = 'models/fraud_detection_model.pkl'
    
    if not os.path.exists(model_path):
        print("❌ Model not found. Run notebooks first.")
        return
    
    import pickle
    with open(model_path, 'rb') as f:
        model = pickle.load(f)
    
    print("Performance Metrics:")
    metrics = model.get('metrics', {})
    for key, value in metrics.items():
        if isinstance(value, float):
            print(f"  {key}: {value:.4f}")
        else:
            print(f"  {key}: {value}")
    
    print("\nModel Components:")
    print(f"  Features: {len(model['basis_features'])}")
    print(f"  Coefficients: {len(model['coefficients'])}")
    print(f"  Threshold: {model['threshold']}")
    print(f"\nTop Features:")
    for feat, coef in zip(model['basis_features'][:5], model['coefficients'][:5]):
        print(f"  {feat}: {coef:.6f}")

if __name__ == '__main__':
    try:
        main()
    except KeyboardInterrupt:
        print("\n\nInterrupted by user")
        sys.exit(1)
