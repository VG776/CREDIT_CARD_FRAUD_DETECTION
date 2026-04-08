#!/usr/bin/env python3
"""
LAA Credit Card Fraud Detection - Flask Frontend
Uses ONLY pickle model for predictions
"""

from flask import Flask, render_template, request, jsonify
import pickle
import numpy as np
import os
import sys

# ============================================================================
# CONFIGURATION
# ============================================================================
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
APP_DIR = os.path.dirname(os.path.abspath(__file__))

MODEL_PATH = os.path.join(BASE_DIR, 'models', 'fraud_detection_model.pkl')

print(f"\n{'='*70}")
print(f" FRAUD DETECTION FRONTEND - STARTUP")
print(f"{'='*70}")
print(f"Base dir: {BASE_DIR}")
print(f"App dir: {APP_DIR}")
print(f"Model path: {MODEL_PATH}")
print(f"Model exists: {os.path.exists(MODEL_PATH)}")

# ============================================================================
# LOAD MODEL
# ============================================================================
if not os.path.exists(MODEL_PATH):
    print(f"ERROR: Model not found at {MODEL_PATH}")
    sys.exit(1)

with open(MODEL_PATH, 'rb') as f:
    model = pickle.load(f)

COEFFICIENTS = model['coefficients']
BASIS_FEATURES = model['basis_features']
PRED_MIN = model['pred_min']
PRED_MAX = model['pred_max']
THRESHOLD = model['threshold']
METRICS = model['metrics']

print(f"✓ Model loaded: {len(BASIS_FEATURES)} features, threshold: {THRESHOLD}")

# ============================================================================
# FLASK APP
# ============================================================================
app = Flask(__name__, 
           template_folder=os.path.join(APP_DIR, 'templates'),
           static_folder=os.path.join(APP_DIR, 'static'))

# ============================================================================
# FEATURES CONFIG
# ============================================================================
FEATURE_METADATA = {
    'amount': {'min': 10, 'max': 999, 'type': 'float'},
    'transaction_hour': {'min': 0, 'max': 23, 'type': 'int'},
    'merchant_category': {'options': ['Clothing', 'Electronics', 'Food', 'Grocery', 'Travel']},
    'foreign_transaction': {'options': [0, 1]},
    'location_mismatch': {'options': [0, 1]},
    'device_trust_score': {'min': 25, 'max': 99, 'type': 'int'},
    'velocity_last_24h': {'min': 0, 'max': 10, 'type': 'int'},
    'cardholder_age': {'min': 18, 'max': 80, 'type': 'int'},
}

# ============================================================================
# PREDICTION FUNCTIONS
# ============================================================================
def prepare_features(form_data):
    """Convert form input to feature vector"""
    features = []
    for feat in BASIS_FEATURES:
        if 'merchant_category' in feat:
            category = form_data.get('merchant_category', 'Clothing')
            category_name = feat.split('_')[-1]
            features.append(1.0 if category == category_name else 0.0)
        else:
            value = float(form_data.get(feat, 0))
            features.append(value)
    return np.array(features)

def predict_fraud(feature_vector):
    """Predict using ONLY pickle model"""
    raw_score = np.dot(feature_vector, COEFFICIENTS)
    
    if PRED_MAX > PRED_MIN:
        prob = (raw_score - PRED_MIN) / (PRED_MAX - PRED_MIN)
    else:
        prob = 0.5
    
    prob = np.clip(prob, 0, 1)
    is_fraud = 1 if prob > THRESHOLD else 0
    
    if prob < 0.33:
        risk_level = 'Low'
    elif prob < 0.67:
        risk_level = 'Medium'
    else:
        risk_level = 'High'
    
    return {
        'raw_score': float(raw_score),
        'probability': float(prob),
        'prediction': int(is_fraud),
        'risk_level': risk_level
    }

def get_feature_contributions(feature_vector):
    """Get top feature contributions"""
    contributions = []
    for feat, coef, value in zip(BASIS_FEATURES, COEFFICIENTS, feature_vector):
        contribution = coef * value
        contributions.append({
            'feature': feat,
            'coefficient': float(coef),
            'value': float(value),
            'contribution': float(contribution)
        })
    contributions.sort(key=lambda x: abs(x['contribution']), reverse=True)
    return contributions[:5]

# ============================================================================
# ROUTES
# ============================================================================
@app.route('/')
def home():
    """Serve home page"""
    print(f"Rendering home page...")
    return render_template('index.html',
                         features=FEATURE_METADATA,
                         metrics=METRICS)

@app.route('/predict', methods=['POST'])
def predict():
    """API: Make prediction"""
    try:
        data = request.get_json()
        feature_vector = prepare_features(data)
        result = predict_fraud(feature_vector)
        contributions = get_feature_contributions(feature_vector)
        return jsonify({
            'success': True,
            'prediction': result,
            'contributions': contributions
        })
    except Exception as e:
        return jsonify({'success': False, 'error': str(e)}), 400

@app.route('/health', methods=['GET'])
def health():
    """Health check"""
    return jsonify({'status': 'ok', 'model': 'loaded'})

# ============================================================================
# MAIN
# ============================================================================
if __name__ == '__main__':
    print(f"\n{'='*70}")
    print(f" SERVER STARTING")
    print(f"{'='*70}")
    print(f"Visit: http://127.0.0.1:8080")
    print(f"Port 5000 is reserved by macOS. Using port 8080 instead.")
    print(f"{'='*70}\n")
    app.run(host='127.0.0.1', port=8080, debug=False)
