# scripts/train_recommendation_model.py
import os
import pandas as pd
import numpy as np
import xgboost as xgb
import joblib
from sklearn.model_selection import train_test_split
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, 
    f1_score, roc_auc_score, classification_report, confusion_matrix
)

# Define directories
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_DIR = os.path.dirname(SCRIPT_DIR)
DATA_PATH = os.path.join(PROJECT_DIR, "data", "training_pairs.csv")
MODEL_DIR = os.path.join(PROJECT_DIR, "models")
MODEL_PATH = os.path.join(MODEL_DIR, "recommendation_model.joblib")

def main():
    print("--- Training SME-Investor Recommendation Match Model ---")
    
    # Load dataset
    if not os.path.exists(DATA_PATH):
        raise FileNotFoundError(f"Training data not found at {DATA_PATH}. Run prepare_data.py first.")
        
    df = pd.read_csv(DATA_PATH)
    print(f"Loaded dataset with {len(df)} records.")
    
    # Define features and label
    feature_cols = [
        'category_match', 
        'revenue_match', 
        'funding_match', 
        'risk_match', 
        'location_match',
        'risk_delta',
        'sme_monthly_revenue',
        'sme_current_funding',
        'sme_roi_expectation'
    ]
    
    X = df[feature_cols]
    y = df['label']
    
    # Train/Test Split
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )
    print(f"Training set size: {len(X_train)}")
    print(f"Testing set size: {len(X_test)}")
    
    # Initialize XGBoost Classifier
    # Tuned hyperparameters for reliable calibration and preventing overfitting
    model = xgb.XGBClassifier(
        n_estimators=150,
        max_depth=5,
        learning_rate=0.08,
        subsample=0.8,
        colsample_bytree=0.8,
        random_state=42,
        eval_metric='logloss'
    )
    
    # Train the model
    print("Training XGBoost Classifier...")
    model.fit(X_train, y_train)
    
    # Make predictions
    preds = model.predict(X_test)
    probs = model.predict_proba(X_test)[:, 1]
    
    # Evaluate
    accuracy = accuracy_score(y_test, preds)
    precision = precision_score(y_test, preds)
    recall = recall_score(y_test, preds)
    f1 = f1_score(y_test, preds)
    roc_auc = roc_auc_score(y_test, probs)
    
    print("\n=== EVALUATION METRICS ===")
    print(f"Accuracy:  {accuracy*100:.2f}%")
    print(f"Precision: {precision*100:.2f}%")
    print(f"Recall:    {recall*100:.2f}%")
    print(f"F1 Score:  {f1*100:.2f}%")
    print(f"ROC-AUC:   {roc_auc:.4f}")
    
    print("\nClassification Report:")
    print(classification_report(y_test, preds))
    
    print("Confusion Matrix:")
    print(confusion_matrix(y_test, preds))
    
    # Save the model
    os.makedirs(MODEL_DIR, exist_ok=True)
    joblib.dump(model, MODEL_PATH)
    print(f"\nModel saved successfully to {MODEL_PATH}")

if __name__ == "__main__":
    main()
