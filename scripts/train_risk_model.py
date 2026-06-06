# scripts/train_risk_model.py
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
DATA_PATH = os.path.join(PROJECT_DIR, "data", "smes_owners_cleaned.csv")
MODEL_DIR = os.path.join(PROJECT_DIR, "models")
MODEL_PATH = os.path.join(MODEL_DIR, "risk_model.joblib")

def main():
    print("--- Training SME Risk Prediction Model ---")
    
    # Load dataset
    if not os.path.exists(DATA_PATH):
        raise FileNotFoundError(f"Cleaned SME data not found at {DATA_PATH}. Run prepare_data.py first.")
        
    df = pd.read_csv(DATA_PATH)
    print(f"Loaded {len(df)} SME records.")
    
    # Map target risk levels
    risk_mapping = {'Low': 0, 'Medium': 1, 'High': 2}
    df['risk_class'] = df['risk_level'].map(risk_mapping)
    
    # Define features and label
    feature_cols = ['monthly_revenue', 'roi_expectation', 'current_funding']
    X = df[feature_cols]
    y = df['risk_class']
    
    # Train/Test Split
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )
    print(f"Training set size: {len(X_train)}")
    print(f"Testing set size: {len(X_test)}")
    
    # Initialize XGBoost Classifier for multi-class classification
    model = xgb.XGBClassifier(
        objective='multi:softprob',
        num_class=3,
        n_estimators=100,
        max_depth=4,
        learning_rate=0.08,
        random_state=42,
        eval_metric='mlogloss'
    )
    
    # Train the model
    print("Training Multi-Class XGBoost Classifier...")
    model.fit(X_train, y_train)
    
    # Make predictions
    preds = model.predict(X_test)
    probs = model.predict_proba(X_test)
    
    # Evaluate
    accuracy = accuracy_score(y_test, preds)
    precision = precision_score(y_test, preds, average='weighted')
    recall = recall_score(y_test, preds, average='weighted')
    f1 = f1_score(y_test, preds, average='weighted')
    
    # Multi-class ROC-AUC (one-vs-rest)
    roc_auc = roc_auc_score(y_test, probs, multi_class='ovr', average='weighted')
    
    print("\n=== EVALUATION METRICS ===")
    print(f"Accuracy:  {accuracy*100:.2f}%")
    print(f"Precision: {precision*100:.2f}% (Weighted)")
    print(f"Recall:    {recall*100:.2f}% (Weighted)")
    print(f"F1 Score:  {f1*100:.2f}% (Weighted)")
    print(f"ROC-AUC:   {roc_auc:.4f} (OVR Weighted)")
    
    print("\nClassification Report:")
    print(classification_report(y_test, preds, target_names=['Low', 'Medium', 'High']))
    
    print("Confusion Matrix:")
    print(confusion_matrix(y_test, preds))
    
    # Save the model
    os.makedirs(MODEL_DIR, exist_ok=True)
    joblib.dump(model, MODEL_PATH)
    print(f"\nModel saved successfully to {MODEL_PATH}")

if __name__ == "__main__":
    main()
