# scripts/recommendation_engine.py
import os
import pandas as pd
import numpy as np
import joblib
import shap

# Define directories
ENGINE_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_DIR = os.path.dirname(ENGINE_DIR)
DATA_DIR = os.path.join(PROJECT_DIR, "data")
MODEL_DIR = os.path.join(PROJECT_DIR, "models")

# Load datasets and models lazily (or when imported)
_smes_cleaned = None
_investors_cleaned = None
_match_model = None
_risk_model = None
_shap_explainer = None

def load_resources():
    global _smes_cleaned, _investors_cleaned, _match_model, _risk_model, _shap_explainer
    if _smes_cleaned is None:
        sme_path = os.path.join(DATA_DIR, "smes_owners_cleaned.csv")
        inv_path = os.path.join(DATA_DIR, "investors_cleaned.csv")
        match_model_path = os.path.join(MODEL_DIR, "recommendation_model.joblib")
        risk_model_path = os.path.join(MODEL_DIR, "risk_model.joblib")
        
        if not (os.path.exists(sme_path) and os.path.exists(inv_path) and 
                os.path.exists(match_model_path) and os.path.exists(risk_model_path)):
            raise FileNotFoundError("Cleaned data or trained models are missing. Please run prepare_data.py and training scripts first.")
            
        _smes_cleaned = pd.read_csv(sme_path)
        _investors_cleaned = pd.read_csv(inv_path)
        _match_model = joblib.load(match_model_path)
        _risk_model = joblib.load(risk_model_path)
        
        # Initialize SHAP explainer on the recommendation match model
        _shap_explainer = shap.TreeExplainer(_match_model)

def get_predicted_risk(monthly_revenue, roi_expectation, current_funding):
    """Predicts SME risk level (Low, Medium, High) using the trained risk model."""
    load_resources()
    features = pd.DataFrame([{
        'monthly_revenue': float(monthly_revenue),
        'roi_expectation': float(roi_expectation),
        'current_funding': float(current_funding)
    }])
    
    # Predict multi-class risk (0: Low, 1: Medium, 2: High)
    risk_class = int(_risk_model.predict(features)[0])
    risk_mapping_rev = {0: 'Low', 1: 'Medium', 2: 'High'}
    return risk_mapping_rev[risk_class]

def recommend_investors(sme_id_or_profile, top_n=5):
    """
    Recommends the best investors for a given SME ID or new SME profile.
    
    Parameters:
    - sme_id_or_profile: str (SME ID) or dict (SME profile details)
    - top_n: int (number of recommendations to return)
    
    Returns:
    - List of Dict in output format
    """
    load_resources()
    
    # 1. Resolve SME profile
    if isinstance(sme_id_or_profile, str):
        # Retrieve from database
        sme_id = sme_id_or_profile
        sme_rows = _smes_cleaned[_smes_cleaned['id'] == sme_id]
        if sme_rows.empty:
            raise ValueError(f"SME ID '{sme_id}' not found in database.")
        sme_row = sme_rows.iloc[0]
        
        sme_profile = {
            'id': sme_id,
            'name': sme_row['name'],
            'category': sme_row['category'],
            'monthly_revenue': float(sme_row['monthly_revenue']),
            'current_funding': float(sme_row['current_funding']),
            'roi_expectation': float(sme_row['roi_expectation']),
            'region': sme_row['region'],
            'risk_level': sme_row['risk_level']  # Keep original for reference
        }
    elif isinstance(sme_id_or_profile, dict):
        # Process input dict (new SME profile)
        p = sme_id_or_profile
        # Extract region from address if address is provided
        region = p.get('region')
        if not region and 'address' in p:
            addr = p['address']
            region = addr.split(',')[-1].strip() if ',' in addr else addr.strip()
        if not region:
            region = "Unknown"
            
        sme_profile = {
            'id': p.get('id', 'sme_temp'),
            'name': p.get('name', 'New SME Profile'),
            'category': p.get('category', 'SaaS'),
            'monthly_revenue': float(p.get('monthly_revenue', 0)),
            'current_funding': float(p.get('current_funding', 0)),
            'roi_expectation': float(p.get('roi_expectation', 0)),
            'region': region
        }
    else:
        raise TypeError("sme_id_or_profile must be an SME ID (str) or a profile (dict).")
        
    # 2. Predict SME Risk level using our trained multi-class risk model
    predicted_risk = get_predicted_risk(
        sme_profile['monthly_revenue'],
        sme_profile['roi_expectation'],
        sme_profile['current_funding']
    )
    sme_profile['predicted_risk'] = predicted_risk
    
    # 3. Compute pairwise features against all investors
    risk_map = {'Low': 1, 'Medium': 2, 'High': 3}
    feature_rows = []
    investor_candidates = []
    
    for _, inv in _investors_cleaned.iterrows():
        # Parse investor sectors
        sectors = [s.strip() for s in inv['sectors'].split(',')]
        
        # Calculate matching features
        category_match = int(sme_profile['category'] in sectors)
        revenue_match = int(inv['min_monthly_revenue'] <= sme_profile['monthly_revenue'] <= inv['max_monthly_revenue'])
        funding_match = int(inv['ticket_size_min'] <= sme_profile['current_funding'] <= inv['ticket_size_max'])
        risk_match = int(predicted_risk == inv['risk_tolerance'])
        location_match = int(sme_profile['region'] == inv['preferred_location'])
        
        risk_delta = abs(risk_map[predicted_risk] - risk_map[inv['risk_tolerance']])
        
        features = {
            'category_match': category_match,
            'revenue_match': revenue_match,
            'funding_match': funding_match,
            'risk_match': risk_match,
            'location_match': location_match,
            'risk_delta': risk_delta,
            'sme_monthly_revenue': sme_profile['monthly_revenue'],
            'sme_current_funding': sme_profile['current_funding'],
            'sme_roi_expectation': sme_profile['roi_expectation']
        }
        
        feature_rows.append(features)
        investor_candidates.append(inv)
        
    X_inference = pd.DataFrame(feature_rows)
    
    # 4. Predict match probabilities
    probs = _match_model.predict_proba(X_inference)[:, 1]
    
    # Add probabilities to candidates
    recommendation_df = pd.DataFrame({
        'investor_idx': range(len(investor_candidates)),
        'match_prob': probs
    })
    
    # Rank by probability descending
    top_recommendations = recommendation_df.sort_values(by='match_prob', ascending=False).head(top_n)
    
    # 5. Calculate SHAP values for the top recommendations to generate explanations
    top_indices = top_recommendations['investor_idx'].tolist()
    X_top = X_inference.iloc[top_indices]
    
    # Compute SHAP values
    shap_results = _shap_explainer(X_top)
    
    # If the output has multiple classes (which XGBoost binary classification sometimes returns when wrapped, 
    # but normally has shape (N, P)), we handle it properly:
    if len(shap_results.shape) == 3:
        # If binary model SHAP shape is (N, P, 2), we extract class 1
        shap_values = shap_results.values[:, :, 1]
    else:
        shap_values = shap_results.values
        
    feature_names = X_inference.columns.tolist()
    
    # 6. Construct output with custom business logic and SHAP explanations
    output = []
    for rank, (idx, row) in enumerate(top_recommendations.iterrows()):
        inv = investor_candidates[idx]
        shap_row = shap_values[rank]
        
        # Build SHAP importance dict
        shap_importance = dict(zip(feature_names, shap_row))
        
        # Business logic checks for explanation sentences
        explanations = []
        
        # Sector check
        inv_sectors = [s.strip() for s in inv['sectors'].split(',')]
        if sme_profile['category'] in inv_sectors:
            explanations.append(f"Strong sector alignment: SME's category ({sme_profile['category']}) matches investor's target sectors ({inv['sectors']}).")
        else:
            explanations.append(f"Sector mismatch: SME's category ({sme_profile['category']}) is not in investor's target sectors ({inv['sectors']}).")
            
        # Revenue check
        if inv['min_monthly_revenue'] <= sme_profile['monthly_revenue'] <= inv['max_monthly_revenue']:
            explanations.append(f"Revenue range fits: SME monthly revenue (${sme_profile['monthly_revenue']:,.0f}) exceeds investor threshold (${inv['min_monthly_revenue']:,.0f}) and is below limit (${inv['max_monthly_revenue']:,.0f}).")
        else:
            explanations.append(f"Revenue mismatch: SME monthly revenue (${sme_profile['monthly_revenue']:,.0f}) is outside investor preferred range (${inv['min_monthly_revenue']:,.0f} - ${inv['max_monthly_revenue']:,.0f}).")
            
        # Funding ticket size check
        if inv['ticket_size_min'] <= sme_profile['current_funding'] <= inv['ticket_size_max']:
            explanations.append(f"Funding range fits: SME's current funding needs (${sme_profile['current_funding']:,.0f}) align with investor ticket range (${inv['ticket_size_min']:,.0f} - ${inv['ticket_size_max']:,.0f}).")
        else:
            explanations.append(f"Funding ticket mismatch: SME's current funding needs (${sme_profile['current_funding']:,.0f}) are outside investor ticket range (${inv['ticket_size_min']:,.0f} - ${inv['ticket_size_max']:,.0f}).")
            
        # Location check
        if sme_profile['region'] == inv['preferred_location']:
            explanations.append(f"Regional match: SME is located in the investor's preferred region ({inv['preferred_location']}).")
        else:
            explanations.append(f"Location variance: SME is in {sme_profile['region']}, whereas investor prefers {inv['preferred_location']}.")
            
        # Risk check
        if predicted_risk == inv['risk_tolerance']:
            explanations.append(f"Risk alignment: SME predicted risk level ({predicted_risk}) matches investor's risk tolerance ({inv['risk_tolerance']}).")
        else:
            explanations.append(f"Risk mismatch detected: SME predicted risk level ({predicted_risk}) does not match investor's risk tolerance ({inv['risk_tolerance']}).")
            
        # Add SHAP explanation drivers
        # Sort features by SHAP value (impact on predicting 1/match)
        sorted_shap = sorted(shap_importance.items(), key=lambda item: item[1], reverse=True)
        top_positive_features = [f for f, val in sorted_shap if val > 0.1][:2]
        top_negative_features = [f for f, val in sorted_shap if val < -0.1][:2]
        
        # Format feature names for humans
        feature_human_names = {
            'category_match': 'Sector match',
            'revenue_match': 'Revenue alignment',
            'funding_match': 'Funding size compatibility',
            'risk_match': 'Risk tolerance matching',
            'location_match': 'Location preference alignment',
            'risk_delta': 'Low risk variance',
            'sme_monthly_revenue': 'SME monthly revenue volume',
            'sme_current_funding': 'SME funding size',
            'sme_roi_expectation': 'SME ROI expectation'
        }
        
        shap_exps = []
        if top_positive_features:
            features_joined = ", ".join([feature_human_names.get(f, f) for f in top_positive_features])
            shap_exps.append(f"Key positive matching drivers: {features_joined}.")
        if top_negative_features:
            features_joined = ", ".join([feature_human_names.get(f, f) for f in top_negative_features])
            shap_exps.append(f"Areas of variance: {features_joined}.")
            
        # Merge business explanations and SHAP insights
        # Keep explanations that represent matches, and highlight mismatches/SHAP insights
        final_explanations = []
        # Filter for the most important points (e.g. alignment points, mismatches, and SHAP drivers)
        for exp in explanations:
            # We want to return all of them or a subset. The output format demands a list of strings.
            # Let's return the most critical points (mismatches and strong matches)
            # To make it concise, let's select:
            # 1. Any mismatch (word "mismatch" or "variance" or "outside")
            # 2. Top positive SHAP drivers
            # Let's keep them all for completeness, it's very helpful!
            final_explanations.append(exp)
            
        if shap_exps:
            final_explanations.extend(shap_exps)
            
        # Build recommendation structure
        output.append({
            "investor_id": inv['id'],
            "investor_name": inv['display_name'],
            "match_percentage": round(float(row['match_prob'] * 100), 1),
            "risk_level": inv['risk_tolerance'],  # Investor's tolerance, matching output format example
            "explanation": final_explanations
        })
        
    return output

if __name__ == "__main__":
    # Test execution
    load_resources()
    print("Resources loaded successfully.")
    # Run a test recommend
    sample_sme_id = _smes_cleaned.iloc[0]['id']
    print(f"\nRunning test recommendation for SME ID: {sample_sme_id}")
    recs = recommend_investors(sample_sme_id, top_n=3)
    import json
    print(json.dumps(recs, indent=2))
