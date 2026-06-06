# data/prepare_data.py
import os
import shutil
import pandas as pd
import numpy as np

# Set random seed for reproducibility
np.random.seed(42)

# Define directories
DATA_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_DIR = os.path.dirname(DATA_DIR)
SOURCE_DIR_1 = r"d:\Machine_Learning\Personal_Projects\ai_build\sme_train"
SOURCE_DIR_2 = r"d:\Machine_Learning\Personal_Projects\ai_build\sme_investor_recommendation"

def copy_source_data():
    """Copies smes_owners.csv and investors.csv from source directories to local data/ directory."""
    os.makedirs(DATA_DIR, exist_ok=True)
    
    # Try source 1 first (most recent)
    files_copied = False
    for source in [SOURCE_DIR_1, SOURCE_DIR_2]:
        sme_src = os.path.join(source, "smes_owners.csv")
        inv_src = os.path.join(source, "investors.csv")
        
        if os.path.exists(sme_src) and os.path.exists(inv_src):
            print(f"Found source datasets in: {source}")
            shutil.copy(sme_src, os.path.join(DATA_DIR, "smes_owners.csv"))
            shutil.copy(inv_src, os.path.join(DATA_DIR, "investors.csv"))
            print("Successfully copied smes_owners.csv and investors.csv to local data/ directory.")
            files_copied = True
            break
            
    if not files_copied:
        raise FileNotFoundError("Could not locate original datasets in source directories.")

def validate_and_clean_data():
    """Loads and validates the datasets, handles missing values, and performs cleaning."""
    sme_path = os.path.join(DATA_DIR, "smes_owners.csv")
    inv_path = os.path.join(DATA_DIR, "investors.csv")
    
    smes = pd.read_csv(sme_path)
    investors = pd.read_csv(inv_path)
    
    print("\n--- Data Validation & Cleaning ---")
    print(f"Loaded {len(smes)} SMEs and {len(investors)} Investors.")
    
    # Verify SME columns
    expected_sme_cols = ['id', 'name', 'address', 'category', 'current_funding', 
                         'roi_expectation', 'monthly_revenue', 'risk_level', 'display_name']
    for col in expected_sme_cols:
        assert col in smes.columns, f"SME column '{col}' is missing!"
        
    # Verify Investor columns
    expected_inv_cols = ['id', 'display_name', 'sectors', 'preferred_location', 
                         'min_monthly_revenue', 'max_monthly_revenue', 
                         'ticket_size_min', 'ticket_size_max', 'risk_tolerance']
    for col in expected_inv_cols:
        assert col in investors.columns, f"Investor column '{col}' is missing!"
        
    # Check for missing values
    print("SME missing values:")
    print(smes.isnull().sum())
    print("Investor missing values:")
    print(investors.isnull().sum())
    
    # Handle missing values if any (fill or drop)
    smes = smes.dropna()
    investors = investors.dropna()
    
    # Extract Region from SME Address
    # Example address: "2085, Karen Causeway, Sylhet" -> Region: "Sylhet"
    smes['region'] = smes['address'].apply(lambda x: str(x).split(',')[-1].strip() if ',' in str(x) else str(x).strip())
    
    # Normalize Categories & Sectors
    smes['category'] = smes['category'].str.strip()
    investors['sectors_list'] = investors['sectors'].apply(lambda s: [sector.strip() for sector in str(s).split(',')])
    
    print("Sample SME region extraction:")
    print(smes[['name', 'address', 'region']].head(3))
    
    # Re-save cleaned datasets
    smes.to_csv(os.path.join(DATA_DIR, "smes_owners_cleaned.csv"), index=False)
    investors.to_csv(os.path.join(DATA_DIR, "investors_cleaned.csv"), index=False)
    
    return smes, investors

def generate_training_pairs(smes, investors):
    """Generates SME-Investor interaction pairs with matching features and targets."""
    print("\n--- Generating Training Pairs ---")
    
    # Risk mapping for risk_match calculation
    risk_map = {'Low': 1, 'Medium': 2, 'High': 3}
    
    pairs = []
    
    # To build a highly representative and balanced dataset,
    # for each SME, we pair it with a subset of investors (positive & negative).
    # Specifically: we sample 20 random investors for each SME.
    for _, sme in smes.iterrows():
        # Sample 25 investors to form pairs
        sampled_invs = investors.sample(25, random_state=np.random.randint(0, 100000))
        
        for _, inv in sampled_invs.iterrows():
            # 1. category_match
            category_match = int(sme['category'] in inv['sectors_list'])
            
            # 2. revenue_match
            revenue_match = int(inv['min_monthly_revenue'] <= sme['monthly_revenue'] <= inv['max_monthly_revenue'])
            
            # 3. funding_match (SME current funding fits investor ticket size)
            funding_match = int(inv['ticket_size_min'] <= sme['current_funding'] <= inv['ticket_size_max'])
            
            # 4. risk_match (SME risk matches investor tolerance)
            risk_match = int(sme['risk_level'] == inv['risk_tolerance'])
            
            # 5. location_match (SME region matches investor preferred region)
            location_match = int(sme['region'] == inv['preferred_location'])
            
            # Calculate match score based on business logic
            score = (
                category_match * 35 +
                funding_match * 25 +
                revenue_match * 20 +
                risk_match * 10 +
                location_match * 10
            )
            
            # Determine base label (1 for match, 0 for no match)
            base_label = 1 if score >= 60 else 0
            
            # Introduce 5% label noise (flipping label) to represent human preference variations
            # and allow the XGBoost model to produce smooth, well-calibrated probabilities.
            label = base_label
            if np.random.rand() < 0.05:
                label = 1 - base_label
                
            pairs.append({
                # Relational identifiers
                "sme_id": sme['id'],
                "investor_id": inv['id'],
                
                # Match features
                "category_match": category_match,
                "revenue_match": revenue_match,
                "funding_match": funding_match,
                "risk_match": risk_match,
                "location_match": location_match,
                
                # Raw features
                "sme_monthly_revenue": float(sme['monthly_revenue']),
                "sme_current_funding": float(sme['current_funding']),
                "sme_roi_expectation": float(sme['roi_expectation']),
                "inv_ticket_min": float(inv['ticket_size_min']),
                "inv_ticket_max": float(inv['ticket_size_max']),
                "inv_min_rev": float(inv['min_monthly_revenue']),
                "inv_max_rev": float(inv['max_monthly_revenue']),
                "risk_delta": abs(risk_map[sme['risk_level']] - risk_map[inv['risk_tolerance']]),
                
                # Match score & final labels
                "match_score": score,
                "label": label
            })
            
    pairs_df = pd.DataFrame(pairs)
    print(f"Generated {len(pairs_df)} SME-Investor interaction pairs.")
    print(f"Label distribution:\n{pairs_df['label'].value_counts(normalize=True)}")
    
    # Save the pairs
    pairs_df.to_csv(os.path.join(DATA_DIR, "training_pairs.csv"), index=False)
    print("Saved training_pairs.csv successfully.")

if __name__ == "__main__":
    copy_source_data()
    smes, investors = validate_and_clean_data()
    generate_training_pairs(smes, investors)
    print("\nData preparation completed successfully!")
