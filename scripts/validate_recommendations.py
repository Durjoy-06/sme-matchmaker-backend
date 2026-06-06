# scripts/validate_recommendations.py
import os
import random
import pandas as pd
import json
from recommendation_engine import recommend_investors, load_resources

# Define directories
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_DIR = os.path.dirname(SCRIPT_DIR)
DATA_DIR = os.path.join(PROJECT_DIR, "data")

def main():
    print("=== Model Recommendation Validation CLI ===")
    
    # Ensure resources are loaded
    load_resources()
    
    # Import the actual data frames from the engine module
    from recommendation_engine import _smes_cleaned, _investors_cleaned
    
    # Select 3 random SMEs
    random.seed(42)
    sme_ids = _smes_cleaned['id'].sample(3, random_state=42).tolist()
    
    for sme_id in sme_ids:
        sme_row = _smes_cleaned[_smes_cleaned['id'] == sme_id].iloc[0]
        print("\n" + "="*80)
        print(f"SME Profile: Name: {sme_row['name']} | ID: {sme_id}")
        print(f"  Category: {sme_row['category']} | Region: {sme_row['region']}")
        print(f"  Monthly Revenue: ${sme_row['monthly_revenue']:,.0f} | Current Funding: ${sme_row['current_funding']:,.0f}")
        print(f"  Risk Level (Original): {sme_row['risk_level']}")
        
        # Get recommendations
        recommendations = recommend_investors(sme_id, top_n=5)
        
        print("\nTop 5 Recommended Investors:")
        print(json.dumps(recommendations, indent=2))
        
        # Validation assertions/verifications
        print("\n--- Recommendation Quality Checks ---")
        for i, rec in enumerate(recommendations, 1):
            inv_id = rec['investor_id']
            inv_name = rec['investor_name']
            match_pct = rec['match_percentage']
            
            # Fetch investor profile using unique ID
            inv_row = _investors_cleaned[_investors_cleaned['id'] == inv_id].iloc[0]
            
            # 1. Category fit
            inv_sectors = [s.strip() for s in inv_row['sectors'].split(',')]
            has_sector_fit = sme_row['category'] in inv_sectors
            
            # 2. Location fit
            has_location_fit = sme_row['region'] == inv_row['preferred_location']
            
            # 3. Revenue range fit
            has_rev_fit = inv_row['min_monthly_revenue'] <= sme_row['monthly_revenue'] <= inv_row['max_monthly_revenue']
            
            # 4. Ticket range fit
            has_ticket_fit = inv_row['ticket_size_min'] <= sme_row['current_funding'] <= inv_row['ticket_size_max']
            
            print(f"Rec #{i}: {inv_name} | Match Score: {match_pct}%")
            print(f"  [Check] Sector Fit: {has_sector_fit} (Investor Sectors: {inv_row['sectors']})")
            print(f"  [Check] Location Fit: {has_location_fit} (Investor Prefers: {inv_row['preferred_location']})")
            print(f"  [Check] Revenue Fit: {has_rev_fit} (Investor Range: ${inv_row['min_monthly_revenue']:,} - ${inv_row['max_monthly_revenue']:,})")
            print(f"  [Check] Ticket Fit: {has_ticket_fit} (Investor Range: ${inv_row['ticket_size_min']:,} - ${inv_row['ticket_size_max']:,})")
            
            # Verify match percentage is high (at least >= 50%) for top 3 recommendations
            if i <= 3:
                # We expect the top recommendations to have high probabilities of matching
                assert match_pct >= 50.0, f"Quality Warning: Top recommendation {inv_name} has low match score ({match_pct}%)."
                
        print("Recommendation quality checks passed successfully!")

if __name__ == "__main__":
    main()
