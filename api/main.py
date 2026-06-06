# api/main.py
import os
import sys
from fastapi import FastAPI, HTTPException, status
from pydantic import BaseModel, Field
from typing import Optional, List

# Add the scripts directory to the python path to import the recommendation engine
sys.path.append(os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "scripts"))
from recommendation_engine import recommend_investors, get_predicted_risk

from fastapi.middleware.cors import CORSMiddleware

app = FastAPI(
    title="AI-Powered SME-Investor Recommendation API",
    description="An API that matches SMEs with the best-fit investors using XGBoost and SHAP explainability.",
    version="1.0.0"
)

# Enable CORS for frontend integration (e.g., Lovable)
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],  # Allows all origins, adjust to specific domains in production
    allow_credentials=True,
    allow_methods=["*"],  # Allows all methods (GET, POST, etc.)
    allow_headers=["*"],  # Allows all headers
)

# --- PYDANTIC SCHEMAS ---

class SMEProfile(BaseModel):
    name: Optional[str] = Field("New SME Profile", example="Huynh Portal")
    category: str = Field(..., description="SME Category (SaaS, FinTech, E-commerce, AgriTech, Healthcare)", example="FinTech")
    monthly_revenue: float = Field(..., description="SME Monthly Revenue in USD", example=82302)
    current_funding: float = Field(..., description="SME Current Funding in USD", example=230429)
    roi_expectation: float = Field(..., description="SME ROI Expectation (percentage)", example=36.24)
    address: Optional[str] = Field(None, description="SME address (region is extracted from the last comma)", example="2085, Karen Causeway, Sylhet")
    region: Optional[str] = Field(None, description="Geographical Region (Dhaka, Chattogram, Sylhet, Khulna, Rajshahi)", example="Sylhet")

class RecommendRequest(BaseModel):
    sme_id: Optional[str] = Field(None, description="Database SME ID", example="sme_0c5c26")
    sme_profile: Optional[SMEProfile] = Field(None, description="Custom SME Profile details")
    top_n: Optional[int] = Field(5, description="Number of recommendations to return", example=5)

class RecommendationOutput(BaseModel):
    investor_name: str = Field(..., example="Christian Capital")
    match_percentage: float = Field(..., example=95.4)
    risk_level: str = Field(..., example="Low")
    explanation: List[str] = Field(..., example=[
        "Strong sector alignment: SME's category (FinTech) matches investor's target sectors (FinTech, Healthcare).",
        "Revenue range fits: SME monthly revenue ($82,302) exceeds investor threshold ($20,000) and is below limit ($100,000).",
        "Risk mismatch detected: SME predicted risk level (High) does not match investor's risk tolerance (Medium)."
    ])

class RecommendResponse(BaseModel):
    sme_id: str
    sme_name: str
    predicted_risk: str
    recommendations: List[RecommendationOutput]

class SMEListItem(BaseModel):
    id: str
    name: str
    category: str
    region: str
    monthly_revenue: float
    current_funding: float
    roi_expectation: float
    risk_level: str

# --- API ENDPOINTS ---

@app.get("/")
def read_root():
    return {
        "status": "online",
        "message": "AI-Powered SME-Investor Recommendation API is active. Use POST /recommend to get recommendations."
    }

@app.on_event("startup")
def startup_event():
    import recommendation_engine
    recommendation_engine.load_resources()

@app.get("/smes", response_model=List[SMEListItem])
def list_smes():
    """
    Returns the full list of SME owners from the database.
    Useful for populating investor dashboards with real SME data.
    """
    import recommendation_engine
    sme_df = recommendation_engine._smes_cleaned
    cols = ['id', 'name', 'category', 'region', 'monthly_revenue', 'current_funding', 'roi_expectation', 'risk_level']
    return sme_df[cols].to_dict(orient='records')

@app.post("/recommend", response_model=RecommendResponse)
def recommend(request: RecommendRequest):
    """
    Get top N recommended investors for an SME.
    
    Accepts either an existing `sme_id` from the database or a custom `sme_profile` object.
    """
    if not request.sme_id and not request.sme_profile:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Must provide either 'sme_id' or 'sme_profile'."
        )
        
    try:
        # Determine inputs
        if request.sme_id:
            sme_input = request.sme_id
            # Retrieve details from engine to construct response metadata
            import recommendation_engine
            sme_df = recommendation_engine._smes_cleaned
            sme_rows = sme_df[sme_df['id'] == request.sme_id]
            if sme_rows.empty:
                raise HTTPException(
                    status_code=status.HTTP_404_NOT_FOUND,
                    detail=f"SME with ID '{request.sme_id}' not found."
                )
            sme_row = sme_rows.iloc[0]
            sme_name = sme_row['name']
            
            # Predict risk
            pred_risk = get_predicted_risk(
                sme_row['monthly_revenue'],
                sme_row['roi_expectation'],
                sme_row['current_funding']
            )
        else:
            profile_dict = request.sme_profile.model_dump()
            sme_input = profile_dict
            sme_name = request.sme_profile.name
            
            # Predict risk
            pred_risk = get_predicted_risk(
                request.sme_profile.monthly_revenue,
                request.sme_profile.roi_expectation,
                request.sme_profile.current_funding
            )
            
        # Get recommendations from engine
        recs = recommend_investors(sme_input, top_n=request.top_n)
        
        # Build outputs matching schemas
        output_recs = []
        for r in recs:
            output_recs.append(RecommendationOutput(
                investor_name=r['investor_name'],
                match_percentage=r['match_percentage'],
                risk_level=r['risk_level'],
                explanation=r['explanation']
            ))
            
        return RecommendResponse(
            sme_id=request.sme_id if request.sme_id else "sme_custom",
            sme_name=sme_name,
            predicted_risk=pred_risk,
            recommendations=output_recs
        )
        
    except HTTPException as he:
        raise he
    except Exception as e:
        import traceback
        traceback.print_exc()
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Internal Server Error: {str(e)}"
        )

if __name__ == "__main__":
    import uvicorn
    uvicorn.run("main:app", host="127.0.0.1", port=8000, reload=True)
