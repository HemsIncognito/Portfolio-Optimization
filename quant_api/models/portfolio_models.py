# quant_api/models/portfolio_models.py

from pydantic import BaseModel, Field
from typing import List, Dict, Any, Optional

class PortfolioRequest(BaseModel):
    """Defines the input for a full portfolio analysis request."""
    tickers: List[str] = Field(..., example=["RELIANCE.NS", "INFY.NS", "HDFCBANK.NS"])
    start_date: str = Field(..., example="2020-01-01")
    end_date: str = Field(..., example="2025-09-01")
    optimization_strategy: str = Field("MPT", example="MPT") # "MPT", "HRP", "BL"
    proxy_ticker: str = Field("^NSEI", example="^NSEI")
    
    # Add an optional field for extra parameters like those for Black-Litterman
    extra_params: Optional[Dict[str, Any]] = Field(None, example={
        "weight_cap": 0.30,
        "risk_free_rate": 0.02,
        "market_caps": {"RELIANCE.NS": 2.5e12, "INFY.NS": 1.5e12},
        "views": {"RELIANCE.NS": 0.05},
        "confidences": [0.7]
    })
