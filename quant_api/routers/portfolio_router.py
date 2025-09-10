# quant_api/routers/portfolio_router.py

from fastapi import APIRouter, HTTPException
from quant_api.models.portfolio_models import PortfolioRequest

# Import all our core logic functions
from quant_api.core import data_provider
from quant_api.core import estimators
from quant_api.core import portfolio_optimizer
from quant_api.core import risk_analyzer
from quant_api.core.finsight_client import fin_client

import numpy as np

router = APIRouter()

@router.post("/portfolio/analyze")
async def analyze_portfolio(request: PortfolioRequest):
    try:
        returns = data_provider.get_aligned_returns(
            tickers=request.tickers,
            start_date=request.start_date,
            end_date=request.end_date,
            proxy_ticker=request.proxy_ticker
        )
        if returns.empty:
            raise HTTPException(status_code=404, detail="Could not fetch market data for the given tickers/dates.")

        # # === DEBUG LOGS ===
        # print("\n[DEBUG] ===== Portfolio Input =====")
        # print(f"Shape: {returns.shape}")
        # print(f"NaN count: {returns.isna().sum().sum()}")
        # print(f"Any inf? {np.isinf(returns.values).any()}")
        # print("[DEBUG] Summary stats:")
        # print(returns.describe().to_string())
        # print("[DEBUG] First 5 rows:")
        # print(returns.head().to_string())
        # print("=================================\n")

        # 2. Financial Estimations
        expected_returns = estimators.calculate_expected_returns(returns)
        # print(f"[DEBUG] Expected returns:\n{expected_returns}\n")

        cov_matrix = estimators.calculate_robust_covariance(returns)
        # print(f"[DEBUG] Covariance matrix shape: {cov_matrix.shape}")
        # print(f"[DEBUG] Any NaN in covariance? {np.isnan(cov_matrix.values).any()}")
        # print(f"[DEBUG] Any inf in covariance? {np.isinf(cov_matrix.values).any()}")
        # print(f"[DEBUG] Covariance matrix sample:\n{cov_matrix.iloc[:5,:5]}\n")

        # 3. Portfolio Optimization
        strategy = request.optimization_strategy.upper()
        if strategy == "MPT":
            weight_cap = request.extra_params.get("weight_cap", 1.0) if request.extra_params else 1.0
            risk_free_rate = request.extra_params.get("risk_free_rate", 0.02) if request.extra_params else 0.02
            portfolio = portfolio_optimizer.optimize_mpt_sharpe(
                returns,
                expected_returns, 
                cov_matrix, 
                risk_free_rate=risk_free_rate, 
                weight_cap=weight_cap)
            
        elif strategy == "HRP":
            portfolio = portfolio_optimizer.optimize_hrp(returns)
            
        elif strategy in ["BLACK-LITTERMAN", "BL"]:
            # Use market_caps and views from request if provided
            market_caps = request.extra_params.get("market_caps", {})
            
            # Call the FinSight API to get views and confidences automatically
            views, confidences = fin_client.get_black_litterman_views(request.tickers)

            risk_aversion = request.extra_params.get("risk_aversion", 2.5)
            risk_free_rate = request.extra_params.get("risk_free_rate", 0.02) if request.extra_params else 0.02

            if not market_caps:
                raise HTTPException(status_code=400, detail="Black-Litterman requires market_caps in request.extra_params.")

            portfolio = portfolio_optimizer.optimize_black_litterman(
                returns=returns,
                cov_matrix=cov_matrix,
                market_caps=market_caps,
                views=views,
                confidences=confidences,
                risk_aversion=risk_aversion,
                risk_free_rate=risk_free_rate,
            )
        else:
            raise HTTPException(status_code=400, detail="Invalid optimization strategy. Choose 'MPT', 'HRP', or 'BLACK-LITTERMAN'.")

        portfolio_weights = portfolio["weights"]
        print(f"[DEBUG] Optimized portfolio weights:\n{portfolio_weights}\n")

        # 4. Risk Analysis
        stress_test_results = risk_analyzer.run_historical_stress_test(portfolio_weights, request.tickers)
        mc_simulation_results = risk_analyzer.run_monte_carlo_simulation(returns, portfolio_weights)
        
        final_response = {
            "input_parameters": request.dict(),
            "optimized_portfolio": portfolio,
            "risk_analysis": {
                "historical_stress_tests": stress_test_results,
                "monte_carlo_simulation": mc_simulation_results
            }
        }

        return final_response
    
    except Exception as e:
        print(f"[ERROR] analyze_portfolio failed: {e}")
        raise HTTPException(status_code=500, detail=str(e))
