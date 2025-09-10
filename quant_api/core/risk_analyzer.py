# quant_api/core/risk_analyzer.py

"""
Risk Analysis Module.

This module provides functions for evaluating portfolio risk and performance,
including historical stress testing and forward-looking Monte Carlo simulations.
"""

import pandas as pd
import numpy as np
import empyrical
from typing import Dict, List

# Import the crucial function from our data provider
from quant_api.core.data_provider import get_aligned_returns

def calculate_performance_metrics(portfolio_returns: pd.Series) -> Dict:
    """
    Calculates a comprehensive set of performance metrics for a portfolio.

    Args:
        portfolio_returns (pd.Series): A series of daily portfolio returns.

    Returns:
        Dict: A dictionary of key performance indicators.
    """
    # Use a risk-free rate of 0 for some metrics like Sharpe, as we are often
    # evaluating raw performance. Can be parameterized if needed.
    risk_free_rate = 0.0
    
    metrics = {
        "Cumulative Return": f"{empyrical.cum_returns_final(portfolio_returns) * 100:.2f}%",
        "Annual Return": f"{empyrical.annual_return(portfolio_returns) * 100:.2f}%",
        "Annual Volatility": f"{empyrical.annual_volatility(portfolio_returns) * 100:.2f}%",
        "Sharpe Ratio": f"{empyrical.sharpe_ratio(portfolio_returns, risk_free=risk_free_rate):.2f}",
        "Sortino Ratio": f"{empyrical.sortino_ratio(portfolio_returns, required_return=risk_free_rate):.2f}",
        "Max Drawdown": f"{empyrical.max_drawdown(portfolio_returns) * 100:.2f}%",
        "Calmar Ratio": f"{empyrical.calmar_ratio(portfolio_returns):.2f}",
        "Conditional Value at Risk (CVaR)": f"{empyrical.conditional_value_at_risk(portfolio_returns) * 100:.2f}%"
    }
    return metrics

def run_historical_stress_test(portfolio_weights: Dict, tickers: List[str]) -> Dict:
    """
    Evaluates portfolio performance during historical market crises.

    This function leverages get_aligned_returns to ensure that all assets,
    even those that didn't exist at the time, are included in the test
    using a market proxy for their missing history.
    
    Args:
        portfolio_weights (Dict): A dictionary of asset tickers and their weights.
        tickers (List[str]): The list of tickers in the portfolio.

    Returns:
        Dict: A dictionary where keys are crisis periods and values are performance metrics.
    """
    crisis_periods = {
        "2008 Global Financial Crisis": ('2007-10-01', '2009-03-31'),
        "COVID-19 Crash": ('2020-02-01', '2020-04-30'),
        "Dot-com Bubble Burst": ('2000-03-10', '2002-10-09')
    }
    
    stress_test_results = {}
    weights_series = pd.Series(portfolio_weights)

    for name, (start, end) in crisis_periods.items():
        print(f"--- Running stress test for: {name} ---")
        # This is the key step: get returns aligned with a proxy for the crisis period
        aligned_returns = get_aligned_returns(tickers, start_date=start, end_date=end)
        
        if aligned_returns.empty:
            print(f"  - Warning: No data available for the period {name}. Skipping.")
            continue
        
        # Calculate portfolio returns for the period
        portfolio_returns = aligned_returns.dot(weights_series)
        
        # Calculate performance during the crisis
        stress_test_results[name] = calculate_performance_metrics(portfolio_returns)
        
    return stress_test_results

def run_monte_carlo_simulation(
    asset_returns: pd.DataFrame, 
    portfolio_weights: Dict, 
    sim_years: int = 10, 
    num_simulations: int = 1000
) -> Dict:
    """
    Runs a Monte Carlo simulation to forecast a range of future portfolio outcomes.
    """
    print(f"--- Running Monte Carlo simulation for {sim_years} years... ---")
    
    # --- The Fix is Here ---
    # Get the number of assets directly from the input DataFrame's shape
    num_assets = asset_returns.shape[1]
    
    weights_array = np.array(list(portfolio_weights.values()))
    mean_returns = asset_returns.mean()
    cov_matrix = asset_returns.cov()
    num_trading_days = 252 * sim_years
    
    # Run the simulation
    final_returns = []
    for _ in range(num_simulations):
        # Generate correlated random returns using Cholesky decomposition
        L = np.linalg.cholesky(cov_matrix)
        # Use the correctly derived 'num_assets' variable
        random_shocks = np.random.normal(0, 1, size=(num_trading_days, num_assets))
        daily_returns = mean_returns.values + np.dot(random_shocks, L.T)
        
        # Calculate portfolio return for this simulation path
        portfolio_daily_returns = np.dot(daily_returns, weights_array)
        
        # Calculate the cumulative return for the entire simulation period
        final_returns.append((1 + portfolio_daily_returns).prod() - 1)
    
    # Summarize results
    results = {
        "Simulations Ran": num_simulations,
        "Time Horizon (Years)": sim_years,
        "Median Outcome (Cumulative Return)": f"{np.percentile(final_returns, 50) * 100:.2f}%",
        "95th Percentile (Best Case)": f"{np.percentile(final_returns, 95) * 100:.2f}%",
        "5th Percentile (Worst Case)": f"{np.percentile(final_returns, 5) * 100:.2f}%"
    }
    return results
