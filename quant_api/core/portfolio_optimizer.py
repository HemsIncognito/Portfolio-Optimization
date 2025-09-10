"""
Portfolio Optimization Module.

This module contains functions for calculating optimal portfolio weights based on
different financial theories, including Mean-Variance Optimization (MPT),
Hierarchical Risk Parity (HRP), and the Black-Litterman model.
"""

import pandas as pd
import numpy as np
import logging
from pypfopt import EfficientFrontier, HRPOpt, risk_models, BlackLittermanModel
from typing import Dict, List
from . import risk_analyzer

logger = logging.getLogger(__name__)


# -----------------------
# Input Validation Helper
# -----------------------
def _validate_inputs(expected_returns: pd.Series, cov_matrix: pd.DataFrame) -> None:
    """Validate expected_returns and cov_matrix before optimization."""
    if expected_returns.isna().any():
        raise ValueError("NaN in expected_returns")

    if not np.isfinite(expected_returns.values).all():
        raise ValueError("Non-finite values in expected_returns")

    if cov_matrix.isna().any().any():
        raise ValueError("NaN in covariance matrix")

    if not np.isfinite(cov_matrix.values).all():
        raise ValueError("Non-finite values in covariance matrix")

    if not cov_matrix.equals(cov_matrix.T):
        logger.warning("Covariance matrix not symmetric, symmetrizing...")
        cov_matrix[:] = (cov_matrix + cov_matrix.T) / 2


# -----------------------
# Mean-Variance Optimization
# -----------------------
def optimize_mpt_sharpe(
    returns: pd.DataFrame,
    expected_returns: pd.Series,
    cov_matrix: pd.DataFrame,
    risk_free_rate: float = 0.07,
    weight_cap: float = 0.30
) -> Dict:
    """
    Performs Mean-Variance Optimization to find the portfolio that maximizes the Sharpe Ratio.
    """
    _validate_inputs(expected_returns, cov_matrix)

    ef = EfficientFrontier(expected_returns, cov_matrix)
    ef.add_constraint(lambda w: w <= weight_cap)
    ef.max_sharpe(risk_free_rate=risk_free_rate)
    cleaned_weights = ef.clean_weights()
    exp_ret, vol, sharpe = ef.portfolio_performance(risk_free_rate=risk_free_rate)

    portfolio_returns = (returns * pd.Series(cleaned_weights)).sum(axis=1)
    performance_metrics = risk_analyzer.calculate_performance_metrics(portfolio_returns)

    # Calculate points for the efficient frontier plot
    frontier_points = []
    for target_return in np.linspace(expected_returns.min(), expected_returns.max(), 50):
        try:
            ef_clone = EfficientFrontier(expected_returns, cov_matrix)
            ef_clone.add_constraint(lambda w: w <= weight_cap)
            ef_clone.efficient_return(target_return)
            ret, vol_p, _ = ef_clone.portfolio_performance(risk_free_rate)
            frontier_points.append({"return": ret, "volatility": vol_p})
        except ValueError:
            continue


    return {
        "strategy": f"Mean-Variance (Max Sharpe, {weight_cap:.0%} Weight Cap)",
        "weights": cleaned_weights,
        "expected_performance": {
            "Expected Annual Return": exp_ret, 
            "Annual Volatility": vol, 
            "Sharpe Ratio": sharpe
        },
        "backtest_performance": performance_metrics,
        "frontier_points": frontier_points
    }


# -----------------------
# Hierarchical Risk Parity
# -----------------------
def optimize_hrp(returns: pd.DataFrame) -> Dict:
    """
    Performs Hierarchical Risk Parity (HRP) optimization.
    """
    if returns.isna().any().any():
        raise ValueError("NaN in returns for HRP")

    if not np.isfinite(returns.values).all():
        raise ValueError("Non-finite values in returns for HRP")

    hrp = HRPOpt(returns)
    hrp.optimize()
    cleaned_weights = hrp.clean_weights()

    portfolio_returns = (returns * pd.Series(cleaned_weights)).sum(axis=1)
    performance_metrics = risk_analyzer.calculate_performance_metrics(portfolio_returns)

    return {
        "strategy": "Hierarchical Risk Parity",
        "weights": cleaned_weights,
        "backtest_performance": performance_metrics
    }


# -----------------------
# Black-Litterman Optimization
# -----------------------
def optimize_black_litterman(
    returns: pd.DataFrame,
    cov_matrix: pd.DataFrame,
    market_caps: Dict[str, float],
    views: Dict[str, float],
    confidences: List[float],
    risk_aversion: float = 2.5,
    risk_free_rate: float = 0.07,
) -> Dict:
    """
    Performs Black-Litterman optimization with robust checks for views and confidences.
    """
    _validate_inputs(pd.Series(market_caps), cov_matrix)

    # --- NEW: Robust check for confidences ---
    # Only use the Idzorek method if confidences are provided and match the number of views.
    use_idzorek = confidences and views and len(confidences) == len(views)
    if confidences and not use_idzorek:
        logger.warning("Number of confidences does not match number of views. Ignoring confidences.")

    bl = BlackLittermanModel(
        cov_matrix,
        pi="market",
        market_caps=pd.Series(market_caps),
        absolute_views=views if views else None,
        # Only set omega if we have valid confidences
        omega="idzorek" if use_idzorek else None,
        # Only pass confidences if we are using the Idzorek method
        view_confidences=confidences if use_idzorek else None,
        risk_aversion=risk_aversion,
    )

    # Posterior expected returns
    bl_returns = bl.bl_returns()
    logger.debug("Black-Litterman posterior returns:\n%s", bl_returns)

    # Optimize with EF
    ef = EfficientFrontier(bl_returns, cov_matrix)
    ef.max_sharpe(risk_free_rate=risk_free_rate)
    cleaned_weights = ef.clean_weights()

    exp_ret, vol, sharpe = ef.portfolio_performance(risk_free_rate=risk_free_rate)

    portfolio_returns = (returns * pd.Series(cleaned_weights)).sum(axis=1)
    performance_metrics = risk_analyzer.calculate_performance_metrics(portfolio_returns)

    return {
        "strategy": "Black-Litterman (FinSight views)",
        "weights": cleaned_weights,
        "expected_performance": {
            "Expected Annual Return": exp_ret,
            "Annual Volatility": vol,
            "Sharpe Ratio": sharpe,
        },
        "backtest_performance": performance_metrics,
        "posterior_returns": bl_returns.to_dict(),
    }