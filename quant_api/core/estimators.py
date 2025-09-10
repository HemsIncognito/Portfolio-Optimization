# quant_api/core/estimators.py
"""
Financial Estimators Module.

Replaced functions include robust logging and safe fallbacks for covariance
calculations to avoid overflow / inf / too-large-for-float64 errors.
"""

import pandas as pd
import numpy as np
from pypfopt import risk_models

def calculate_expected_returns(
    asset_returns: pd.DataFrame,
    risk_free_rate: float = 0.07,
    trading_days: int = 252
) -> pd.Series:
    """
    Calculates the annual expected returns using a simple annualized mean.
    Adds guards against inf/NaN and extremely large values.
    """
    # ensure float dtype
    asset_returns = asset_returns.astype(float)

    # clip extreme returns (defensive). This prevents occasional erroneous huge returns.
    clip_limit = 1.0  # 100% daily move — adjust if needed
    if np.isfinite(asset_returns.values).all() is False:
        print("[WARN] asset_returns contains non-finite values before clipping.")
    asset_returns = asset_returns.clip(lower=-clip_limit, upper=clip_limit)

    # Calculate mean daily return and annualize it
    daily_mean = asset_returns.mean()
    annualized_returns = daily_mean * trading_days

    # Replace any inf/nan and clip to reasonable range
    annualized_returns = annualized_returns.replace([np.inf, -np.inf], np.nan).fillna(0.0)
    annualized_returns = annualized_returns.clip(lower=-10.0, upper=10.0)  # extremely conservative cap

    print("[DEBUG] calculate_expected_returns -> head:\n", annualized_returns.head())
    return annualized_returns


def calculate_robust_covariance(
    asset_returns: pd.DataFrame,
    trading_days: int = 252
) -> pd.DataFrame:
    """
    Calculates the annualized covariance matrix using Ledoit-Wolf shrinkage,
    but with robust guards and a safe fallback in case PyPortfolioOpt produces
    extreme / non-finite values.
    """
    # ensure float dtype and clip extremes (defensive)
    asset_returns = asset_returns.astype(float)
    asset_returns = asset_returns.clip(lower=-1.0, upper=1.0)  # 100% daily cap

    # Try ledroit_wolf with a try/except and validation afterwards
    try:
        shrunk_covariance = risk_models.CovarianceShrinkage(
            asset_returns,
            frequency=trading_days
        ).ledoit_wolf()

        print("[DEBUG] shrunk_covariance (raw) stats: min=%s max=%s mean=%s" %
              (np.nanmin(shrunk_covariance.values), np.nanmax(shrunk_covariance.values),
               np.nanmean(shrunk_covariance.values)))
    except Exception as e:
        print(f"[ERROR] ledroit_wolf failed: {e}. Falling back to sample covariance.")
        shrunk_covariance = None

    # Validate result
    def covariance_is_valid(mat: pd.DataFrame) -> bool:
        if mat is None:
            return False
        vals = mat.values
        if np.isnan(vals).any() or np.isinf(vals).any():
            return False
        # check for absurd magnitudes
        if np.abs(vals).max() > 1e12:
            return False
        return True

    if not covariance_is_valid(shrunk_covariance):
        # Fallback: sample covariance annualized + ridge
        print("[WARN] Shrunk covariance invalid. Using sample covariance fallback with ridge regularization.")
        cov = asset_returns.cov() * trading_days
        # Add ridge to diagonal proportional to median variance
        diag_ridge = max(1e-6, np.median(np.diag(cov)) * 1e-3)
        cov += np.eye(len(cov)) * diag_ridge
        shrunk_covariance = cov

    # Final safety clamp: ensure finite and not ridiculously large
    shrunk_covariance = shrunk_covariance.replace([np.inf, -np.inf], np.nan).fillna(0.0)
    max_allowed = 1e8
    if np.abs(shrunk_covariance.values).max() > max_allowed:
        print("[WARN] Covariance entries exceed max_allowed; scaling down.")
        shrunk_covariance = shrunk_covariance / np.abs(shrunk_covariance.values).max() * max_allowed

    # Make sure DataFrame index/columns are preserved and dtype float64
    shrunk_covariance = pd.DataFrame(shrunk_covariance, index=asset_returns.columns, columns=asset_returns.columns).astype(np.float64)

    print("[DEBUG] Final covariance matrix stats: min=%s max=%s mean=%s" %
          (np.nanmin(shrunk_covariance.values), np.nanmax(shrunk_covariance.values),
           np.nanmean(shrunk_covariance.values)))
    return shrunk_covariance
