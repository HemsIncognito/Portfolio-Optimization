# quant_api/core/data_provider.py

"""
Data Provider Module for QuantPortfolio.

This module is responsible for fetching, cleaning, and preparing all financial data
required for portfolio analysis and optimization. It includes functionalities for:
- Fetching historical price data for a list of tickers.
- Aligning return series by backfilling missing history with a proxy asset.
- Converting price data to a common base currency.
"""

import pandas as pd
import numpy as np
import yfinance as yf
from typing import List, Dict

def get_aligned_returns(
    tickers: List[str], 
    start_date: str, 
    end_date: str, 
    proxy_ticker: str = '^NSEI'
) -> pd.DataFrame:
    """
    Fetches daily returns for tickers and aligns them to a common start date.
    """
    all_tickers = list(set(tickers + [proxy_ticker]))
    
    try:
        prices = yf.download(all_tickers, start=start_date, end=end_date, progress=False)['Close']
        # print(f"[DEBUG] Downloaded prices shape: {prices.shape}")
        # print(f"[DEBUG] Price sample:\n{prices.head()}")
        if prices.empty:
            raise ValueError("No data downloaded. Check tickers and date range.")
    except Exception as e:
        print(f"[ERROR] Error downloading data: {e}")
        return pd.DataFrame()

    # Clean missing values
    prices = prices.apply(pd.to_numeric, errors='coerce')
    print(f"[DEBUG] Prices before fillna - any NaN? {prices.isna().any().any()}")
    prices.ffill(inplace=True)
    prices.bfill(inplace=True)

    # Compute returns
    returns = prices.pct_change().iloc[1:]
    # print(f"[DEBUG] Returns shape: {returns.shape}")
    # print(f"[DEBUG] Any NaN in returns? {returns.isna().any().any()}")
    # print(f"[DEBUG] Any inf in returns? {np.isinf(returns.values).any()}")
    # print(f"[DEBUG] Returns sample:\n{returns.head()}")

    # Cleanup
    returns.replace([np.inf, -np.inf], np.nan, inplace=True)
    returns.dropna(how="all", inplace=True)
    returns.fillna(0, inplace=True)

    proxy_returns = returns[proxy_ticker]
    asset_returns = returns[tickers]
    aligned_returns = pd.DataFrame(index=asset_returns.index)

    for ticker in tickers:
        ticker_returns = asset_returns[ticker]
        first_valid_index = ticker_returns.first_valid_index()
        # print(f"[DEBUG] Processing ticker: {ticker}, first_valid_index={first_valid_index}")

        if first_valid_index is None:
            print(f"[WARN] Ticker '{ticker}' has no data. Filling with proxy '{proxy_ticker}'.")
            aligned_returns[ticker] = proxy_returns
            continue

        if first_valid_index > asset_returns.index[0]:
            print(f"[INFO] Aligning history for '{ticker}' using proxy before {first_valid_index.date()}")
            new_ticker_returns = ticker_returns.copy()
            new_ticker_returns.loc[:first_valid_index] = proxy_returns.loc[:first_valid_index].fillna(0)
            aligned_returns[ticker] = new_ticker_returns.fillna(0)
        else:
            aligned_returns[ticker] = ticker_returns.fillna(0)

    aligned_returns.fillna(0, inplace=True)

    return aligned_returns


def convert_prices_to_base_currency(
    prices_df: pd.DataFrame,
    ticker_currencies: Dict[str, str],
    base_currency: str = "USD"
) -> pd.DataFrame:
    """
    Converts a DataFrame of prices in various currencies to a single base currency.

    Args:
        prices_df (pd.DataFrame): DataFrame with tickers as columns and prices as values.
        ticker_currencies (Dict[str, str]): A dictionary mapping each ticker to its currency.
        base_currency (str): The target currency code (e.g., "USD").

    Returns:
        pd.DataFrame: A DataFrame with all prices converted to the base currency.
    """
    converted_prices = prices_df.copy()
    unique_currencies = set(ticker_currencies.values())

    for currency in unique_currencies:
        if currency.upper() == base_currency.upper():
            continue

        forex_ticker = f"{currency.upper()}{base_currency.upper()}=X"
        
        try:
            exchange_rates = yf.download(forex_ticker, start=prices_df.index.min(), end=prices_df.index.max(), progress=False)['Close']
            if exchange_rates.empty:
                raise ValueError(f"Could not fetch exchange rates for {forex_ticker}")
        except Exception as e:
            print(f"Warning: Could not fetch exchange rate for {forex_ticker}. Skipping conversion for {currency}. Error: {e}")
            continue
            
        tickers_in_currency = [ticker for ticker, curr in ticker_currencies.items() if curr == currency]
        
        # Multiply prices by the daily exchange rate, forward-filling missing forex dates (weekends)
        converted_prices[tickers_in_currency] = converted_prices[tickers_in_currency].multiply(
            exchange_rates.reindex(converted_prices.index, method='ffill'), 
            axis=0
        )
        
    return converted_prices.dropna(axis=1, how='all')