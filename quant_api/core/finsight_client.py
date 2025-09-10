# quant_api/services/finsight_client.py

import requests
import os
from dotenv import load_dotenv
from typing import List, Dict, Tuple

# Load environment variables from the project's root .env file
load_dotenv()

class FinSightClient:
    """
    A client service to interact with the FinSight API and translate its
    signals into quantitative views for the Black-Litterman model.
    """
    def __init__(self, api_url: str = "http://127.0.0.1:8000"):
        # The endpoint for FinSight is /stocks/analyze
        self.api_url = f"{api_url}/stocks/analyze"
        self.api_key = os.getenv("FINSIGHT_API_KEY")
        if not self.api_key:
            raise ValueError("FINSIGHT_API_KEY not found in environment variables.")

    def _get_country_from_ticker(self, ticker: str) -> str:
        """A simple helper to infer country from ticker suffix."""
        if ticker.endswith(".NS"): return "IN"
        if ticker.endswith(".HK"): return "HK"
        # Default to US for tickers without a clear suffix
        return "US"

    def get_black_litterman_views(self, tickers: List[str]) -> Tuple[Dict[str, float], List[float]]:
        """
        Calls the FinSight API for each ticker and converts the recommendations
        into Black-Litterman views and confidences.
        """
        print("--- Calling FinSight API to get AI-driven views... ---")
        
        # Prepare the headers for authentication
        headers = {
            "X-API-KEY": self.api_key,
            "Content-Type": "application/json"
        }
        
        views = {}
        confidences = []
        
        # Define the expected outperformance/underperformance for signals
        # A "Buy" signal is a view that the stock will outperform the market by 5%
        VIEW_STRENGTH = 0.05 

        for ticker in tickers:
            try:
                payload = {
                    "ticker": ticker,
                    "country": self._get_country_from_ticker(ticker)
                }
                # Make the REAL API call with authentication headers
                response = requests.post(self.api_url, json=payload, headers=headers, timeout=300)
                response.raise_for_status() # Raise an exception for bad status codes (like 403 Forbidden)
                data = response.json()

                recommendation = data['final_recommendation']
                confidence = data['recommendation_confidence']

                if recommendation == "Buy":
                    views[ticker] = VIEW_STRENGTH
                    confidences.append(confidence)
                    print(f"  - View for {ticker}: Buy (Outperform by {VIEW_STRENGTH:.0%}), Confidence: {confidence:.0%}")
                elif recommendation == "Sell":
                    views[ticker] = -VIEW_STRENGTH
                    confidences.append(confidence)
                    print(f"  - View for {ticker}: Sell (Underperform by {VIEW_STRENGTH:.0%}), Confidence: {confidence:.0%}")
                # "Hold" signals are treated as having no strong view and are omitted

            except requests.exceptions.RequestException as e:
                print(f"  - Warning: Could not get FinSight view for {ticker}. Error: {e}")
        
        return views, confidences

# Create a single, importable instance for easy use across the application
fin_client = FinSightClient()