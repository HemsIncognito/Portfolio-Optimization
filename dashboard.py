# dashboard.py (Final, Feature-Rich Version)

import streamlit as st
import requests
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
from datetime import date, timedelta

# --- Page Configuration ---
st.set_page_config(page_title="QuantPortfolio Dashboard", page_icon="📊", layout="wide")

# --- API Configuration ---
API_URL = "http://127.0.0.1:8001/api/v1/portfolio/analyze"

# --- Helper Functions for Displaying Results ---
def display_portfolio_results(portfolio_data):
    """Displays the optimized portfolio allocation and performance."""
    st.subheader(f"Optimized Allocation: {portfolio_data['strategy']}")

    # --- Display FORWARD-LOOKING Metrics (The Optimizer's Goal) ---
    if "expected_performance" in portfolio_data:
        st.markdown("##### Optimizer's Target (Forward-Looking)")
        perf = portfolio_data['expected_performance']
        col1, col2, col3 = st.columns(3)
        col1.metric("Expected Annual Return", f"{perf['Expected Annual Return']*100:.2f}%")
        col2.metric("Expected Volatility", f"{perf['Annual Volatility']*100:.2f}%")
        col3.metric("Expected Sharpe Ratio", f"{perf['Sharpe Ratio']:.2f}")
    
    # --- Display HISTORICAL Metrics (The Backtest Result) ---
    st.markdown("##### Backtested Performance")
    backtest_perf = portfolio_data['backtest_performance']
    
    # Display pie chart
    weights = portfolio_data['weights']
    if weights:
        weights_df = pd.DataFrame(list(weights.items()), columns=['Ticker', 'Weight'])
        fig = px.pie(weights_df, values='Weight', names='Ticker', title='Portfolio Weights', hole=0.3)
        fig.update_traces(textinfo='percent+label', textfont_size=14)
        st.plotly_chart(fig, use_container_width=True)

    # Display all historical metrics in an expander
    with st.expander("Show All BackTesting Metrics"):
        st.dataframe(
            pd.DataFrame(list(backtest_perf.items()), columns=['Metric', 'Value']),
            use_container_width=True, hide_index=True
        )

def display_efficient_frontier(portfolio_data):
    frontier_data = portfolio_data.get("frontier_points")
    if not frontier_data:
        st.info("Efficient Frontier plot is only available for the MPT strategy.")
        return

    st.subheader("Efficient Frontier")
    perf = portfolio_data['expected_performance']   
    frontier_df = pd.DataFrame(frontier_data)

    fig = go.Figure()
    fig.add_trace(go.Scatter(
        x=frontier_df['volatility'], y=frontier_df['return'], mode='lines',
        name='Efficient Frontier', line=dict(color='skyblue', width=3)
    ))
    fig.add_trace(go.Scatter(
        x=[perf['Annual Volatility']], y=[perf['Expected Annual Return']],
        mode='markers', name='Max Sharpe Portfolio',
        marker=dict(color='red', size=12, symbol='star')
    ))
    fig.update_layout(
        title='Efficient Frontier with Optimal Portfolio',
        xaxis_title='Annual Volatility (Risk)', yaxis_title='Expected Annual Return',
        legend=dict(yanchor="top", y=0.95, xanchor="left", x=0.01)
    )
    st.plotly_chart(fig, use_container_width=True)

def display_risk_analysis(risk_data):
    """Displays the risk analysis including stress tests and simulations."""
    st.subheader("Risk Analysis")

    with st.expander("Historical Stress Tests", expanded=True):
        st.write("Performance during major market crises:")
        stress_tests = risk_data['historical_stress_tests']
        for crisis, metrics in stress_tests.items():
            st.markdown(f"**{crisis}**")
            col1, col2, col3 = st.columns(3)
            col1.metric("Cumulative Return", metrics['Cumulative Return'])
            col2.metric("Max Drawdown", metrics['Max Drawdown'])
            col3.metric("Annual Volatility", metrics['Annual Volatility'])

    with st.expander("Forward-Looking Monte Carlo Simulation"):
        st.write("Projected outcomes over a 10-year horizon based on 1000 simulations:")
        mc = risk_data['monte_carlo_simulation']
        col1, col2, col3 = st.columns(3)
        col1.metric("Best Case (95th Percentile)", mc['95th Percentile (Best Case)'])
        col2.metric("Median Outcome", mc['Median Outcome (Cumulative Return)'])
        col3.metric("Worst Case (5th Percentile)", mc['5th Percentile (Worst Case)'])

# --- Main Application UI ---
st.title("📊 QuantPortfolio Engine")
st.caption("An interactive dashboard for portfolio optimization and advanced risk analysis.")

with st.sidebar:
    st.header("1. Analysis Parameters")
    tickers_input = st.text_area("Enter Tickers (one per line)", "RELIANCE.NS\nINFY.NS\nTCS.NS\nHDFCBANK.NS\nICICIBANK.NS")
    
    end_date = date.today()
    start_date = st.date_input("Start Date", end_date - timedelta(days=5*365))
    end_date = st.date_input("End Date", end_date)

    st.header("2. Optimization Strategy")
    strategy = st.selectbox("Select Model", ("MPT", "HRP", "Black-Litterman"))
    
    st.header("3. Model Parameters")
    extra_params = {}
    
    # For MPT and Black-Litterman
    if strategy in ["MPT", "Black-Litterman"]:
        risk_free_rate = st.number_input(
            "Risk-Free Rate (%)", 
            min_value=0.0, max_value=10.0, value=2.0, step=0.5,
            help="The annualized rate of return of an investment with zero risk."
        )
        extra_params["risk_free_rate"] = risk_free_rate / 100.0

    if strategy == "MPT":
        weight_cap = st.slider("Max Weight per Asset", 0.1, 1.0, 0.3, 0.05, help="Set the maximum allocation for any single stock.")
        extra_params["weight_cap"] = weight_cap
    
    if strategy == "Black-Litterman":
        st.info("Market caps are required. Views will be fetched automatically from the FinSight.")
        st.text_area("Market Caps (JSON)", '{"RELIANCE.NS": 20e12, "TCS.NS": 14e12, "INFY.NS": 7e12, "HDFCBANK.NS": 12e12, "ICICIBANK.NS": 8e12}', key="market_caps")
    
    run_button = st.button("Run Full Analysis", type="primary", use_container_width=True)

if run_button:
    tickers = [ticker.strip().upper() for ticker in tickers_input.split('\n') if ticker.strip()]
    if not tickers:
        st.warning("Please enter at least one ticker.")
    else:
        if strategy == "Black-Litterman":
            import json
            try:
                extra_params["market_caps"] = json.loads(st.session_state.market_caps)
            except json.JSONDecodeError:
                st.error("Invalid JSON format for Market Caps.")
                st.stop()
        
        payload = {
            "tickers": tickers, "start_date": str(start_date), "end_date": str(end_date),
            "optimization_strategy": strategy, "extra_params": extra_params
        }

        with st.spinner("Running analysis... This may take a moment."):
            try:
                response = requests.post(API_URL, json=payload, timeout=300)
                response.raise_for_status()
                st.session_state['analysis_results'] = response.json()
                st.session_state['error'] = None
            except requests.exceptions.RequestException as e:
                st.session_state['error'] = f"API Request Failed: {e}"
                st.session_state['analysis_results'] = None

if 'error' in st.session_state and st.session_state['error']:
    st.error(st.session_state['error'])

if 'analysis_results' in st.session_state and st.session_state['analysis_results']:
    results = st.session_state['analysis_results']
    st.success("Analysis Complete!")
    
    portfolio_col, analysis_col = st.columns([0.55, 0.45], gap="large")
    
    with portfolio_col:
        display_portfolio_results(results['optimized_portfolio'])
        
    with analysis_col:
        # Check if frontier data exists to decide what to plot
        if "frontier_points" in results['optimized_portfolio'] and results['optimized_portfolio']['frontier_points']:
            display_efficient_frontier(results['optimized_portfolio'])
        else:
            # For other models, display risk analysis
            st.subheader("Risk Analysis")
            mc_data = results['risk_analysis']['monte_carlo_simulation']
            st.write(f"**Forward-Looking Monte Carlo Simulation ({mc_data['Time Horizon (Years)']} Years):**")
            col1, col2, col3 = st.columns(3)
            col1.metric("Best Case", mc_data['95th Percentile (Best Case)'])
            col2.metric("Median Case", mc_data['Median Outcome (Cumulative Return)'])
            col3.metric("Worst Case", mc_data['5th Percentile (Worst Case)'])
            
    st.markdown("---")
    st.subheader("Historical Stress Test Performance")
    # Display stress tests in a more compact way
    stress_tests = results['risk_analysis']['historical_stress_tests']
    cols = st.columns(len(stress_tests))
    for i, (crisis, metrics) in enumerate(stress_tests.items()):
        with cols[i]:
            st.markdown(f"**{crisis}**")
            st.metric("Cumulative Return", metrics['Cumulative Return'], delta_color="inverse")
            st.metric("Max Drawdown", metrics['Max Drawdown'], delta_color="inverse")
