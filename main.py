# main.py

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from quant_api.routers import portfolio_router

# Initialize the FastAPI app
app = FastAPI(
    title="QuantPortfolio API",
    description="A high-performance portfolio optimization and risk analysis engine.",
    version="1.0.0"
)

# Configure CORS (Cross-Origin Resource Sharing)
# This is crucial to allow the Streamlit dashboard (on a different port)
# to communicate with this API.
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],  # Allow all origins for simplicity, can be restricted
    allow_credentials=True,
    allow_methods=["*"],  # Allow all methods
    allow_headers=["*"],  # Allow all headers
)

# Include the portfolio analysis router
app.include_router(portfolio_router.router, prefix="/api/v1", tags=["Portfolio Analysis"])

@app.get("/", tags=["Root"])
async def read_root():
    """A simple welcome message."""
    return {"message": "Welcome to the QuantPortfolio API!"}