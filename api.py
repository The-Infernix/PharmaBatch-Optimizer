# api.py
from fastapi import FastAPI, HTTPException, Depends, Header
from fastapi.security import APIKeyHeader
from pydantic import BaseModel, Field
from typing import Dict, List, Optional
import joblib
import os
import secrets
from datetime import datetime, timedelta
import uvicorn
from dotenv import load_dotenv

# Load environment variables
load_dotenv()

# Import your existing modules
from optimization_engine import OptimizationEngine
from failure_predictor import FailurePredictor
from golden_batch import GoldenBatchIdentifier
from model_trainer import ModelTrainer
from data_processor import DataProcessor

# ============================================
# 1️⃣ API KEY AUTHENTICATION SETUP
# ============================================

# Simple in-memory API key store (use database in production)
API_KEYS = {
    "free_tier": {
        "key": os.getenv("FREE_API_KEY", "free_key_123"),
        "rate_limit": 100,  # requests per day
        "tier": "free"
    },
    "pro_tier": {
        "key": os.getenv("PRO_API_KEY", "pro_key_456"),
        "rate_limit": 10000,
        "tier": "pro"
    },
    "enterprise_tier": {
        "key": os.getenv("ENTERPRISE_API_KEY", "enterprise_key_789"),
        "rate_limit": 100000,
        "tier": "enterprise"
    }
}

# Track usage (simple in-memory - use Redis in production)
usage_tracker = {}

# API Key header scheme
api_key_header = APIKeyHeader(name="X-API-Key", auto_error=True)

async def verify_api_key(api_key: str = Depends(api_key_header)):
    """Verify API key and check rate limits"""
    
    # Find the key in our store
    user = None
    for tier, data in API_KEYS.items():
        if data["key"] == api_key:
            user = data
            break
    
    if not user:
        raise HTTPException(
            status_code=403,
            detail="Invalid API Key"
        )
    
    # Check rate limit (simple daily counter)
    today = datetime.now().strftime("%Y-%m-%d")
    key_id = api_key[-4:]  # Use last 4 chars as identifier
    
    if key_id not in usage_tracker:
        usage_tracker[key_id] = {}
    
    if today not in usage_tracker[key_id]:
        usage_tracker[key_id][today] = 0
    
    if usage_tracker[key_id][today] >= user["rate_limit"]:
        raise HTTPException(
            status_code=429,
            detail=f"Rate limit exceeded. Max {user['rate_limit']} requests per day"
        )
    
    # Increment usage
    usage_tracker[key_id][today] += 1
    
    return {
        "api_key": api_key,
        "tier": user["tier"],
        "remaining": user["rate_limit"] - usage_tracker[key_id][today]
    }

# ============================================
# 2️⃣ LOAD YOUR MODELS
# ============================================

# Load your trained models and data
def load_models():
    """Load your trained models from disk"""
    processor = DataProcessor()
    trainer = ModelTrainer()
    
    # Load models
    trainer.load_models('models/')
    
    # Load golden batch (you'd store this in a database)
    golden_batch = {
        'batch_id': 'G001',
        'parameters': {},  # Your golden batch parameters
        'outcomes': {}      # Your golden batch outcomes
    }
    
    # Load feature columns (you'd store these)
    feature_cols = ['Temperature_C', 'Pressure_Bar', 'Motor_Speed_RPM', 
                   'Humidity_Percent', 'Compression_Force_kN']
    
    return trainer, golden_batch, feature_cols

# Load models at startup
trainer, golden_batch, feature_cols = load_models()

# Initialize engines
opt_engine = OptimizationEngine(trainer.models, golden_batch, feature_cols)

# ============================================
# 3️⃣ PYDANTIC MODELS (Request/Response)
# ============================================

class OptimizationRequest(BaseModel):
    """Request model for optimization endpoint"""
    temperature: float = Field(..., description="Temperature in °C", ge=20, le=100)
    pressure: float = Field(..., description="Pressure in Bar", ge=0.1, le=5.0)
    motor_speed: float = Field(..., description="Motor Speed in RPM", ge=100, le=3000)
    humidity: Optional[float] = Field(50.0, description="Humidity in %", ge=10, le=90)
    compression_force: Optional[float] = Field(15.0, description="Compression Force in kN", ge=1, le=50)
    vibration: Optional[float] = Field(0.5, description="Vibration in mm/s", ge=0, le=3)
    
    class Config:
        json_schema_extra = {
            "example": {
                "temperature": 45.0,
                "pressure": 0.8,
                "motor_speed": 800,
                "humidity": 30.0,
                "compression_force": 12.0,
                "vibration": 0.2
            }
        }

class OptimizationResponse(BaseModel):
    """Response model for optimization endpoint"""
    request_id: str
    timestamp: str
    predicted_hardness: float
    predicted_friability: float
    predicted_disintegration: float
    overall_health: float
    failure_probability: float
    recommendations: List[Dict]
    energy_savings: Optional[Dict]
    api_tier: str
    remaining_requests: int

class BatchComparisonRequest(BaseModel):
    """Compare two batches"""
    batch1_params: Dict
    batch2_params: Dict

class HealthResponse(BaseModel):
    """Health check response"""
    status: str
    version: str
    timestamp: str
    models_loaded: bool

# ============================================
# 4️⃣ FASTAPI APP
# ============================================

app = FastAPI(
    title="🏭 Manufacturing Optimization API",
    description="AI-powered API for manufacturing batch optimization and failure prediction",
    version="1.0.0",
    docs_url="/docs",
    redoc_url="/redoc"
)

# ============================================
# 5️⃣ API ENDPOINTS
# ============================================

@app.get("/", tags=["Root"])
async def root():
    """API root with links to documentation"""
    return {
        "message": "🏭 Manufacturing Optimization API",
        "docs": "/docs",
        "redoc": "/redoc",
        "endpoints": {
            "health": "/health",
            "optimize": "/api/v1/optimize",
            "predict_failure": "/api/v1/predict-failure",
            "compare_batches": "/api/v1/compare"
        }
    }

@app.get("/health", response_model=HealthResponse, tags=["Health"])
async def health_check():
    """Health check endpoint (public, no API key needed)"""
    return {
        "status": "healthy",
        "version": "1.0.0",
        "timestamp": datetime.now().isoformat(),
        "models_loaded": True
    }

@app.post("/api/v1/optimize", 
          response_model=OptimizationResponse,
          tags=["Optimization"])
async def optimize_batch(
    request: OptimizationRequest,
    auth_info: Dict = Depends(verify_api_key)
):
    """
    Optimize batch parameters and get predictions
    
    Requires API key in header: X-API-Key: your_api_key_here
    """
    
    # Convert request to parameters dict
    params = {
        'Temperature_C': request.temperature,
        'Pressure_Bar': request.pressure,
        'Motor_Speed_RPM': request.motor_speed,
        'Humidity_Percent': request.humidity,
        'Compression_Force_kN': request.compression_force,
        'Vibration_mm_s': request.vibration
    }
    
    # Get optimization results
    result = opt_engine.generate_recommendations(params)
    
    # Generate unique request ID
    request_id = secrets.token_hex(8)
    
    return {
        "request_id": request_id,
        "timestamp": datetime.now().isoformat(),
        "predicted_hardness": result['predicted_performance'].get('Hardness', 0),
        "predicted_friability": result['predicted_performance'].get('Friability', 0),
        "predicted_disintegration": result['predicted_performance'].get('Disintegration_Time', 0),
        "overall_health": result.get('optimization_result', {}).get('overall_health', 0),
        "failure_probability": result.get('optimization_result', {}).get('failure_probability', 0),
        "recommendations": result['recommended_adjustments'],
        "energy_savings": result.get('energy_savings_estimate'),
        "api_tier": auth_info['tier'],
        "remaining_requests": auth_info['remaining']
    }

@app.post("/api/v1/predict-failure", tags=["Failure Prediction"])
async def predict_failure(
    request: OptimizationRequest,
    hours: int = 168,
    auth_info: Dict = Depends(verify_api_key)
):
    """
    Predict failure probability over specified time period
    """
    params = {
        'Temperature_C': request.temperature,
        'Pressure_Bar': request.pressure,
        'Motor_Speed_RPM': request.motor_speed,
        'Humidity_Percent': request.humidity,
        'Compression_Force_kN': request.compression_force,
        'Vibration_mm_s': request.vibration
    }
    
    # Initialize failure predictor
    # You'd need to pass your historical data here
    predictor = FailurePredictor(trainer.models, golden_batch, feature_cols, None)
    
    predictions = predictor.predict_failure_probability(params, hours)
    
    return {
        "request_id": secrets.token_hex(8),
        "timestamp": datetime.now().isoformat(),
        "overall_health": predictions['overall_health'],
        "failure_probability": predictions['overall_failure_probability'],
        "time_to_failure": predictions['time_to_failure_hours'],
        "warnings": predictions['warnings'],
        "api_tier": auth_info['tier'],
        "remaining_requests": auth_info['remaining']
    }

@app.get("/api/v1/usage", tags=["Account"])
async def get_usage(auth_info: Dict = Depends(verify_api_key)):
    """Get your current API usage statistics"""
    return {
        "tier": auth_info['tier'],
        "remaining_today": auth_info['remaining'],
        "reset_time": "midnight UTC"
    }

# ============================================
# 6️⃣ RUN THE API
# ============================================

if __name__ == "__main__":
    uvicorn.run(
        "api:app",
        host="0.0.0.0",
        port=8000,
        reload=True
    )