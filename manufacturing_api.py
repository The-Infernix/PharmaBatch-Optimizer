# manufacturing_api.py
from fastapi import FastAPI, HTTPException, Depends, Header
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from typing import Optional, Dict, List
import secrets
import sqlite3
import hashlib
from datetime import datetime, timedelta
import uvicorn
import os

# ============================================
# DATABASE SETUP
# ============================================

def init_db():
    """Initialize SQLite database for API keys"""
    conn = sqlite3.connect('api_keys.db')
    cursor = conn.cursor()
    
    # Create API keys table
    cursor.execute('''
        CREATE TABLE IF NOT EXISTS api_keys (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            api_key TEXT UNIQUE NOT NULL,
            name TEXT NOT NULL,
            email TEXT NOT NULL,
            tier TEXT DEFAULT 'free',
            rate_limit INTEGER DEFAULT 100,
            created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
            expires_at TIMESTAMP,
            last_used TIMESTAMP,
            is_active BOOLEAN DEFAULT 1,
            total_requests INTEGER DEFAULT 0
        )
    ''')
    
    # Create usage logs table
    cursor.execute('''
        CREATE TABLE IF NOT EXISTS usage_logs (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            api_key TEXT,
            endpoint TEXT,
            timestamp TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
            status_code INTEGER,
            response_time REAL
        )
    ''')
    
    conn.commit()
    conn.close()

# Initialize database
init_db()

# ============================================
# FASTAPI APP
# ============================================

app = FastAPI(
    title="🏭 Manufacturing Optimization API",
    description="API for batch optimization and failure prediction",
    version="1.0.0"
)

# Add CORS middleware
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

# ============================================
# PYDANTIC MODELS
# ============================================

class APIKeyRequest(BaseModel):
    name: str
    email: str
    tier: str = "free"

class APIKeyResponse(BaseModel):
    api_key: str
    name: str
    email: str
    tier: str
    rate_limit: int
    created_at: str
    expires_at: str

class OptimizationRequest(BaseModel):
    temperature: float
    pressure: float
    motor_speed: float
    humidity: Optional[float] = 30.0
    compression_force: Optional[float] = 12.0
    vibration: Optional[float] = 0.2

class OptimizationResponse(BaseModel):
    predicted_hardness: float
    predicted_friability: float
    predicted_disintegration: float
    overall_health: float
    failure_probability: float
    recommendations: List[Dict]
    timestamp: str

# ============================================
# DATABASE FUNCTIONS
# ============================================

def generate_api_key():
    """Generate a unique API key"""
    return f"mk_{secrets.token_urlsafe(32)}"

def save_api_key_to_db(name, email, tier='free'):
    """Save new API key to database"""
    conn = sqlite3.connect('api_keys.db')
    cursor = conn.cursor()
    
    api_key = generate_api_key()
    rate_limits = {'free': 100, 'pro': 10000, 'enterprise': 100000}
    expires_at = datetime.now() + timedelta(days=30)
    
    try:
        cursor.execute('''
            INSERT INTO api_keys (api_key, name, email, tier, rate_limit, expires_at)
            VALUES (?, ?, ?, ?, ?, ?)
        ''', (api_key, name, email, tier, rate_limits.get(tier, 100), expires_at))
        
        conn.commit()
        
        # Get created_at
        cursor.execute('SELECT created_at FROM api_keys WHERE api_key = ?', (api_key,))
        created_at = cursor.fetchone()[0]
        
        return {
            'api_key': api_key,
            'name': name,
            'email': email,
            'tier': tier,
            'rate_limit': rate_limits.get(tier, 100),
            'created_at': created_at,
            'expires_at': expires_at.strftime('%Y-%m-%d %H:%M:%S')
        }
    except Exception as e:
        print(f"Error saving API key: {e}")
        return None
    finally:
        conn.close()

def verify_api_key(api_key: str):
    """Verify API key and return key info"""
    conn = sqlite3.connect('api_keys.db')
    cursor = conn.cursor()
    
    cursor.execute('''
        SELECT api_key, name, email, tier, rate_limit, expires_at, is_active, total_requests
        FROM api_keys WHERE api_key = ? AND is_active = 1
    ''', (api_key,))
    
    result = cursor.fetchone()
    conn.close()
    
    if not result:
        return None
    
    # FIX: Handle both with and without milliseconds
    expires_at_str = result[5]
    try:
        # Try parsing with milliseconds first
        expires_at = datetime.strptime(expires_at_str, '%Y-%m-%d %H:%M:%S.%f')
    except ValueError:
        try:
            # Fall back to without milliseconds
            expires_at = datetime.strptime(expires_at_str, '%Y-%m-%d %H:%M:%S')
        except ValueError:
            # If all else fails, return None
            print(f"❌ Could not parse date: {expires_at_str}")
            return None
    
    if expires_at < datetime.now():
        return None
    
    # Check rate limit
    today_count = get_today_usage(api_key)
    if today_count >= result[4]:  # rate_limit
        return None
    
    return {
        'api_key': result[0],
        'name': result[1],
        'email': result[2],
        'tier': result[3],
        'rate_limit': result[4],
        'remaining': result[4] - today_count
    }
def get_today_usage(api_key):
    """Get today's API usage count"""
    conn = sqlite3.connect('api_keys.db')
    cursor = conn.cursor()
    
    today = datetime.now().strftime('%Y-%m-%d')
    cursor.execute('''
        SELECT COUNT(*) FROM usage_logs 
        WHERE api_key = ? AND DATE(timestamp) = ?
    ''', (api_key, today))
    
    count = cursor.fetchone()[0]
    conn.close()
    return count

def log_api_usage(api_key, endpoint, status_code, response_time):
    """Log API usage"""
    conn = sqlite3.connect('api_keys.db')
    cursor = conn.cursor()
    
    cursor.execute('''
        INSERT INTO usage_logs (api_key, endpoint, status_code, response_time)
        VALUES (?, ?, ?, ?)
    ''', (api_key, endpoint, status_code, response_time))
    
    # Update total requests
    cursor.execute('''
        UPDATE api_keys SET total_requests = total_requests + 1, last_used = ?
        WHERE api_key = ?
    ''', (datetime.now(), api_key))
    
    conn.commit()
    conn.close()

# ============================================
# API ENDPOINTS
# ============================================

@app.get("/")
async def root():
    return {
        "message": "🏭 Manufacturing Optimization API",
        "version": "1.0.0",
        "endpoints": {
            "health": "/health",
            "docs": "/docs",
            "generate_key": "/api/v1/generate-key (POST)",
            "optimize": "/api/v1/optimize (POST)"
        }
    }

@app.get("/health")
async def health_check():
    return {
        "status": "healthy",
        "timestamp": datetime.now().isoformat(),
        "database": "connected"
    }

@app.post("/api/v1/generate-key", response_model=APIKeyResponse)
async def generate_new_api_key(request: APIKeyRequest):
    """Generate a new API key (called from Streamlit)"""
    result = save_api_key_to_db(request.name, request.email, request.tier)
    
    if not result:
        raise HTTPException(status_code=500, detail="Failed to generate API key")
    
    return result

@app.get("/api/v1/validate-key")
async def validate_api_key(api_key: str = Header(..., alias="X-API-Key")):
    """Validate an API key"""
    key_info = verify_api_key(api_key)
    
    if not key_info:
        raise HTTPException(status_code=403, detail="Invalid or expired API key")
    
    return {
        "valid": True,
        "tier": key_info['tier'],
        "remaining": key_info['remaining']
    }

@app.post("/api/v1/optimize", response_model=OptimizationResponse)
async def optimize_batch(
    request: OptimizationRequest,
    api_key: str = Header(..., alias="X-API-Key")
):
    """Optimize batch parameters (requires valid API key)"""
    import time
    start_time = time.time()
    
    # Verify API key
    key_info = verify_api_key(api_key)
    if not key_info:
        raise HTTPException(status_code=403, detail="Invalid or expired API key")
    
    # Here you would call your actual optimization engine
    # For now, return sample data
    response_time = time.time() - start_time
    
    # Log usage
    log_api_usage(api_key, "/api/v1/optimize", 200, response_time)
    
    # Sample response (replace with actual model predictions)
    return {
        "predicted_hardness": 78.5,
        "predicted_friability": 1.2,
        "predicted_disintegration": 6.8,
        "overall_health": 85.0,
        "failure_probability": 0.15,
        "recommendations": [
            {
                "parameter": "Temperature",
                "action": "Decrease",
                "amount": 5.0
            }
        ],
        "timestamp": datetime.now().isoformat()
    }

# ============================================
# RUN THE API
# ============================================
if __name__ == "__main__":
    uvicorn.run(
        "manufacturing_api:app",
        host="0.0.0.0",
        port=8000,
        reload=True
    )