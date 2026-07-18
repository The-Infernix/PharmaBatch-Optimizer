# enhanced_api.py
from fastapi import FastAPI, HTTPException, Depends, BackgroundTasks
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from pydantic import BaseModel, Field
from typing import List, Optional
import pandas as pd
import numpy as np
from datetime import datetime
import asyncio
import redis
import json

from database import verify_key, UsageLog, Session
from optimization_engine import OptimizationEngine
from failure_predictor import FailurePredictor

# Redis for caching
redis_client = redis.Redis(host='localhost', port=6379, decode_responses=True)

app = FastAPI(title="🏭 Manufacturing Optimization API Pro")

# CORS for web clients
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

# ============================================
# ADVANCED REQUEST/RESPONSE MODELS
# ============================================

class BatchOptimizationRequest(BaseModel):
    temperature: float = Field(..., ge=20, le=100)
    pressure: float = Field(..., ge=0.1, le=5.0)
    motor_speed: float = Field(..., ge=100, le=3000)
    humidity: Optional[float] = 50.0
    compression_force: Optional[float] = 15.0
    vibration: Optional[float] = 0.5
    use_cache: Optional[bool] = True
    priority: Optional[str] = "normal"  # normal, high, realtime

class BatchArrayRequest(BaseModel):
    """Optimize multiple batches at once"""
    batches: List[BatchOptimizationRequest]
    parallel: Optional[bool] = True

class OptimizationResult(BaseModel):
    hardness: float
    friability: float
    disintegration: float
    confidence: float
    health_score: float

class BatchJobResponse(BaseModel):
    job_id: str
    status: str
    estimated_completion: str
    results_url: str

# ============================================
# ADVANCED ENDPOINTS
# ============================================

@app.post("/api/v2/optimize/batch", response_model=BatchJobResponse)
async def optimize_batch_async(
    request: BatchOptimizationRequest,
    background_tasks: BackgroundTasks,
    auth=Depends(verify_key)
):
    """
    Async optimization for long-running tasks
    Returns a job ID that can be polled for results
    """
    import uuid
    job_id = str(uuid.uuid4())
    
    # Store job in Redis
    job_data = {
        'status': 'processing',
        'request': request.dict(),
        'created_at': datetime.now().isoformat(),
        'user_id': auth['id']
    }
    redis_client.setex(f"job:{job_id}", 3600, json.dumps(job_data))
    
    # Process in background
    background_tasks.add_task(process_optimization_job, job_id, request, auth)
    
    return BatchJobResponse(
        job_id=job_id,
        status='processing',
        estimated_completion='30 seconds',
        results_url=f"/api/v2/jobs/{job_id}"
    )

async def process_optimization_job(job_id, request, auth):
    """Background task for optimization"""
    try:
        # Your optimization logic here
        params = {
            'Temperature_C': request.temperature,
            'Pressure_Bar': request.pressure,
            'Motor_Speed_RPM': request.motor_speed,
            'Humidity_Percent': request.humidity,
            'Compression_Force_kN': request.compression_force,
            'Vibration_mm_s': request.vibration
        }
        
        result = opt_engine.generate_recommendations(params)
        
        # Update job with results
        job_data = json.loads(redis_client.get(f"job:{job_id}"))
        job_data['status'] = 'completed'
        job_data['results'] = {
            'hardness': result['predicted_performance'].get('Hardness', 0),
            'friability': result['predicted_performance'].get('Friability', 0),
            'disintegration': result['predicted_performance'].get('Disintegration_Time', 0),
            'health_score': result.get('optimization_result', {}).get('overall_health', 0)
        }
        redis_client.setex(f"job:{job_id}", 3600, json.dumps(job_data))
        
        # Log usage
        session = Session()
        log = UsageLog(
            api_key_id=auth['id'],
            endpoint='/api/v2/optimize/batch',
            status_code=200,
            batch_id=job_id
        )
        session.add(log)
        session.commit()
        
    except Exception as e:
        job_data = json.loads(redis_client.get(f"job:{job_id}"))
        job_data['status'] = 'failed'
        job_data['error'] = str(e)
        redis_client.setex(f"job:{job_id}", 3600, json.dumps(job_data))

@app.post("/api/v2/optimize/multi")
async def optimize_multiple_batches(
    request: BatchArrayRequest,
    auth=Depends(verify_key)
):
    """
    Optimize multiple batches in parallel
    Great for scenario analysis
    """
    import asyncio
    
    async def optimize_one(batch):
        params = {
            'Temperature_C': batch.temperature,
            'Pressure_Bar': batch.pressure,
            'Motor_Speed_RPM': batch.motor_speed,
            'Humidity_Percent': batch.humidity,
            'Compression_Force_kN': batch.compression_force,
            'Vibration_mm_s': batch.vibration
        }
        result = opt_engine.generate_recommendations(params)
        return {
            'input': batch.dict(),
            'output': {
                'hardness': result['predicted_performance'].get('Hardness', 0),
                'friability': result['predicted_performance'].get('Friability', 0),
                'disintegration': result['predicted_performance'].get('Disintegration_Time', 0),
                'health_score': result.get('optimization_result', {}).get('overall_health', 0)
            }
        }
    
    if request.parallel:
        # Run in parallel
        tasks = [optimize_one(batch) for batch in request.batches]
        results = await asyncio.gather(*tasks)
    else:
        # Run sequentially
        results = []
        for batch in request.batches:
            results.append(await optimize_one(batch))
    
    return {
        'batch_count': len(results),
        'results': results,
        'api_tier': auth['tier'],
        'remaining': auth['remaining']
    }

@app.get("/api/v2/jobs/{job_id}")
async def get_job_status(job_id: str):
    """Check status of async job"""
    job_data = redis_client.get(f"job:{job_id}")
    if not job_data:
        raise HTTPException(status_code=404, detail="Job not found")
    
    return json.loads(job_data)

# ============================================
# WEBHOOKS FOR REAL-TIME UPDATES
# ============================================

class WebhookSubscription(BaseModel):
    url: str
    events: List[str]  # optimization.completed, failure.predicted, etc.
    secret: Optional[str] = None

webhook_subscriptions = {}

@app.post("/api/v2/webhooks/subscribe")
async def subscribe_webhook(
    subscription: WebhookSubscription,
    auth=Depends(verify_key)
):
    """Subscribe to webhook events"""
    webhook_id = secrets.token_urlsafe(16)
    
    # Store in Redis
    webhook_data = {
        'id': webhook_id,
        'url': subscription.url,
        'events': subscription.events,
        'secret': subscription.secret or secrets.token_urlsafe(32),
        'user_id': auth['id'],
        'created_at': datetime.now().isoformat()
    }
    redis_client.setex(f"webhook:{webhook_id}", 86400 * 30, json.dumps(webhook_data))
    
    return {
        'webhook_id': webhook_id,
        'secret': webhook_data['secret'],
        'message': 'Save this secret - you will need it to verify webhooks'
    }

async def trigger_webhook(event_type, data, user_id):
    """Trigger webhook for an event"""
    # Find matching webhooks
    for key in redis_client.scan_iter("webhook:*"):
        webhook = json.loads(redis_client.get(key))
        if webhook['user_id'] == user_id and event_type in webhook['events']:
            # Send webhook (async)
            import aiohttp
            async with aiohttp.ClientSession() as session:
                try:
                    await session.post(
                        webhook['url'],
                        json={
                            'event': event_type,
                            'timestamp': datetime.now().isoformat(),
                            'data': data
                        },
                        headers={
                            'X-Webhook-Secret': webhook['secret']
                        }
                    )
                except:
                    pass  # Log failed webhook

# ============================================
# ADMIN ENDPOINTS (for you)
# ============================================

@app.post("/admin/api-keys/generate")
async def generate_api_key(
    name: str,
    email: str,
    tier: str = 'free',
    admin_key: str = Header(...)
):
    """Generate new API keys (admin only)"""
    if admin_key != os.getenv("ADMIN_SECRET"):
        raise HTTPException(status_code=403)
    
    from database import create_api_key
    key = create_api_key(name, email, tier)
    
    return {
        'api_key': key,
        'tier': tier,
        'message': 'Save this key - it will not be shown again'
    }

@app.get("/admin/usage/stats")
async def get_usage_stats(
    days: int = 30,
    admin_key: str = Header(...)
):
    """Get usage statistics (admin only)"""
    if admin_key != os.getenv("ADMIN_SECRET"):
        raise HTTPException(status_code=403)
    
    session = Session()
    from sqlalchemy import func
    
    stats = session.query(
        UsageLog.endpoint,
        func.count(UsageLog.id).label('calls'),
        func.avg(UsageLog.response_time).label('avg_response_time')
    ).group_by(UsageLog.endpoint).all()
    
    return {
        'total_calls': sum(s[1] for s in stats),
        'breakdown': [
            {'endpoint': s[0], 'calls': s[1], 'avg_response_ms': s[2]}
            for s in stats
        ]
    }