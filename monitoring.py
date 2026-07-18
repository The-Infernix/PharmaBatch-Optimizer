# monitoring.py
from prometheus_client import Counter, Histogram, Gauge, generate_latest
from fastapi import Response
import time

# Metrics
REQUESTS = Counter('api_requests_total', 'Total API requests', ['endpoint', 'tier'])
RESPONSE_TIME = Histogram('api_response_time_seconds', 'API response time', ['endpoint'])
ACTIVE_KEYS = Gauge('active_api_keys', 'Number of active API keys')
PREDICTIONS = Counter('predictions_total', 'Total predictions made', ['model'])

@app.get("/metrics")
async def get_metrics():
    """Prometheus metrics endpoint"""
    return Response(content=generate_latest(), media_type="text/plain")

# Middleware for metrics
@app.middleware("http")
async def metrics_middleware(request, call_next):
    start_time = time.time()
    
    response = await call_next(request)
    
    # Record metrics
    duration = time.time() - start_time
    endpoint = request.url.path
    tier = request.headers.get("X-API-Tier", "unknown")
    
    REQUESTS.labels(endpoint=endpoint, tier=tier).inc()
    RESPONSE_TIME.labels(endpoint=endpoint).observe(duration)
    
    return response