# client_example.py
import requests
import json

# Your API endpoint
API_URL = "http://localhost:8000/api/v1/optimize"
API_KEY = "pro_key_456"  # Your API key

# Batch parameters
payload = {
    "temperature": 45.0,
    "pressure": 0.8,
    "motor_speed": 800,
    "humidity": 30.0,
    "compression_force": 12.0,
    "vibration": 0.2
}

# Make the request
response = requests.post(
    API_URL,
    json=payload,
    headers={
        "X-API-Key": API_KEY,
        "Content-Type": "application/json"
    }
)

if response.status_code == 200:
    result = response.json()
    print(f"✅ Optimization successful!")
    print(f"Predicted Hardness: {result['predicted_hardness']:.1f} N")
    print(f"Failure Probability: {result['failure_probability']*100:.1f}%")
    print(f"API Tier: {result['api_tier']}")
    print(f"Remaining Requests: {result['remaining_requests']}")
else:
    print(f"❌ Error: {response.status_code}")
    print(response.json())