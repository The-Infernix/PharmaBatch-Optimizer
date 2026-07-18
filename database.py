# database.py
from sqlalchemy import create_engine, Column, String, Integer, DateTime, Float, Boolean
from sqlalchemy.ext.declarative import declarative_base
from sqlalchemy.orm import sessionmaker
from datetime import datetime, timedelta
import os

Base = declarative_base()

class APIKey(Base):
    __tablename__ = 'api_keys'
    
    id = Column(Integer, primary_key=True)
    key = Column(String(64), unique=True, nullable=False)
    name = Column(String(100))
    tier = Column(String(20))  # free, pro, enterprise
    rate_limit = Column(Integer)  # requests per day
    created_at = Column(DateTime, default=datetime.utcnow)
    expires_at = Column(DateTime)
    is_active = Column(Boolean, default=True)
    email = Column(String(100))
    company = Column(String(100))
    
class UsageLog(Base):
    __tablename__ = 'usage_logs'
    
    id = Column(Integer, primary_key=True)
    api_key_id = Column(Integer)
    endpoint = Column(String(100))
    timestamp = Column(DateTime, default=datetime.utcnow)
    response_time = Column(Float)
    status_code = Column(Integer)
    batch_id = Column(String(50))

# Database setup
engine = create_engine('sqlite:///api_keys.db')
Base.metadata.create_all(engine)
Session = sessionmaker(bind=engine)

def create_api_key(name, email, tier='free'):
    """Create a new API key"""
    import secrets
    session = Session()
    
    new_key = APIKey(
        key=f"mk_{secrets.token_urlsafe(32)}",
        name=name,
        email=email,
        tier=tier,
        rate_limit={'free': 100, 'pro': 10000, 'enterprise': 100000}[tier],
        expires_at=datetime.utcnow() + timedelta(days=30)
    )
    
    session.add(new_key)
    session.commit()
    
    return new_key.key

def verify_key(api_key):
    """Verify API key and return key info"""
    session = Session()
    key_record = session.query(APIKey).filter_by(
        key=api_key, 
        is_active=True
    ).first()
    
    if not key_record:
        return None
    
    # Check expiration
    if key_record.expires_at < datetime.utcnow():
        return None
    
    # Check rate limit
    today = datetime.utcnow().date()
    usage_count = session.query(UsageLog).filter_by(
        api_key_id=key_record.id
    ).filter(
        UsageLog.timestamp >= today
    ).count()
    
    if usage_count >= key_record.rate_limit:
        return None
    
    return {
        'id': key_record.id,
        'tier': key_record.tier,
        'remaining': key_record.rate_limit - usage_count
    }