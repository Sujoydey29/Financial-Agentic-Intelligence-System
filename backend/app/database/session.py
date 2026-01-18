"""Database session stub - not used, keeping for compatibility"""
from typing import Generator, Optional

class StubSession:
    """Stub database session for compatibility"""
    def __init__(self):
        pass
    
    def execute(self, *args, **kwargs):
        return None
    
    def add(self, *args, **kwargs):
        pass
    
    def commit(self):
        pass
    
    def delete(self, *args, **kwargs):
        pass
    
    def close(self):
        pass

# Stub engine
engine = None

# Stub SessionLocal for compatibility
SessionLocal = StubSession

def get_db() -> Generator[StubSession, None, None]:
    """Stub database session - returns None"""
    db = StubSession()
    try:
        yield db
    finally:
        db.close()
