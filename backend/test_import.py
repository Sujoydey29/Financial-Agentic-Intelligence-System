#!/usr/bin/env python
"""Quick import test"""
import sys

try:
    from app.services.integration_service import get_integration_manager
    print("✅ Integration service imports successfully")
    sys.exit(0)
except Exception as e:
    print(f"❌ Import failed: {e}")
    import traceback
    traceback.print_exc()
    sys.exit(1)
