#!/usr/bin/env python
"""Verify all imports work correctly"""

try:
    print("Testing imports...")
    
    # Test ingestion_agent import
    print("  ✅ ingestion_agent...", end=" ")
    from app.agents.ingestion_agent import IngestionAgent
    print("OK")
    
    # Test human_in_loop_agent import
    print("  ✅ human_in_loop_agent...", end=" ")
    from app.agents.human_in_loop_agent import HumanInLoopAgent
    print("OK")
    
    # Test core_agents import
    print("  ✅ core_agents...", end=" ")
    from app.agents.core_agents import QueryUnderstandingAgent
    print("OK")
    
    # Test query router import
    print("  ✅ query router...", end=" ")
    from app.routers.query import router as query_router
    print("OK")
    
    # Test generative_apps router import
    print("  ✅ generative_apps router...", end=" ")
    from app.routers.generative_apps import router as generative_router
    print("OK")
    
    print("\n✅ All imports successful!")
    
except Exception as e:
    print(f"\n❌ Import error: {e}")
    import traceback
    traceback.print_exc()
    exit(1)
