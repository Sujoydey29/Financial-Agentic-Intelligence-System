#!/usr/bin/env python
"""Test if all imports work"""
import sys

try:
    print("Testing imports...")
    
    # Test vector_db_service imports
    print("  Testing vector_db_service...")
    from app.services.vector_db_service import get_vector_db_service, get_pgvector_service
    print("    ✅ vector_db_service imports OK")
    
    # Test hybrid_retrieval_service imports
    print("  Testing hybrid_retrieval_service...")
    from app.services.hybrid_retrieval_service import get_hybrid_retriever
    print("    ✅ hybrid_retrieval_service imports OK")
    
    # Test core_agents imports
    print("  Testing core_agents...")
    from app.agents.core_agents import QueryUnderstandingAgent
    print("    ✅ core_agents imports OK")
    
    # Test generative_apps router
    print("  Testing generative_apps router...")
    from app.routers.generative_apps import router
    print("    ✅ generative_apps router imports OK")
    
    # Test query router
    print("  Testing query router...")
    from app.routers.query import router as query_router
    print("    ✅ query router imports OK")
    
    print("\n✅ All imports successful!")
    sys.exit(0)
    
except Exception as e:
    print(f"\n❌ Import failed: {e}")
    import traceback
    traceback.print_exc()
    sys.exit(1)
