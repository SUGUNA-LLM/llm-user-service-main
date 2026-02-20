#!/usr/bin/env python3
"""
Audit Run script for LLM User Service
"""
import uvicorn
import os
import sys

# Ensure src is in path
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

if __name__ == "__main__":
    uvicorn.run(
    "src.main:app",
    host="127.0.0.1",
    port=8002,
    reload=False,
    log_level="info"
)
