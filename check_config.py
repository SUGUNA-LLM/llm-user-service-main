from app.config import settings
import os
from pathlib import Path

print(f"CWD: {os.getcwd()}")
print(f"File exists: {Path('.env').exists()}")
print(f"File absolute: {Path('.env').absolute()}")
print(f"OPENROUTER_API_KEY from settings: {'Set' if settings.OPENROUTER_API_KEY else 'NOT Set'}")
