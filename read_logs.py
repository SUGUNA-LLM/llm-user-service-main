import sys
import os

try:
    with open("audit_runtime.txt", "r", encoding="utf-16le") as f:
        content = f.read()
    
    with open("audit_runtime_utf8.log", "w", encoding="utf-8") as f:
        f.write(content)
        
    print("Converted to UTF-8")
except Exception as e:
    print(f"Error: {e}")
