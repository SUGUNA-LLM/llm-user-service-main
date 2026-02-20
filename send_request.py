import requests
import json

try:
    response = requests.post(
        "http://127.0.0.1:8002/api/user/chat",
        json={"question": "antigravity"}
    )
    print(f"Status: {response.status_code}")
    print(response.text)
except Exception as e:
    print(f"Error: {e}")
