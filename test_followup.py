import requests
import sys

BASE_URL = "http://localhost:8001"
session = requests.Session()

# 1. Login to get cookie (assuming admin user created from earlier steps)
print("1. Logging in...")
login_data = {
    "username": "admin@fintax.com",
    "password": "admin#123"
}
resp = session.post(f"{BASE_URL}/api/auth/login", data=login_data)
if resp.status_code != 200:
    print(f"Login failed: {resp.status_code} {resp.text}")
    sys.exit(1)

print("Login successful.")

# 2. Get user info
resp = session.get(f"{BASE_URL}/api/user/me")
user_id = resp.json().get("email", "admin@fintax.com")

# 3. Chat Step 1: Base Question
print("\n2. Asking base question...")
chat_payload = {
    "query_text": "What is GST?",
    "session_id": ""
}
resp = session.post(f"{BASE_URL}/api/user/chat", json=chat_payload)
if resp.status_code != 200:
    print(f"Chat failed: {resp.text}")
    sys.exit(1)

chat_data = resp.json()
session_id = chat_data.get("session_id")
print(f"Base Answer: {chat_data.get('answer')[:100]}...")
print(f"Session ID: {session_id}")

# 4. Chat Step 2: Followup Question directly via chat API
print("\n3. Asking follow-up question...")
followup_payload = {
    "query_text": "Who introduced it?",
    "session_id": session_id
}
resp = session.post(f"{BASE_URL}/api/user/chat", json=followup_payload)
if resp.status_code != 200:
    print(f"Followup failed: {resp.text}")
    sys.exit(1)

followup_data = resp.json()
print("Follow-up Response received.")
print(f"New Answer: {followup_data.get('answer')[:200]}...")

# 5. Check explicitly the Followup endpoint
print("\n4. Testing explicit Followup Rewrite endpoint...")
rewrite_payload = {
    "user_id": user_id,
    "session_id": session_id,
    "question": "When did they do that?"
}
resp = session.post(f"{BASE_URL}/api/followup/rewrite", json=rewrite_payload)
print(f"Status: {resp.status_code}")
print(f"Rewritten payload: {resp.text}")
