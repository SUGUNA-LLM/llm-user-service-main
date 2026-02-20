import requests
import sys

BASE_URL = "http://127.0.0.1:8001"
LOGIN_URL = f"{BASE_URL}/api/auth/login"

def test_chat_route_protection():
    print("Testing /chat route protection...")
    
    # 1. Unauthenticated access
    response = requests.get(f"{BASE_URL}/chat", allow_redirects=False)
    if response.status_code == 302 and "/api/auth/login" in response.headers.get("Location", ""):
        print("✅ Unauthenticated /chat access: Redirected to Login")
    else:
        print(f"❌ Unauthenticated /chat access failed. Status: {response.status_code}, Location: {response.headers.get('Location')}")
        return False

    # 2. Authenticated access
    email = "test_cookie_user@example.com"
    password = "StrongPassword1!"
    
    session = requests.Session()
    # Ensure user exists (reuse from previous test or register if needed, but assuming user exists from prev run)
    # Login
    login_resp = session.post(LOGIN_URL, json={"email": email, "password": password})
    if login_resp.status_code != 200:
        print(f"⚠️ Login failed (User might not exist, skipping auth test): {login_resp.status_code}")
        # Try registering
        requests.post(f"{BASE_URL}/api/auth/register", json={"email": email, "password": password})
        login_resp = session.post(LOGIN_URL, json={"email": email, "password": password})
        if login_resp.status_code != 200:
             print(f"❌ Login failed after registration: {login_resp.status_code}")
             return False

    if "access_token" not in session.cookies:
        print("❌ No access_token cookie received")
        return False

    chat_resp = session.get(f"{BASE_URL}/chat")
    if chat_resp.status_code == 200:
        print("✅ Authenticated /chat access: Success (200 OK)")
    else:
        print(f"❌ Authenticated /chat access failed. Status: {chat_resp.status_code}")
        return False
        
    return True

if __name__ == "__main__":
    if test_chat_route_protection():
        print("\n✅ /chat route verification passed!")
        sys.exit(0)
    else:
        print("\n❌ Verification failed!")
        sys.exit(1)
