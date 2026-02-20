import requests
import time

def check_server():
    urls = [
        "http://127.0.0.1:8001/api/auth/register",
        "http://127.0.0.1:8001/api/auth/login"
    ]
    
    for url in urls:
        try:
            print(f"Checking {url}...")
            response = requests.get(url, timeout=30)
            print(f"Status Code: {response.status_code}")
            if response.status_code == 200:
                print("Success!")
            else:
                print(f"Failed with status: {response.status_code}")
                print(response.text[:200])
        except Exception as e:
            print(f"Error connecting to {url}: {e}")

    print("Checking weak password registration...")
    try:
        register_url = "http://127.0.0.1:8001/api/auth/register"
        weak_payload = {"email": "weak@example.com", "password": "weak"}
        response = requests.post(register_url, json=weak_payload, timeout=30)
        if response.status_code == 400 and "Password must be at least 8 characters long" in response.text:
             print("Weak password correctly rejected!")
        else:
             print(f"Weak password check failed. Status: {response.status_code}, Response: {response.text}")

        print("Checking strong password registration...")
        # Use a timestamp to avoid unique constraint errors on repeated runs
        timestamp = int(time.time())
        strong_payload = {"email": f"strong{timestamp}@example.com", "password": "StrongPassword1!"}
        response = requests.post(register_url, json=strong_payload, timeout=30)
        if response.status_code == 200:
             print("Strong password accepted!")
             
             # Test Login
             print(f"Testing login for {strong_payload['email']}...")
             login_url = "http://127.0.0.1:8001/api/auth/login"
             login_response = requests.post(login_url, json=strong_payload, timeout=30)
             if login_response.status_code == 200:
                 print("Login successful! Token received.")
             else:
                 print(f"Login failed. Status: {login_response.status_code}, Response: {login_response.text}")

        else:
             print(f"Strong password check failed. Status: {response.status_code}")
             with open("error_log.txt", "w") as f:
                 f.write(response.text)
             
    except Exception as e:
        print(f"Error during registration test: {e}")
        with open("error_log.txt", "w") as f:
             f.write(str(e))

if __name__ == "__main__":
    time.sleep(2) # Give a moment for things to settle
    check_server()
