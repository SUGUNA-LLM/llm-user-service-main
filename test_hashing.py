from passlib.context import CryptContext
import logging

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

try:
    pwd_context = CryptContext(schemes=["argon2"], deprecated="auto")
    password = "StrongPassword1!"
    print(f"Testing hashing for password: '{password}' (len={len(password)})")
    
    hashed = pwd_context.hash(password)
    print(f"Success! Hash: {hashed}")
    
    # verify
    valid = pwd_context.verify(password, hashed)
    print(f"Verification: {valid}")

except Exception as e:
    print(f"Error hashing password: {e}")
    import traceback
    traceback.print_exc()
