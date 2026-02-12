from src.auth_service.domain.interfaces import AuthRepositoryInterface
from src.shared.security import create_access_token, verify_password, get_password_hash

class AuthService:
    def __init__(self, repository: AuthRepositoryInterface):
        self.repository = repository

    # TODO: Implement login and registration logic
    pass
