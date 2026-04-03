from fastapi import APIRouter, Depends, HTTPException, status, Request
from fastapi.responses import HTMLResponse, JSONResponse
from fastapi.templating import Jinja2Templates
from sqlalchemy.orm import Session
import os
import jinja2

from src.db_service.database import get_db
from src.auth_service.api.schemas import UserCreate, UserLogin, UserOut, Token
from src.auth_service.infrastructure.repositories import AuthRepository
from src.auth_service.application.services import AuthService

router = APIRouter()

# Setup templates
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
TEMPLATES_DIR = os.path.join(BASE_DIR, "templates")
# Disable caching to avoid unhashable type error with Request objects
jinja_env = jinja2.Environment(loader=jinja2.FileSystemLoader(TEMPLATES_DIR), cache_size=0)
templates = Jinja2Templates(env=jinja_env)

def get_auth_service(db: Session = Depends(get_db)) -> AuthService:
    repository = AuthRepository(db)
    return AuthService(repository)

@router.get("/register", response_class=HTMLResponse)
async def register_page(request: Request):
    return templates.TemplateResponse(request=request, name="register.html", context={"request": request})

@router.get("/login", response_class=HTMLResponse)
async def login_page(request: Request):
    return templates.TemplateResponse(request=request, name="login.html", context={"request": request})

@router.post("/register", response_model=UserOut)
async def register(
    user_data: UserCreate, 
    service: AuthService = Depends(get_auth_service)
):
    try:
        user = service.register_user(user_data)
        return user
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))

from fastapi import Response

@router.post("/login", response_model=Token)
async def login(
    response: Response,
    user_data: UserLogin, 
    service: AuthService = Depends(get_auth_service)
):
    token = service.login_user(user_data)
    if not token:
        raise HTTPException(status_code=401, detail="Invalid credentials")
    
    # Set cookie for UI access
    response.set_cookie(
        key="access_token",
        value=token.access_token,
        httponly=True,
        max_age=1800, # 30 min match with token expiry
        expires=1800,
        path="/",
        samesite="lax",
        secure=False,
    )
    return token
