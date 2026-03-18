from fastapi import APIRouter, Depends, HTTPException
from sqlalchemy.orm import Session

from src.db_service.database import get_db
from src.shared.security import get_current_user_from_cookie
from src.auth_service.infrastructure.models import UserModel
from src.user_onboarding_service.schemas import ConsentRequest, ConsentResponse
from src.user_onboarding_service.service import save_user_consent

router = APIRouter(prefix="/onboarding", tags=["Onboarding"])


@router.post("/consent", response_model=ConsentResponse)
def save_consent(request: ConsentRequest, db: Session = Depends(get_db)):
    user = save_user_consent(db, request.user_id, request.consent)

    if not user:
        raise HTTPException(status_code=404, detail="User not found")

    return {"message": "Consent saved successfully"}

import os

from fastapi import Request
from fastapi.responses import HTMLResponse
from fastapi.templating import Jinja2Templates
from fastapi.responses import RedirectResponse

BASE_DIR = os.path.dirname(os.path.dirname(os.path.dirname(__file__)))
templates = Jinja2Templates(
    directory=os.path.join(BASE_DIR, "user_onboarding_service", "templates")
)


@router.get("/welcome", response_class=HTMLResponse)
def get_welcome_page(
    request: Request,
    db: Session = Depends(get_db),
    user_email: str | None = Depends(get_current_user_from_cookie),
):
    if not user_email:
        return RedirectResponse(url="/api/auth/login", status_code=302)

    user = db.query(UserModel).filter(UserModel.email == user_email).first()
    if not user:
        return RedirectResponse(url="/api/auth/login", status_code=302)

    return templates.TemplateResponse("welcome.html", {"request": request, "user_id": user.id})


@router.get("/user-details", response_class=HTMLResponse)
def get_user_details_page(
    request: Request,
    user_email: str | None = Depends(get_current_user_from_cookie),
):
    if not user_email:
        return RedirectResponse(url="/api/auth/login", status_code=302)

    return templates.TemplateResponse("user_details.html", {"request": request})
