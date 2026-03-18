from sqlalchemy.orm import Session

from src.auth_service.infrastructure.models import UserModel


def save_user_consent(db: Session, user_id: int, consent: bool):
    user = db.query(UserModel).filter(UserModel.id == user_id).first()

    if not user:
        return None

    # Guard: if model/db column isn't present yet, don't crash the request.
    if hasattr(user, "consent_for_training"):
        user.consent_for_training = consent
    db.commit()
    db.refresh(user)

    return user

