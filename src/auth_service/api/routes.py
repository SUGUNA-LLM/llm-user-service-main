from fastapi import APIRouter, Depends, HTTPException
from . import schemas

router = APIRouter()

@router.post("/login", response_model=schemas.Token)
def login():
    # TODO: Implement login
    pass

@router.post("/register", response_model=schemas.UserOut)
def register():
    # TODO: Implement registration
    pass
