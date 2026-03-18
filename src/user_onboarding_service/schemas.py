from pydantic import BaseModel


class ConsentRequest(BaseModel):
    user_id: int
    consent: bool


class ConsentResponse(BaseModel):
    message: str

