from datetime import datetime, timezone


def get_current_time():
    return datetime.now(timezone.utc)


def update_last_login(user, db):
    previous_login = user.last_login_at

    user.last_login_at = get_current_time()

    db.commit()
    db.refresh(user)

    return previous_login, user.last_login_at
