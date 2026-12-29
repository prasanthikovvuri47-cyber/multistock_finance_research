from sqlalchemy.orm import Session

from app.core.config import settings
from app.models.user import User
from app.schemas.user import UserRegister
from app.core.security import hash_password, verify_password, create_access_token


GOOGLE_ISSUERS = {"accounts.google.com", "https://accounts.google.com"}


# -------------------------
# User Registration Service
# -------------------------
def register_user(user_data: UserRegister, db: Session):

    # 1. Check whether email already exists
    existing_user = db.query(User).filter(
        User.email == str(user_data.email)
    ).first()

    if existing_user:
        raise ValueError("Email already registered")

    # 2. Hash password
    hashed_password = hash_password(user_data.password)

    # 3. Create new user
    new_user = User(
        full_name=user_data.full_name,
        email=str(user_data.email),
        password_hash=hashed_password
    )

    # 4. Save to database
    try:
        db.add(new_user)
        db.commit()
        db.refresh(new_user)

    except Exception:
        db.rollback()
        raise

    # 5. Return created user
    return new_user


# -------------------------
# User Login Service
# -------------------------
def login_user(email: str, password: str, db: Session):

    # 1. Find user using email
    user = db.query(User).filter(
        User.email == email
    ).first()

    # 2. Check if user exists and has a local password
    if not user or not user.password_hash:
        raise ValueError("Invalid email or password")

    # 3. Verify password
    if not verify_password(password, user.password_hash):
        raise ValueError("Invalid email or password")

    # 4. Generate JWT token using user ID
    access_token = create_access_token(
        subject=str(user.user_id)
    )

    # 5. Return token
    return access_token


# -------------------------
# Google OAuth 2.0 / OIDC Service
# -------------------------
def verify_google_id_token(credential: str) -> dict:
    """Verify Google ID token signature, issuer, audience, expiration, and email_verified."""
    if not settings.GOOGLE_CLIENT_ID:
        raise RuntimeError("Google OAuth is not configured on the server (GOOGLE_CLIENT_ID missing).")

    try:
        from google.oauth2 import id_token as google_id_token
        from google.auth.transport import requests as google_requests
    except ImportError as exc:
        raise RuntimeError(
            "google-auth package is not installed. Run: pip install google-auth"
        ) from exc

    claims = google_id_token.verify_oauth2_token(
        credential,
        google_requests.Request(),
        settings.GOOGLE_CLIENT_ID,
    )

    if claims.get("iss") not in GOOGLE_ISSUERS:
        raise ValueError("Invalid Google token issuer.")
    if claims.get("aud") != settings.GOOGLE_CLIENT_ID:
        raise ValueError("Invalid Google token audience.")
    if not claims.get("email_verified"):
        raise ValueError("Google email address is not verified.")
    if not claims.get("sub") or not claims.get("email"):
        raise ValueError("Google token is missing required identity claims.")

    return claims


def google_login_user(credential: str, db: Session) -> tuple[str, User]:
    """Authenticate or link/create a user from a verified Google ID token."""
    claims = verify_google_id_token(credential)
    google_sub = str(claims["sub"])
    email = str(claims["email"]).strip().lower()
    full_name = str(claims.get("name") or email.split("@")[0]).strip()[:100]

    # 1. Lookup by stable Google subject ID
    user = db.query(User).filter(User.google_sub == google_sub).first()

    # 2. If not linked yet, link to existing verified-email account (preserves user_id & data)
    if user is None:
        user = db.query(User).filter(User.email == email).first()
        if user is not None:
            user.google_sub = google_sub
            if not user.auth_provider:
                user.auth_provider = "local"
            db.commit()
            db.refresh(user)
        else:
            user = User(
                full_name=full_name,
                email=email,
                password_hash=None,
                auth_provider="google",
                google_sub=google_sub,
            )
            try:
                db.add(user)
                db.commit()
                db.refresh(user)
            except Exception:
                db.rollback()
                raise

    access_token = create_access_token(subject=str(user.user_id))
    return access_token, user