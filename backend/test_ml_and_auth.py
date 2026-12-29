"""Verification tests for email/password JWT auth and ML candidate artifacts."""

from __future__ import annotations

import json
import sys
from datetime import datetime, timedelta, timezone
from pathlib import Path
from unittest.mock import MagicMock

import joblib
import numpy as np
import pandas as pd
from jose import ExpiredSignatureError, jwt

BACKEND_ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(BACKEND_ROOT))


def test_experimental_candidate_artifact_loads_and_predicts():
    cand_dir = BACKEND_ROOT / "models" / "experimental" / "direction_5d_candidate"
    for fname in (
        "model.joblib",
        "preprocessor.joblib",
        "metadata.json",
        "feature_schema.json",
        "class_labels.json",
        "requirements_model.txt",
    ):
        assert (cand_dir / fname).exists(), f"Missing artifact: {fname}"

    model = joblib.load(cand_dir / "model.joblib")
    pre = joblib.load(cand_dir / "preprocessor.joblib")
    schema = json.loads((cand_dir / "feature_schema.json").read_text(encoding="utf-8"))
    labels = json.loads((cand_dir / "class_labels.json").read_text(encoding="utf-8"))
    meta = json.loads((cand_dir / "metadata.json").read_text(encoding="utf-8"))

    assert meta["promoted_to_production"] is False
    cols = schema["features"]
    sample = pd.DataFrame([np.zeros(len(cols))], columns=cols)
    sample.iloc[0, 0] = np.nan
    X = pre.transform(sample)
    pred = int(model.predict(X)[0])
    probs = model.predict_proba(X)[0]
    assert str(pred) in labels
    assert abs(float(np.sum(probs)) - 1.0) < 1e-4


def test_email_password_auth_and_jwt_flow():
    from app.core.config import settings
    from app.core.security import create_access_token, hash_password, verify_password
    from app.models.user import User
    from app.schemas.user import UserRegister
    from app.services import user_service

    # 1. Password hashing & verification
    raw_pw = "StrongPass123!"
    hashed = hash_password(raw_pw)
    assert hashed != raw_pw
    assert verify_password(raw_pw, hashed) is True
    assert verify_password("WrongPass999!", hashed) is False

    # 2. Register new user
    reg_data = UserRegister(
        full_name="Test Analyst",
        email="analyst@example.com",
        password=raw_pw,
    )
    db_reg = MagicMock()
    db_reg.query.return_value.filter.return_value.first.return_value = None
    created = user_service.register_user(reg_data, db_reg)
    assert created.email == "analyst@example.com"
    assert verify_password(raw_pw, created.password_hash) is True
    db_reg.add.assert_called_once()
    db_reg.commit.assert_called_once()

    # 3. Duplicate registration rejected
    db_dup = MagicMock()
    db_dup.query.return_value.filter.return_value.first.return_value = created
    try:
        user_service.register_user(reg_data, db_dup)
        raise AssertionError("Expected ValueError for duplicate email")
    except ValueError as exc:
        assert "already" in str(exc).lower()

    # 4. Login succeeds and returns valid JWT
    existing_user = User(
        user_id=7,
        full_name="Test Analyst",
        email="analyst@example.com",
        password_hash=hashed,
    )
    db_login = MagicMock()
    db_login.query.return_value.filter.return_value.first.return_value = existing_user
    token = user_service.login_user("analyst@example.com", raw_pw, db_login)
    decoded = jwt.decode(
        token,
        settings.JWT_SECRET_KEY,
        algorithms=[settings.JWT_ALGORITHM],
    )
    assert decoded["sub"] == "7"

    # 5. Wrong password rejected
    try:
        user_service.login_user("analyst@example.com", "BadPassword!", db_login)
        raise AssertionError("Expected ValueError for wrong password")
    except ValueError:
        pass

    # 6. Expired JWT rejected
    expired = jwt.encode(
        {
            "sub": "7",
            "exp": datetime.now(timezone.utc) - timedelta(minutes=5),
        },
        settings.JWT_SECRET_KEY,
        algorithm=settings.JWT_ALGORITHM,
    )
    try:
        jwt.decode(expired, settings.JWT_SECRET_KEY, algorithms=[settings.JWT_ALGORITHM])
        raise AssertionError("Expected ExpiredSignatureError")
    except ExpiredSignatureError:
        pass

    # 7. Ensure Google OAuth route and helpers are gone
    assert not hasattr(user_service, "verify_google_id_token")
    assert not hasattr(user_service, "google_login_user")
    assert not hasattr(User, "google_sub")
    assert not hasattr(User, "auth_provider")

    # 8. Confirm create_access_token helper works cleanly
    tok2 = create_access_token(subject="42")
    assert jwt.decode(tok2, settings.JWT_SECRET_KEY, algorithms=[settings.JWT_ALGORITHM])["sub"] == "42"
