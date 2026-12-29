"""Verification tests for the experimental ML artifact package and Google OAuth logic."""

from __future__ import annotations

import json
import sys
from pathlib import Path
from unittest.mock import MagicMock, patch

import joblib
import numpy as np
import pandas as pd

BACKEND_ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(BACKEND_ROOT))


def test_experimental_candidate_artifact_loads_and_predicts():
    cand_dir = BACKEND_ROOT / "models" / "experimental" / "direction_5d_candidate"
    for fname in ("model.joblib", "preprocessor.joblib", "metadata.json", "feature_schema.json", "class_labels.json", "requirements_model.txt"):
        assert (cand_dir / fname).exists(), f"Missing artifact: {fname}"

    model = joblib.load(cand_dir / "model.joblib")
    pre = joblib.load(cand_dir / "preprocessor.joblib")
    schema = json.loads((cand_dir / "feature_schema.json").read_text(encoding="utf-8"))
    labels = json.loads((cand_dir / "class_labels.json").read_text(encoding="utf-8"))
    meta = json.loads((cand_dir / "metadata.json").read_text(encoding="utf-8"))

    assert meta["promoted_to_production"] is False
    cols = schema["features"]
    sample = pd.DataFrame([np.zeros(len(cols))], columns=cols)
    # Also test missing-value imputation path
    sample.iloc[0, 0] = np.nan
    X = pre.transform(sample)
    pred = int(model.predict(X)[0])
    probs = model.predict_proba(X)[0]
    assert str(pred) in labels
    assert abs(float(np.sum(probs)) - 1.0) < 1e-4


def test_google_auth_verification_and_account_linking():
    from app.core.config import settings
    from app.models.user import User
    from app.services import user_service

    # 1. Missing GOOGLE_CLIENT_ID
    with patch.object(settings, "GOOGLE_CLIENT_ID", None):
        try:
            user_service.verify_google_id_token("dummy-token-value")
            raise AssertionError("Expected RuntimeError when GOOGLE_CLIENT_ID is unset")
        except RuntimeError:
            pass

    # Mock google.oauth2.id_token module inside sys.modules
    fake_id_token = MagicMock()
    fake_google_requests = MagicMock()
    fake_modules = {
        "google": MagicMock(),
        "google.oauth2": MagicMock(id_token=fake_id_token),
        "google.oauth2.id_token": fake_id_token,
        "google.auth": MagicMock(),
        "google.auth.transport": MagicMock(requests=fake_google_requests),
        "google.auth.transport.requests": fake_google_requests,
    }

    with patch.object(settings, "GOOGLE_CLIENT_ID", "test-client-id.apps.googleusercontent.com"), \
         patch.dict(sys.modules, fake_modules):
        # 2. Invalid issuer rejected
        fake_id_token.verify_oauth2_token.return_value = {
            "iss": "https://evil.example.com",
            "aud": "test-client-id.apps.googleusercontent.com",
            "email_verified": True,
            "sub": "123",
            "email": "user@example.com",
        }
        try:
            user_service.verify_google_id_token("tok1234567890")
            raise AssertionError("Expected ValueError for invalid issuer")
        except ValueError as exc:
            assert "issuer" in str(exc).lower()

        # 3. Unverified email rejected
        fake_id_token.verify_oauth2_token.return_value = {
            "iss": "https://accounts.google.com",
            "aud": "test-client-id.apps.googleusercontent.com",
            "email_verified": False,
            "sub": "123",
            "email": "user@example.com",
        }
        try:
            user_service.verify_google_id_token("tok1234567890")
            raise AssertionError("Expected ValueError for unverified email")
        except ValueError as exc:
            assert "verified" in str(exc).lower()

        # 4. New Google user creation
        fake_id_token.verify_oauth2_token.return_value = {
            "iss": "https://accounts.google.com",
            "aud": "test-client-id.apps.googleusercontent.com",
            "email_verified": True,
            "sub": "google-sub-001",
            "email": "new@example.com",
            "name": "New Google User",
        }
        db = MagicMock()
        db.query.return_value.filter.return_value.first.side_effect = [None, None]
        def _refresh(obj):
            obj.user_id = 42
        db.refresh.side_effect = _refresh
        token, user = user_service.google_login_user("tok1234567890", db)
        assert isinstance(token, str) and len(token) > 20
        assert user.auth_provider == "google"
        assert user.password_hash is None
        assert user.google_sub == "google-sub-001"

        # 5. Existing local user linking preserves user_id and password_hash
        existing = User(
            user_id=7,
            full_name="Existing Local",
            email="local@example.com",
            password_hash="hashed-pw",
            auth_provider="local",
            google_sub=None,
        )
        fake_id_token.verify_oauth2_token.return_value = {
            "iss": "https://accounts.google.com",
            "aud": "test-client-id.apps.googleusercontent.com",
            "email_verified": True,
            "sub": "google-sub-002",
            "email": "local@example.com",
            "name": "Existing Local",
        }
        db2 = MagicMock()
        db2.query.return_value.filter.return_value.first.side_effect = [None, existing]
        token2, linked = user_service.google_login_user("tok1234567890", db2)
        assert isinstance(token2, str) and len(token2) > 20
        assert linked.user_id == 7
        assert linked.password_hash == "hashed-pw"
        assert linked.google_sub == "google-sub-002"

        # 6. Password login on Google-only account fails cleanly
        google_only = User(
            user_id=9,
            full_name="Google Only",
            email="gonly@example.com",
            password_hash=None,
            auth_provider="google",
            google_sub="google-sub-003",
        )
        db3 = MagicMock()
        db3.query.return_value.filter.return_value.first.return_value = google_only
        try:
            user_service.login_user("gonly@example.com", "AnyPassword123!", db3)
            raise AssertionError("Expected ValueError for Google-only password login")
        except ValueError:
            pass
