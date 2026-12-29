# MultiAgentStockResearch — Deployment Guide

## 1. Architecture Overview
- **Frontend:** React 19 + Vite + Tailwind CSS v4 (`frontend/`)
- **Backend:** FastAPI + SQLAlchemy + Alembic + LangGraph (`backend/`)
- **Database:** PostgreSQL
- **Agents:** Five-agent architecture (Supervisor + Fundamental incl. ML & Price Forecast, Technical, Risk incl. HAR-RV, News & Sentiment)

## 2. Environment Variables

### Backend (`backend/.env` — copy from `backend/.env.example`)
| Variable | Purpose |
| --- | --- |
| `DATABASE_HOST`, `DATABASE_PORT`, `DATABASE_NAME`, `DATABASE_USER`, `DATABASE_PASSWORD` | PostgreSQL connection |
| `JWT_SECRET_KEY`, `JWT_ALGORITHM`, `ACCESS_TOKEN_EXPIRE_MINUTES` | JWT authentication |
| `GOOGLE_CLIENT_ID` | Optional Google OAuth 2.0 Web Client ID (backend verification) |
| `FUNDAMENTAL_ML_MODEL_DIR` | Portable path to Fundamental ML artifacts (`./models/fundamental/production`) |
| `CORS_ORIGINS` | Comma-separated allowed frontend URLs |

### Frontend (`frontend/.env` — copy from `frontend/.env.example`)
| Variable | Purpose |
| --- | --- |
| `VITE_API_BASE_URL` | Deployed FastAPI base URL |
| `VITE_GOOGLE_CLIENT_ID` | Public Google OAuth Web Client ID |

## 3. ML Runtime Artifacts & Storage Strategy

| Artifact | Size | Storage | Required at Inference? |
| --- | --- | --- | --- |
| `backend/models/technical/technical_random_forest.joblib` | 6.66 MB | Tracked in Git | Yes (Technical Agent) |
| `backend/models/technical/technical_model_metadata.json` | 2 KB | Tracked in Git | Yes (Technical Agent) |
| `fundamental_normalized_best.joblib` + `normalized_model_info.json` + `normalized_label_encoder.joblib` | ~55.3 MB | External storage / Git LFS (set `FUNDAMENTAL_ML_MODEL_DIR`) | Yes (Fundamental ML) |
| `backend/ml_pipeline/models/har_rv/har_rv_model.joblib` | — | Optional external artifact (gracefully reports `unavailable` if absent) | Optional (HAR-RV) |
| `backend/app/services/price_forecast_ml_service.py` | — | Trained chronologically on live OHLCV (no artifact needed) | Yes (7/10/15D Forecast) |
| `backend/models/experimental/**` & `backend/ml_pipeline/models/**` | ~375 MB | Excluded from Git (`*.joblib`) — keep in external storage | No (experiments only) |
| `backend/ml_pipeline/data/processed/**` & `raw/**` | ~928 MB | Excluded from Git — store externally for retraining | No (training only) |

To rebuild the annual fundamental dataset on a host with Yahoo Finance access:
```bash
python backend/ml_pipeline/scripts/build_fundamental_dataset.py
```

## 4. Clean-Environment Setup & Startup

### Backend
```bash
cd backend
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
cd ..
alembic upgrade head
cd backend
uvicorn app.main:app --host 0.0.0.0 --port 8000
```
Health checks: `GET /health` and `GET /db-check`.

### Frontend
```bash
cd frontend
npm ci
npm run build
```
Deploy `frontend/dist/`. `frontend/vercel.json` handles SPA refreshes for React Router routes (`/dashboard`, `/report/:taskId`, `/stock/:symbol`, `/research/:taskId/agents/*`).

## 5. Verification Checklist
1. `GET /health` returns `{"status": "healthy"}`.
2. `GET /db-check` returns `{"database_status": "connected", "test_result": 1}`.
3. Register/login (email/password) and Google Sign-In (`POST /auth/google` when configured).
4. Test `GET /stocks/INFY.NS/forecast?horizon=week` and `GET /stocks/INFY.NS/ml-price-forecast?horizon=7`.
5. Run a research task, inspect `/report/{task_id}`, and verify PDF & Markdown downloads.
