"""Verification tests for normalized reports, 6 independent agent endpoints, and PDF/MD downloads."""

from datetime import datetime, timezone

from app.models.research_task import ResearchTask
from app.services.report_normalization_service import normalize_research_task
from app.services.professional_pdf_service import render_professional_markdown, render_professional_pdf


class DummyUser:
    def __init__(self, user_id=1):
        self.user_id = user_id
        self.email = "tester@example.com"
        self.full_name = "Test Analyst"


def _sample_task(task_id=999, user_id=1):
    return ResearchTask(
        task_id=task_id,
        user_id=user_id,
        ticker="INFY.NS",
        market="NSE",
        requested_period="1y",
        status="Completed",
        created_at=datetime.now(timezone.utc),
        completed_at=datetime.now(timezone.utc),
        report={
            "symbol": "INFY.NS",
            "period": "1y",
            "status": "completed",
            "generated_at": datetime.now(timezone.utc).isoformat(),
            "fundamental_analysis": {
                "company_name": "Infosys Limited",
                "sector": "Technology",
                "industry": "IT Services",
                "market_cap": 75000000000,
                "currency": "INR",
                "revenue_earnings": {"revenue": 150000000000, "revenue_growth_percent": 6.5, "net_income": 25000000000},
                "profitability": {"profit_margin_percent": 16.6, "operating_margin_percent": 21.1, "return_on_equity_percent": 28.4},
                "financial_stability": {"debt_to_equity_ratio": 0.11, "current_ratio": 2.3},
                "cash_flow": {"operating_cash_flow": 27000000000, "free_cash_flow": 24000000000},
                "valuation": {"pe_ratio": 24.5, "pb_ratio": 7.2, "eps": 63.1},
            },
            "fundamental_ml_analysis": {
                "status": "unavailable",
                "reason": "Trained fundamental model artifact not present in test env.",
            },
            "technical_analysis": {
                "latest_date": "2026-12-26",
                "indicators": {"close": 1850.5, "sma20": 1820.0, "sma50": 1790.0, "sma200": 1700.0, "rsi14": 58.4, "macd": 12.1, "macd_signal": 9.8},
                "historical_data": [{"Date": "2026-12-24", "Close": 1830.0}, {"Date": "2026-12-26", "Close": 1850.5}],
            },
            "news_sentiment_analysis": {
                "status": "available",
                "news_count": 1,
                "sentiment_counts": {"positive": 1, "neutral": 0, "negative": 0},
                "overall_sentiment": "positive",
                "overall_sentiment_score": 0.42,
                "news": [{"title": "Infosys wins multi-year cloud transformation deal", "publisher": "Reuters", "published_at": "2026-12-25T10:00:00Z", "sentiment": "positive", "sentiment_score": 0.42}],
            },
            "risk_analysis": {
                "risk_metrics": {"annualized_volatility_percent": 21.4, "maximum_drawdown_percent": -14.2, "daily_var_95_percent": -2.1, "beta": 0.92},
                "risk_classification": {"level": "Moderate", "composite_score": 44.0},
                "drawdown_history": [{"date": "2026-12-24", "drawdown_percent": -3.2}, {"date": "2026-12-26", "drawdown_percent": -1.5}],
            },
            "har_rv_volatility_analysis": {
                "status": "unavailable",
                "reason": "HAR-RV model artifact not found.",
            },
            "agent_statuses": {
                "fundamental": {"status": "success"},
                "fundamental_ml": {"status": "unavailable"},
                "technical": {"status": "success"},
                "news_sentiment": {"status": "success"},
                "risk": {"status": "success"},
                "har_rv_volatility": {"status": "unavailable"},
            },
        },
    )


def test_normalization_and_pdf_generation():
    task = _sample_task()
    norm = normalize_research_task(task)
    assert norm["header"]["ticker"] == "INFY.NS"
    assert len(norm["agents"]) == 6
    assert norm["agents"]["fundamental"]["status"] == "Completed"
    assert norm["agents"]["fundamental_ml"]["status"] == "Unavailable"
    assert norm["agents"]["har_rv"]["status"] == "Unavailable"

    md = render_professional_markdown(task)
    assert "```json" not in md
    assert "Infosys Limited" in md

    pdf = render_professional_pdf(task)
    assert pdf.startswith(b"%PDF-")
    assert len(pdf) > 2000


def test_api_endpoints_and_auth():
    from fastapi.testclient import TestClient
    from app.main import app
    from app.core.dependencies import get_current_user
    from app.database.session import get_db

    client = TestClient(app)

    # Unauthenticated requests must be rejected
    unauth = client.get("/research/999/normalized")
    assert unauth.status_code == 401

    # Override auth & DB for deterministic endpoint verification
    class FakeQuery:
        def __init__(self, obj):
            self._obj = obj
        def filter(self, *args, **kwargs):
            return self
        def first(self):
            return self._obj

    class FakeDB:
        def __init__(self, obj):
            self._obj = obj
        def query(self, model):
            return FakeQuery(self._obj)

    sample = _sample_task(task_id=999, user_id=1)
    app.dependency_overrides[get_current_user] = lambda: DummyUser(user_id=1)
    app.dependency_overrides[get_db] = lambda: FakeDB(sample)

    try:
        r_norm = client.get("/research/999/normalized")
        assert r_norm.status_code == 200
        body = r_norm.json()
        assert len(body["agents"]) == 6

        for slug in ("fundamental", "fundamental-ml", "technical", "news", "risk", "har-rv"):
            r_ag = client.get(f"/research/999/agents/{slug}")
            assert r_ag.status_code == 200, f"Failed for {slug}"
            assert r_ag.json()["header"]["ticker"] == "INFY.NS"

        r_pdf = client.get("/research/999/report/download?format=pdf&selection=full")
        assert r_pdf.status_code == 200
        assert r_pdf.headers["content-type"] == "application/pdf"
        assert r_pdf.content.startswith(b"%PDF-")

        r_md = client.get("/research/999/report/download?format=md&selection=full")
        assert r_md.status_code == 200
        assert "text/markdown" in r_md.headers["content-type"]
        assert "```json" not in r_md.text
    finally:
        app.dependency_overrides.clear()
