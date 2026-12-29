from datetime import datetime, timezone
from typing import Any

from sqlalchemy.orm import Session

from app.models.research_task import ResearchTask
from app.services.supervisor_graph import run_supervised_research


def prepare_stock_symbol(ticker: str, market: str) -> str:
    """Convert a user-entered ticker into the provider's expected symbol."""
    normalized_ticker = ticker.strip().upper()
    normalized_market = market.strip().upper()

    if not normalized_ticker:
        raise ValueError("Ticker cannot be empty.")

    # Preserve already-qualified symbols and index symbols.
    if "." in normalized_ticker or normalized_ticker.startswith("^"):
        return normalized_ticker

    if normalized_market == "NSE":
        return f"{normalized_ticker}.NS"
    if normalized_market == "BSE":
        return f"{normalized_ticker}.BO"

    # US symbols are normally used without an exchange suffix by yfinance.
    return normalized_ticker


def _task_status_from_report(report: dict[str, Any]) -> str:
    """Map the supervisor's result into a task status understood by the API."""
    report_status = str(report.get("status", "")).strip().lower()

    if report_status == "completed":
        return "Completed"
    if report_status == "partial":
        return "Partial"
    return "Failed"


def execute_research_task(
    task_id: int,
    user_id: int,
    db: Session,
):
    """Execute an existing task and persist its supervisor research report."""
    task = (
        db.query(ResearchTask)
        .filter(
            ResearchTask.task_id == task_id,
            ResearchTask.user_id == user_id,
        )
        .first()
    )

    if task is None:
        return None

    task.status = "Processing"
    task.completed_at = None

    try:
        db.commit()
        db.refresh(task)

        symbol = prepare_stock_symbol(task.ticker, task.market)

        report = run_supervised_research(
            symbol=symbol,
            period=task.requested_period or "1y",
            interval="1d",
        )

        if not isinstance(report, dict):
            raise TypeError(
                "Supervisor returned an invalid report; expected a dictionary."
            )

        task.report = report
        task.status = _task_status_from_report(report)
        task.completed_at = datetime.now(timezone.utc)

        db.commit()
        db.refresh(task)
        return task

    except Exception as error:
        db.rollback()

        # Reload the task after rollback because the SQLAlchemy state may have
        # expired or reverted during the transaction.
        task = (
            db.query(ResearchTask)
            .filter(
                ResearchTask.task_id == task_id,
                ResearchTask.user_id == user_id,
            )
            .first()
        )

        if task is None:
            return None

        task.status = "Failed"
        task.completed_at = datetime.now(timezone.utc)
        task.report = {
            "symbol": prepare_stock_symbol(task.ticker, task.market),
            "status": "failed",
            "error": f"{type(error).__name__}: {error}",
            "workflow": "LangGraph Supervisor",
            "generated_at": datetime.now(timezone.utc).isoformat(),
        }

        db.commit()
        db.refresh(task)
        return task
