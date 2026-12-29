from datetime import datetime, timezone

from sqlalchemy.orm import Session

from app.models.research_task import ResearchTask
from app.models.user_preference import UserPreference
from app.schemas.research_task import ResearchTaskCreate


ALLOWED_TASK_STATUSES = (
    "Pending",
    "Processing",
    "Completed",
    "Partial",
    "Failed",
)


def create_research_task(
    task_data: ResearchTaskCreate,
    user_id: int,
    db: Session,
):
    """Create a research task using explicit values or saved preferences."""
    preferences = (
        db.query(UserPreference)
        .filter(UserPreference.user_id == user_id)
        .first()
    )

    selected_market = (
        task_data.market
        or (preferences.preferred_market if preferences else "NSE")
    )

    selected_period = (
        task_data.requested_period
        or (
            preferences.default_analysis_period
            if preferences
            else "1y"
        )
    )

    ticker = task_data.ticker.strip().upper()
    if not ticker:
        raise ValueError("Ticker cannot be empty.")

    task = ResearchTask(
        user_id=user_id,
        ticker=ticker,
        market=selected_market,
        requested_period=selected_period,
        status="Pending",
    )

    try:
        db.add(task)
        db.commit()
        db.refresh(task)
        return task
    except Exception:
        db.rollback()
        raise


def get_user_research_history(
    user_id: int,
    db: Session,
):
    """Return research tasks belonging to the requested user."""
    return (
        db.query(ResearchTask)
        .filter(ResearchTask.user_id == user_id)
        .order_by(ResearchTask.created_at.desc())
        .all()
    )


def update_research_task_status(
    task_id: int,
    user_id: int,
    status: str,
    db: Session,
):
    """Update a task status, including partial multi-agent completion."""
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

    if status not in ALLOWED_TASK_STATUSES:
        raise ValueError(
            f"Invalid research task status. Allowed values: "
            f"{', '.join(ALLOWED_TASK_STATUSES)}"
        )

    task.status = status

    if status in ("Completed", "Partial", "Failed"):
        task.completed_at = datetime.now(timezone.utc)
    else:
        task.completed_at = None

    try:
        db.commit()
        db.refresh(task)
        return task
    except Exception:
        db.rollback()
        raise


def get_research_task_by_id(
    task_id: int,
    user_id: int,
    db: Session,
):
    """Fetch one research task, scoped to its owner."""
    return (
        db.query(ResearchTask)
        .filter(
            ResearchTask.task_id == task_id,
            ResearchTask.user_id == user_id,
        )
        .first()
    )
