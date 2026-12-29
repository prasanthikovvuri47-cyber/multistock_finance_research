
from typing import List, Optional
from app.services.research_execution_service import execute_research_task

from fastapi import APIRouter, Depends, HTTPException, status, Query
from fastapi.responses import StreamingResponse
from io import BytesIO
import json
from sqlalchemy.orm import Session

from app.database.session import get_db
from app.core.dependencies import get_current_user
from app.models.user import User

from app.schemas.research_task import (
    ResearchTaskCreate,
    ResearchTaskResponse
)

from app.services.research_task_service import (
    create_research_task,
    get_user_research_history,
    get_research_task_by_id
)
from app.services.report_normalization_service import (
    AGENT_KEY_MAP,
    normalize_research_task,
)
from app.services.professional_pdf_service import (
    render_professional_markdown,
    render_professional_pdf,
    resolve_selected_sections,
)


router = APIRouter(
    prefix="/research",
    tags=["Research History"]
)


# 1. Create a new research task
@router.post(
    "/",
    response_model=ResearchTaskResponse,
    status_code=status.HTTP_201_CREATED
)
def create_task(
    task_data: ResearchTaskCreate,
    db: Session = Depends(get_db),
    current_user: User = Depends(get_current_user)
):
    try:
        task = create_research_task(
            task_data,
            current_user.user_id,
            db
        )
        return task

    except Exception:
        raise HTTPException(
            status_code=500,
            detail="Unable to create research task"
        )


# 2. Get all research tasks of logged-in user
@router.get(
    "/history",
    response_model=List[ResearchTaskResponse]
)
def get_research_history(
    db: Session = Depends(get_db),
    current_user: User = Depends(get_current_user)
):
    return get_user_research_history(
        current_user.user_id,
        db
    )


# 3. Get one research task using task ID
@router.get(
    "/{task_id}",
    response_model=ResearchTaskResponse
)
def get_research_task(
    task_id: int,
    db: Session = Depends(get_db),
    current_user: User = Depends(get_current_user)
):
    task = get_research_task_by_id(
        task_id,
        current_user.user_id,
        db
    )

    if task is None:
        raise HTTPException(
            status_code=404,
            detail="Research task not found"
        )

    return task

# 4. Execute stock research
@router.post(
    "/{task_id}/execute",
    response_model=ResearchTaskResponse
)
def execute_task(
    task_id: int,
    db: Session = Depends(get_db),
    current_user: User = Depends(get_current_user)
):
    task = execute_research_task(
        task_id,
        current_user.user_id,
        db
    )

    if task is None:
        raise HTTPException(
            status_code=404,
            detail="Research task not found"
        )

    return task



# 5. Normalized report & single-agent endpoints
@router.get("/{task_id}/normalized")
def get_normalized_report(
    task_id: int,
    db: Session = Depends(get_db),
    current_user: User = Depends(get_current_user),
):
    task = get_research_task_by_id(task_id, current_user.user_id, db)
    if task is None:
        raise HTTPException(status_code=404, detail="Research task not found")
    return normalize_research_task(task)


@router.get("/{task_id}/agents/{agent_key}")
def get_task_agent_report(
    task_id: int,
    agent_key: str,
    db: Session = Depends(get_db),
    current_user: User = Depends(get_current_user),
):
    canonical = AGENT_KEY_MAP.get(agent_key.strip().lower())
    if not canonical:
        raise HTTPException(status_code=404, detail=f"Unknown agent: {agent_key}")
    task = get_research_task_by_id(task_id, current_user.user_id, db)
    if task is None:
        raise HTTPException(status_code=404, detail="Research task not found")
    normalized = normalize_research_task(task)
    return {
        "header": normalized["header"],
        "company_overview": normalized["company_overview"],
        "agent": normalized["agents"][canonical],
        "data_quality": normalized["data_quality"],
    }


# 6. Export a completed research report as Markdown or PDF.
def _owned_report(task_id: int, db: Session, current_user: User):
    task = get_research_task_by_id(task_id, current_user.user_id, db)
    if task is None:
        raise HTTPException(status_code=404, detail="Research task not found")
    if task.report is None:
        raise HTTPException(status_code=409, detail="Research report is not available yet")
    return task


def _build_download_response(
    task,
    format: str,
    selected_sections: list[str] | None = None,
):
    ticker_slug = (task.ticker or "stock").replace("/", "_").replace(" ", "_")
    suffix = "-custom" if selected_sections is not None else ""
    if format == "md":
        markdown = render_professional_markdown(task, selected_sections=selected_sections)
        content = markdown.encode("utf-8")
        return StreamingResponse(
            BytesIO(content),
            media_type="text/markdown; charset=utf-8",
            headers={
                "Content-Disposition": f'attachment; filename="research-{ticker_slug}-{task.task_id}{suffix}.md"'
            },
        )
    try:
        pdf_bytes = render_professional_pdf(task, selected_sections=selected_sections)
        return StreamingResponse(
            BytesIO(pdf_bytes),
            media_type="application/pdf",
            headers={
                "Content-Disposition": f'attachment; filename="research-{ticker_slug}-{task.task_id}{suffix}.pdf"'
            },
        )
    except ImportError:
        raise HTTPException(
            status_code=501,
            detail="PDF export requires reportlab. Install it using pip install reportlab.",
        )


@router.get("/{task_id}/report/download")
def download_research_report(
    task_id: int,
    format: str = Query("pdf", pattern="^(md|pdf)$"),
    selection: str = Query("full", pattern="^(full|single|custom)$"),
    sections: Optional[str] = Query(None),
    agents: Optional[str] = Query(None),
    db: Session = Depends(get_db),
    current_user: User = Depends(get_current_user),
):
    task = _owned_report(task_id, db, current_user)
    try:
        selected_sections = resolve_selected_sections(
            selection=selection,
            sections=sections,
            agents=agents,
        )
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc))
    return _build_download_response(task, format, selected_sections=selected_sections)


@router.get("/{task_id}/export")
def export_research_report(
    task_id: int,
    format: str = Query("md", pattern="^(md|pdf)$"),
    db: Session = Depends(get_db),
    current_user: User = Depends(get_current_user),
):
    task = _owned_report(task_id, db, current_user)
    return _build_download_response(task, format)
