"""Trust & Safety API: user blocking, keyword mutes, and severity/SLA-routed CSAE & abuse reports."""
import uuid
from datetime import datetime, timedelta, timezone
from typing import Any, Dict, List, Optional, Tuple

from fastapi import APIRouter, Depends, HTTPException, Request, status
from sqlalchemy import and_, func, or_
from sqlalchemy.orm import Session

from app.core.database import get_db
from app.core.limiter import limiter
from app.core.security import get_current_user, parse_uuid
from app.models.safety import SafetyReport, UserBlock, UserKeywordFilter
from app.models.social import DMThread, Hangout, Message, SoloProfile
from app.models.user import User
from app.schemas.safety import (
    BlockCreate,
    BlockedUserResponse,
    KeywordFilterCreate,
    KeywordFilterResponse,
    MySafetyReportItem,
    SafetyReportCreate,
    SafetyReportResponse,
)

router = APIRouter(prefix="/safety", tags=["Trust & Safety"])

MAX_KEYWORD_FILTERS_PER_USER = 50
CRITICAL_CSAE_REASONS = frozenset({"csae_suspected", "underage_user"})
HIGH_SEVERITY_REASONS = frozenset({"unsafe_meetup", "harassment", "hate_or_explicit"})


def _utcnow() -> datetime:
    return datetime.now(timezone.utc)


def _compute_severity_and_sla(
    reason: str, now_utc: datetime
) -> Tuple[str, datetime]:
    if reason in CRITICAL_CSAE_REASONS:
        return "critical_csae", now_utc + timedelta(hours=1)
    if reason in HIGH_SEVERITY_REASONS:
        return "high", now_utc + timedelta(hours=12)
    return "normal", now_utc + timedelta(hours=24)


def _build_evidence_snapshot(
    db: Session,
    *,
    target_type: str,
    target_id: uuid.UUID,
    reason: str,
    severity: str,
    reporter_notes: Optional[str],
    now_utc: datetime,
) -> Tuple[Dict[str, Any], Optional[uuid.UUID]]:
    """
    Captures a frozen JSON snapshot of the reported entity so subsequent deletion
    or edits cannot erase moderation / CSAE evidence.
    """
    snapshot: Dict[str, Any] = {
        "captured_at": now_utc.isoformat(),
        "target_type": target_type,
        "target_id": str(target_id),
        "reason": reason,
        "severity": severity,
    }
    if reporter_notes:
        snapshot["reporter_notes"] = reporter_notes

    inferred_reported_user_id: Optional[uuid.UUID] = None

    if target_type == "hangout":
        hangout = db.query(Hangout).filter(Hangout.id == target_id).first()
        if hangout is not None:
            inferred_reported_user_id = hangout.creator_user_id
            snapshot["target_snapshot"] = {
                "title": hangout.title,
                "description": hangout.description,
                "category": hangout.category,
                "public_venue_name": hangout.public_venue_name,
                "meeting_area_label": hangout.meeting_area_label,
                "starts_at": hangout.starts_at.isoformat() if hangout.starts_at else None,
                "ends_at": hangout.ends_at.isoformat() if hangout.ends_at else None,
                "status": hangout.status,
                "creator_user_id": str(hangout.creator_user_id)
                if hangout.creator_user_id
                else None,
            }
    elif target_type == "message":
        message = db.query(Message).filter(Message.id == target_id).first()
        if message is not None:
            inferred_reported_user_id = message.sender_id
            snapshot["target_snapshot"] = {
                "body": message.body,
                "sender_id": str(message.sender_id) if message.sender_id else None,
                "hangout_id": str(message.hangout_id) if message.hangout_id else None,
                "dm_thread_id": str(message.dm_thread_id)
                if message.dm_thread_id
                else None,
                "created_at": message.created_at.isoformat()
                if message.created_at
                else None,
            }
    elif target_type == "solo_profile":
        profile = (
            db.query(SoloProfile).filter(SoloProfile.user_id == target_id).first()
        )
        if profile is not None:
            inferred_reported_user_id = profile.user_id
            snapshot["target_snapshot"] = {
                "user_id": str(profile.user_id),
                "bio_short": profile.bio_short,
                "languages": list(profile.languages or []),
                "travel_style_tags": list(profile.travel_style_tags or []),
                "visibility_status": profile.visibility_status,
                "updated_at": profile.updated_at.isoformat()
                if profile.updated_at
                else None,
            }
    elif target_type == "user":
        target_user = db.query(User).filter(User.id == target_id).first()
        if target_user is not None:
            inferred_reported_user_id = target_user.id
            snapshot["target_snapshot"] = {
                "user_id": str(target_user.id),
                "display_name": target_user.display_name,
                "handle": target_user.handle,
                "status": target_user.status,
                "is_18_plus": bool(target_user.is_18_plus),
            }

    return snapshot, inferred_reported_user_id


# ---------------------------------------------------------------------------
# Blocks
# ---------------------------------------------------------------------------


@router.get("/blocks", response_model=List[BlockedUserResponse])
def list_blocked_users(
    db: Session = Depends(get_db),
    current_user: User = Depends(get_current_user),
):
    """Lists all users currently blocked by the authenticated user."""
    rows = (
        db.query(UserBlock, User)
        .join(User, User.id == UserBlock.blocked_id)
        .filter(UserBlock.blocker_id == current_user.id)
        .order_by(UserBlock.created_at.desc())
        .all()
    )
    return [
        BlockedUserResponse(
            blocked_user_id=block.blocked_id,
            display_name=target.display_name,
            handle=target.handle,
            created_at=block.created_at,
        )
        for block, target in rows
    ]


@router.post(
    "/blocks",
    response_model=BlockedUserResponse,
    status_code=status.HTTP_201_CREATED,
)
def block_user(
    payload: BlockCreate,
    db: Session = Depends(get_db),
    current_user: User = Depends(get_current_user),
):
    """
    Blocks another user by ID or handle, immediately locking any shared DM threads
    and excluding bidirectional visibility across overlap counts and hangouts.
    """
    target: Optional[User] = None
    if payload.blocked_user_id is not None:
        target = db.query(User).filter(User.id == payload.blocked_user_id).first()
    elif payload.handle:
        normalized_handle = payload.handle.strip().lstrip("@").lower()
        target = (
            db.query(User)
            .filter(func.lower(User.handle) == normalized_handle)
            .first()
        )

    if not target:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="User to block was not found.",
        )

    if target.id == current_user.id:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="You cannot block yourself.",
        )

    existing = (
        db.query(UserBlock)
        .filter(
            UserBlock.blocker_id == current_user.id,
            UserBlock.blocked_id == target.id,
        )
        .first()
    )
    if existing is None:
        existing = UserBlock(
            blocker_id=current_user.id,
            blocked_id=target.id,
            created_at=_utcnow(),
        )
        db.add(existing)

    # Immediately lock any shared DM threads in either pair order
    locked_count = (
        db.query(DMThread)
        .filter(
            or_(
                and_(
                    DMThread.user_a_id == current_user.id,
                    DMThread.user_b_id == target.id,
                ),
                and_(
                    DMThread.user_a_id == target.id,
                    DMThread.user_b_id == current_user.id,
                ),
            )
        )
        .update({DMThread.status: "locked_by_block"}, synchronize_session=False)
    )

    db.commit()
    db.refresh(existing)
    return BlockedUserResponse(
        blocked_user_id=target.id,
        display_name=target.display_name,
        handle=target.handle,
        created_at=existing.created_at,
        locked_dm_threads=int(locked_count or 0),
    )


@router.delete("/blocks/{blocked_user_id}", status_code=status.HTTP_204_NO_CONTENT)
def unblock_user(
    blocked_user_id: str,
    db: Session = Depends(get_db),
    current_user: User = Depends(get_current_user),
):
    """Removes a directional block created by the current user."""
    target_uuid = parse_uuid(blocked_user_id)
    if target_uuid is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Blocked user record not found.",
        )

    block = (
        db.query(UserBlock)
        .filter(
            UserBlock.blocker_id == current_user.id,
            UserBlock.blocked_id == target_uuid,
        )
        .first()
    )
    if not block:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Blocked user record not found.",
        )

    db.delete(block)
    db.commit()
    return None


# ---------------------------------------------------------------------------
# Keyword Filters
# ---------------------------------------------------------------------------


@router.get("/keywords", response_model=List[KeywordFilterResponse])
def list_keyword_filters(
    db: Session = Depends(get_db),
    current_user: User = Depends(get_current_user),
):
    """Lists all muted keywords configured by the current user."""
    rows = (
        db.query(UserKeywordFilter)
        .filter(UserKeywordFilter.user_id == current_user.id)
        .order_by(UserKeywordFilter.created_at.desc())
        .all()
    )
    return [KeywordFilterResponse.model_validate(row) for row in rows]


@router.post(
    "/keywords",
    response_model=KeywordFilterResponse,
    status_code=status.HTTP_201_CREATED,
)
def add_keyword_filter(
    payload: KeywordFilterCreate,
    db: Session = Depends(get_db),
    current_user: User = Depends(get_current_user),
):
    """Adds a normalized lowercase muted keyword (2..40 chars, max 50 per user)."""
    existing = (
        db.query(UserKeywordFilter)
        .filter(
            UserKeywordFilter.user_id == current_user.id,
            UserKeywordFilter.keyword == payload.keyword,
        )
        .first()
    )
    if existing is not None:
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail="This keyword is already in your muted list.",
        )

    total_count = (
        db.query(func.count(UserKeywordFilter.id))
        .filter(UserKeywordFilter.user_id == current_user.id)
        .scalar()
        or 0
    )
    if int(total_count) >= MAX_KEYWORD_FILTERS_PER_USER:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=f"You may mute at most {MAX_KEYWORD_FILTERS_PER_USER} keywords.",
        )

    item = UserKeywordFilter(
        user_id=current_user.id,
        keyword=payload.keyword,
    )
    db.add(item)
    db.commit()
    db.refresh(item)
    return KeywordFilterResponse.model_validate(item)


@router.delete("/keywords/{filter_id}", status_code=status.HTTP_204_NO_CONTENT)
def delete_keyword_filter(
    filter_id: str,
    db: Session = Depends(get_db),
    current_user: User = Depends(get_current_user),
):
    """Removes a muted keyword owned by the current user."""
    f_uuid = parse_uuid(filter_id)
    if f_uuid is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Keyword filter not found.",
        )

    item = (
        db.query(UserKeywordFilter)
        .filter(
            UserKeywordFilter.id == f_uuid,
            UserKeywordFilter.user_id == current_user.id,
        )
        .first()
    )
    if not item:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Keyword filter not found.",
        )

    db.delete(item)
    db.commit()
    return None


# ---------------------------------------------------------------------------
# Safety & CSAE Reports
# ---------------------------------------------------------------------------


@router.post(
    "/reports",
    response_model=SafetyReportResponse,
    status_code=status.HTTP_201_CREATED,
)
@limiter.limit("10/hour")
def submit_safety_report(
    request: Request,
    payload: SafetyReportCreate,
    db: Session = Depends(get_db),
    current_user: User = Depends(get_current_user),
):
    """
    Submits a trust & safety or CSAE report with automatic severity/SLA triage
    and a frozen evidence_snapshot preserved even if the target is later deleted.
    """
    now_utc = _utcnow()
    severity, sla_due_at = _compute_severity_and_sla(payload.reason, now_utc)
    cleaned_notes = payload.reporter_notes.strip() if payload.reporter_notes else None

    evidence_snapshot, inferred_user_id = _build_evidence_snapshot(
        db,
        target_type=payload.target_type,
        target_id=payload.target_id,
        reason=payload.reason,
        severity=severity,
        reporter_notes=cleaned_notes,
        now_utc=now_utc,
    )

    candidate_reported_id = payload.reported_user_id or inferred_user_id
    resolved_reported_user_id: Optional[uuid.UUID] = None
    if candidate_reported_id is not None:
        exists = (
            db.query(User.id).filter(User.id == candidate_reported_id).first()
        )
        if exists:
            resolved_reported_user_id = candidate_reported_id
        else:
            evidence_snapshot["reported_user_id_raw"] = str(candidate_reported_id)

    report = SafetyReport(
        reporter_id=current_user.id,
        reported_user_id=resolved_reported_user_id,
        target_type=payload.target_type,
        target_id=payload.target_id,
        reason=payload.reason,
        severity=severity,
        evidence_snapshot=evidence_snapshot,
        reporter_notes=cleaned_notes,
        status="open",
        sla_due_at=sla_due_at,
        created_at=now_utc,
    )
    db.add(report)
    db.commit()
    db.refresh(report)
    return SafetyReportResponse.model_validate(report)


@router.get("/reports/mine", response_model=List[MySafetyReportItem])
def list_my_safety_reports(
    db: Session = Depends(get_db),
    current_user: User = Depends(get_current_user),
):
    """Returns reports submitted by the current user (never exposes internal moderator notes)."""
    rows = (
        db.query(SafetyReport)
        .filter(SafetyReport.reporter_id == current_user.id)
        .order_by(SafetyReport.created_at.desc())
        .all()
    )
    return [MySafetyReportItem.model_validate(row) for row in rows]
