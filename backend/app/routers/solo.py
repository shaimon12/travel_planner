"""Solo Meetups API: 18+ onboarding, double-blind city/date overlap waitlist, and feature-flagged public hangouts."""
import uuid
from datetime import datetime, timezone
from typing import List, Optional, Set

from fastapi import APIRouter, Depends, HTTPException, Query, Request, status
from sqlalchemy import func, or_
from sqlalchemy.orm import Session

from app.core.database import get_db
from app.core.limiter import limiter
from app.core.security import get_current_user, hash_user_id, parse_uuid
from app.models.safety import UserBlock, UserKeywordFilter
from app.models.social import Hangout, HangoutMember, SoloProfile, TravelIntentWindow
from app.models.spatial import Destination
from app.models.trip import Trip
from app.models.user import User, UserConsent
from app.schemas.social import (
    HangoutCreate,
    HangoutListResponse,
    HangoutResponse,
    OverlapStatusResponse,
    SoloOnboardingRequest,
    SoloProfileResponse,
    SoloProfileUpdate,
    TravelIntentWindowCreate,
    TravelIntentWindowResponse,
)
from app.schemas.user import DEFAULT_POLICY_VERSION

router = APIRouter(prefix="/solo", tags=["Solo Meetups"])

BELOW_THRESHOLD_LABEL = (
    "Early waitlist — we'll notify you once more solo travelers overlap"
)


def _utcnow() -> datetime:
    return datetime.now(timezone.utc)


def _as_utc(dt: datetime) -> datetime:
    if dt.tzinfo is None:
        return dt.replace(tzinfo=timezone.utc)
    return dt.astimezone(timezone.utc)


def get_bidirectional_blocked_user_ids(db: Session, user_id: uuid.UUID) -> Set[uuid.UUID]:
    """Returns all user IDs that the given user has blocked or been blocked by."""
    rows = (
        db.query(UserBlock.blocker_id, UserBlock.blocked_id)
        .filter(
            or_(
                UserBlock.blocker_id == user_id,
                UserBlock.blocked_id == user_id,
            )
        )
        .all()
    )
    blocked: Set[uuid.UUID] = set()
    for blocker_id, blocked_id in rows:
        if blocker_id != user_id:
            blocked.add(blocker_id)
        if blocked_id != user_id:
            blocked.add(blocked_id)
    return blocked


def _serialize_solo_profile(
    user: User, profile: Optional[SoloProfile]
) -> SoloProfileResponse:
    if profile is None:
        return SoloProfileResponse(
            user_id=user.id,
            is_18_plus=bool(user.is_18_plus),
            age_verification_method=user.age_verification_method,
            age_verified_at=user.age_verified_at,
            is_enabled=False,
            bio_short=None,
            languages=[],
            travel_style_tags=[],
            dm_preference="after_shared_hangout",
            visibility_status="paused",
            updated_at=None,
        )
    return SoloProfileResponse(
        user_id=user.id,
        is_18_plus=bool(user.is_18_plus),
        age_verification_method=user.age_verification_method,
        age_verified_at=user.age_verified_at,
        is_enabled=bool(profile.is_enabled),
        bio_short=profile.bio_short,
        languages=list(profile.languages or []),
        travel_style_tags=list(profile.travel_style_tags or []),
        dm_preference=profile.dm_preference,
        visibility_status=profile.visibility_status,
        updated_at=profile.updated_at,
    )


def _require_solo_eligible(db: Session, user: User) -> SoloProfile:
    """Enforces 18+ attestation and opted-in solo profile before solo social actions."""
    if not user.is_18_plus:
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail="18+ verification and Solo Meetups onboarding are required before using this feature.",
        )
    profile = (
        db.query(SoloProfile).filter(SoloProfile.user_id == user.id).first()
    )
    if not profile or not profile.is_enabled:
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail="Solo Meetups matching is not enabled on your profile. Enable it first.",
        )
    return profile


def _resolve_active_destination(db: Session, slug: str) -> Destination:
    normalized = slug.strip().lower()
    destination = (
        db.query(Destination)
        .filter(Destination.slug == normalized, Destination.is_active.is_(True))
        .first()
    )
    if not destination:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Destination '{slug}' not found.",
        )
    return destination


def compute_double_blind_overlap(
    db: Session,
    window: TravelIntentWindow,
    destination: Destination,
) -> OverlapStatusResponse:
    """
    Portable SQLite + Postgres double-blind overlap count.
    Never exposes overlapping users' IDs, handles, names, or exact travel dates.
    """
    blocked_ids = get_bidirectional_blocked_user_ids(db, window.user_id)
    query = (
        db.query(func.count(func.distinct(TravelIntentWindow.user_id)))
        .join(User, User.id == TravelIntentWindow.user_id)
        .join(SoloProfile, SoloProfile.user_id == TravelIntentWindow.user_id)
        .filter(
            TravelIntentWindow.destination_id == window.destination_id,
            TravelIntentWindow.user_id != window.user_id,
            TravelIntentWindow.opt_in_matching.is_(True),
            TravelIntentWindow.status.in_(("waitlist", "active")),
            TravelIntentWindow.start_date <= window.end_date,
            TravelIntentWindow.end_date >= window.start_date,
            User.status == "active",
            User.is_18_plus.is_(True),
            SoloProfile.is_enabled.is_(True),
            SoloProfile.visibility_status == "active",
        )
    )
    if blocked_ids:
        query = query.filter(TravelIntentWindow.user_id.notin_(blocked_ids))

    overlap_count = int(query.scalar() or 0)
    threshold = int(destination.solo_min_overlap_threshold or 3)

    if overlap_count < threshold:
        return OverlapStatusResponse(
            overlap_state="below_threshold",
            anonymized_count=None,
            threshold=threshold,
            display_label=BELOW_THRESHOLD_LABEL,
        )

    return OverlapStatusResponse(
        overlap_state="threshold_met",
        anonymized_count=overlap_count,
        threshold=threshold,
        display_label=f"{overlap_count} solo travelers overlap your dates",
    )


def _serialize_window(
    db: Session, window: TravelIntentWindow, destination: Destination
) -> TravelIntentWindowResponse:
    overlap = compute_double_blind_overlap(db, window, destination)
    return TravelIntentWindowResponse(
        id=window.id,
        destination_id=window.destination_id,
        destination_slug=destination.slug,
        destination_name=destination.name,
        is_solo_enabled=bool(destination.is_solo_enabled),
        trip_id=window.trip_id,
        start_date=window.start_date,
        end_date=window.end_date,
        opt_in_matching=bool(window.opt_in_matching),
        notify_on_threshold=bool(window.notify_on_threshold),
        status=window.status,
        created_at=window.created_at,
        overlap_state=overlap.overlap_state,
        anonymized_count=overlap.anonymized_count,
        threshold=overlap.threshold,
        display_label=overlap.display_label,
    )


def _serialize_hangout(
    db: Session,
    hangout: Hangout,
    destination: Destination,
    viewer_id: uuid.UUID,
) -> HangoutResponse:
    active_members = (
        db.query(HangoutMember)
        .filter(
            HangoutMember.hangout_id == hangout.id,
            HangoutMember.status.in_(("joined", "checked_in")),
        )
        .all()
    )
    attendee_count = len(active_members)
    is_joined = any(m.user_id == viewer_id for m in active_members)
    is_host = hangout.creator_user_id == viewer_id

    host_display_name = "Dayfold Traveler"
    if hangout.creator_user_id:
        host_user = (
            db.query(User.display_name)
            .filter(User.id == hangout.creator_user_id)
            .first()
        )
        if host_user and host_user[0]:
            host_display_name = host_user[0]

    return HangoutResponse(
        id=hangout.id,
        destination_id=hangout.destination_id,
        destination_slug=destination.slug,
        destination_name=destination.name,
        creator_user_id=hangout.creator_user_id,
        host_display_name=host_display_name,
        title=hangout.title,
        description=hangout.description,
        category=hangout.category,
        public_venue_name=hangout.public_venue_name,
        meeting_area_label=hangout.meeting_area_label,
        venue_lat=hangout.venue_lat,
        venue_lon=hangout.venue_lon,
        starts_at=_as_utc(hangout.starts_at),
        ends_at=_as_utc(hangout.ends_at),
        max_attendees=hangout.max_attendees,
        attendee_count=attendee_count,
        is_joined=is_joined,
        is_host=is_host,
        status=hangout.status,
        created_at=_as_utc(hangout.created_at),
    )


# ---------------------------------------------------------------------------
# 1. 18+ Gate & Solo Profile
# ---------------------------------------------------------------------------


@router.get("/profile", response_model=SoloProfileResponse)
def get_solo_profile(
    db: Session = Depends(get_db),
    current_user: User = Depends(get_current_user),
):
    """Returns the user's 18+ verification status and solo matching profile (safe defaults if unset)."""
    profile = (
        db.query(SoloProfile).filter(SoloProfile.user_id == current_user.id).first()
    )
    return _serialize_solo_profile(current_user, profile)


@router.post("/onboarding", response_model=SoloProfileResponse)
def complete_solo_onboarding(
    payload: SoloOnboardingRequest,
    db: Session = Depends(get_db),
    current_user: User = Depends(get_current_user),
):
    """
    Completes 18+ self-attestation and community guidelines acceptance, records
    salted audit consents, and enables the user's opt-in SoloProfile.
    """
    if not payload.confirm_18_plus:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="You must confirm you are 18 or older to enable Solo Meetups.",
        )
    if not payload.accept_community_guidelines:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="You must accept the Dayfold Community Guidelines to continue.",
        )

    now_utc = _utcnow()
    policy_ver = (payload.policy_version or DEFAULT_POLICY_VERSION).strip()[:32]
    u_hash = hash_user_id(current_user.id)

    current_user.is_18_plus = True
    current_user.age_verified_at = now_utc
    current_user.age_verification_method = "self_attest"

    for ctype in (
        "age_18_plus_attestation",
        "community_guidelines",
        "solo_matching_opt_in",
    ):
        db.add(
            UserConsent(
                user_id=current_user.id,
                user_hash=u_hash,
                consent_type=ctype,
                policy_version=policy_ver,
                source_platform=payload.source_platform,
                accepted_at=now_utc,
            )
        )

    profile = (
        db.query(SoloProfile).filter(SoloProfile.user_id == current_user.id).first()
    )
    if profile is None:
        profile = SoloProfile(
            user_id=current_user.id,
            is_enabled=True,
            visibility_status="active",
            bio_short=payload.bio_short.strip() if payload.bio_short else None,
            languages=payload.languages or [],
            travel_style_tags=payload.travel_style_tags or [],
            dm_preference=payload.dm_preference or "after_shared_hangout",
        )
        db.add(profile)
    else:
        profile.is_enabled = True
        if profile.visibility_status != "shadow_hidden":
            profile.visibility_status = "active"
        if payload.bio_short is not None:
            profile.bio_short = payload.bio_short.strip() or None
        if payload.languages is not None:
            profile.languages = payload.languages
        if payload.travel_style_tags is not None:
            profile.travel_style_tags = payload.travel_style_tags
        if payload.dm_preference is not None:
            profile.dm_preference = payload.dm_preference

    db.commit()
    db.refresh(current_user)
    db.refresh(profile)
    return _serialize_solo_profile(current_user, profile)


@router.patch("/profile", response_model=SoloProfileResponse)
def update_solo_profile(
    patch: SoloProfileUpdate,
    db: Session = Depends(get_db),
    current_user: User = Depends(get_current_user),
):
    """Updates opt-in solo profile fields, visibility pause state, or revokes matching."""
    if (patch.is_enabled is True or patch.visibility_status == "active") and not current_user.is_18_plus:
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail="18+ verification is required before enabling Solo Meetups.",
        )

    now_utc = _utcnow()
    profile = (
        db.query(SoloProfile).filter(SoloProfile.user_id == current_user.id).first()
    )
    if profile is None:
        profile = SoloProfile(
            user_id=current_user.id,
            is_enabled=False,
            visibility_status="paused",
            languages=[],
            travel_style_tags=[],
            dm_preference="after_shared_hangout",
        )
        db.add(profile)

    if patch.bio_short is not None:
        profile.bio_short = patch.bio_short.strip() or None
    if patch.languages is not None:
        profile.languages = patch.languages
    if patch.travel_style_tags is not None:
        profile.travel_style_tags = patch.travel_style_tags
    if patch.dm_preference is not None:
        profile.dm_preference = patch.dm_preference

    if patch.is_enabled is False:
        profile.is_enabled = False
        if profile.visibility_status != "shadow_hidden":
            profile.visibility_status = "paused"
        # Log revocation on active solo_matching_opt_in consents
        db.query(UserConsent).filter(
            UserConsent.user_id == current_user.id,
            UserConsent.consent_type == "solo_matching_opt_in",
            UserConsent.revoked_at.is_(None),
        ).update({UserConsent.revoked_at: now_utc}, synchronize_session=False)
    elif patch.is_enabled is True:
        profile.is_enabled = True
        if profile.visibility_status != "shadow_hidden":
            profile.visibility_status = patch.visibility_status or "active"
        has_active_consent = (
            db.query(UserConsent.id)
            .filter(
                UserConsent.user_id == current_user.id,
                UserConsent.consent_type == "solo_matching_opt_in",
                UserConsent.revoked_at.is_(None),
            )
            .first()
        )
        if not has_active_consent:
            db.add(
                UserConsent(
                    user_id=current_user.id,
                    user_hash=hash_user_id(current_user.id),
                    consent_type="solo_matching_opt_in",
                    policy_version=DEFAULT_POLICY_VERSION,
                    source_platform="web",
                    accepted_at=now_utc,
                )
            )
    elif patch.visibility_status is not None:
        if profile.visibility_status != "shadow_hidden":
            profile.visibility_status = patch.visibility_status

    db.commit()
    db.refresh(profile)
    return _serialize_solo_profile(current_user, profile)


# ---------------------------------------------------------------------------
# 2. Double-Blind City + Date-Window Overlap (Waitlist-First)
# ---------------------------------------------------------------------------


@router.get("/windows", response_model=List[TravelIntentWindowResponse])
def list_travel_windows(
    db: Session = Depends(get_db),
    current_user: User = Depends(get_current_user),
):
    """Lists current user's active/waitlist travel windows with anonymized overlap status."""
    rows = (
        db.query(TravelIntentWindow, Destination)
        .join(Destination, Destination.id == TravelIntentWindow.destination_id)
        .filter(
            TravelIntentWindow.user_id == current_user.id,
            TravelIntentWindow.status.in_(("waitlist", "active")),
        )
        .order_by(
            TravelIntentWindow.start_date.asc(),
            TravelIntentWindow.created_at.desc(),
        )
        .all()
    )
    return [_serialize_window(db, win, dest) for win, dest in rows]


@router.post(
    "/windows",
    response_model=TravelIntentWindowResponse,
    status_code=status.HTTP_201_CREATED,
)
@limiter.limit("15/hour")
def create_travel_window(
    request: Request,
    payload: TravelIntentWindowCreate,
    db: Session = Depends(get_db),
    current_user: User = Depends(get_current_user),
):
    """
    Creates an opt-in city + date travel window for double-blind overlap detection.
    Intentionally stores no hotel, street address, or live GPS coordinates.
    """
    _require_solo_eligible(db, current_user)
    destination = _resolve_active_destination(db, payload.destination_slug)

    linked_trip_id: Optional[uuid.UUID] = None
    if payload.trip_id is not None:
        trip = (
            db.query(Trip)
            .filter(
                Trip.id == payload.trip_id,
                Trip.user_id == current_user.id,
                Trip.deleted_at.is_(None),
            )
            .first()
        )
        if not trip:
            raise HTTPException(
                status_code=status.HTTP_404_NOT_FOUND,
                detail="Referenced trip was not found.",
            )
        linked_trip_id = trip.id

    duplicate = (
        db.query(TravelIntentWindow)
        .filter(
            TravelIntentWindow.user_id == current_user.id,
            TravelIntentWindow.destination_id == destination.id,
            TravelIntentWindow.start_date == payload.start_date,
            TravelIntentWindow.end_date == payload.end_date,
            TravelIntentWindow.status.in_(("waitlist", "active")),
        )
        .first()
    )
    if duplicate is not None:
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail="You already have a travel window for this city and exact date range.",
        )

    window_status = "active" if destination.is_solo_enabled else "waitlist"
    window = TravelIntentWindow(
        user_id=current_user.id,
        destination_id=destination.id,
        trip_id=linked_trip_id,
        start_date=payload.start_date,
        end_date=payload.end_date,
        opt_in_matching=True,
        notify_on_threshold=payload.notify_on_threshold,
        status=window_status,
    )
    db.add(window)
    db.commit()
    db.refresh(window)
    return _serialize_window(db, window, destination)


@router.delete("/windows/{window_id}", status_code=status.HTTP_204_NO_CONTENT)
def delete_travel_window(
    window_id: str,
    db: Session = Depends(get_db),
    current_user: User = Depends(get_current_user),
):
    """Deletes a travel intent window owned by the current user."""
    win_uuid = parse_uuid(window_id)
    if win_uuid is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Travel window not found.",
        )

    window = (
        db.query(TravelIntentWindow)
        .filter(
            TravelIntentWindow.id == win_uuid,
            TravelIntentWindow.user_id == current_user.id,
        )
        .first()
    )
    if not window:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Travel window not found.",
        )

    db.delete(window)
    db.commit()
    return None


# ---------------------------------------------------------------------------
# 3. Feature-Flagged Public Hangouts
# ---------------------------------------------------------------------------


@router.get("/hangouts", response_model=HangoutListResponse)
def list_public_hangouts(
    destination_slug: str = Query(..., min_length=1, max_length=100),
    db: Session = Depends(get_db),
    current_user: User = Depends(get_current_user),
):
    """
    Lists upcoming scheduled public hangouts for an activated city, excluding
    bidirectionally blocked hosts and hangouts matching the viewer's muted keywords.
    """
    _require_solo_eligible(db, current_user)
    destination = _resolve_active_destination(db, destination_slug)

    if not destination.is_solo_enabled:
        return HangoutListResponse(
            destination_slug=destination.slug,
            destination_name=destination.name,
            destination_solo_enabled=False,
            hangouts=[],
        )

    now_utc = _utcnow()
    blocked_ids = get_bidirectional_blocked_user_ids(db, current_user.id)
    muted_keywords = [
        row[0].lower()
        for row in db.query(UserKeywordFilter.keyword)
        .filter(UserKeywordFilter.user_id == current_user.id)
        .all()
        if row[0]
    ]

    candidates = (
        db.query(Hangout)
        .filter(
            Hangout.destination_id == destination.id,
            Hangout.status == "scheduled",
        )
        .order_by(Hangout.starts_at.asc())
        .all()
    )

    visible: List[HangoutResponse] = []
    for hangout in candidates:
        if _as_utc(hangout.ends_at) < now_utc:
            continue
        if hangout.creator_user_id and hangout.creator_user_id in blocked_ids:
            continue
        searchable_text = f"{hangout.title or ''} {hangout.description or ''}".lower()
        if muted_keywords and any(kw in searchable_text for kw in muted_keywords):
            continue
        visible.append(_serialize_hangout(db, hangout, destination, current_user.id))

    return HangoutListResponse(
        destination_slug=destination.slug,
        destination_name=destination.name,
        destination_solo_enabled=True,
        hangouts=visible,
    )


@router.post(
    "/hangouts",
    response_model=HangoutResponse,
    status_code=status.HTTP_201_CREATED,
)
@limiter.limit("10/hour")
def create_public_hangout(
    request: Request,
    payload: HangoutCreate,
    db: Session = Depends(get_db),
    current_user: User = Depends(get_current_user),
):
    """Creates a small-group public hangout in an enabled city and joins creator as host."""
    _require_solo_eligible(db, current_user)
    destination = _resolve_active_destination(db, payload.destination_slug)

    if not destination.is_solo_enabled:
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail=(
                f"{destination.name} is currently in waitlist mode. "
                "Public hangouts unlock once enough solo travelers overlap."
            ),
        )

    starts_utc = _as_utc(payload.starts_at)
    ends_utc = _as_utc(payload.ends_at)
    if ends_utc <= starts_utc:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="ends_at must be after starts_at.",
        )

    hangout = Hangout(
        destination_id=destination.id,
        creator_user_id=current_user.id,
        title=payload.title.strip(),
        description=payload.description.strip() if payload.description else None,
        category=payload.category,
        public_venue_name=payload.public_venue_name.strip(),
        meeting_area_label=payload.meeting_area_label.strip(),
        venue_lat=payload.venue_lat,
        venue_lon=payload.venue_lon,
        starts_at=starts_utc,
        ends_at=ends_utc,
        max_attendees=payload.max_attendees,
        status="scheduled",
    )
    db.add(hangout)
    db.flush()

    host_member = HangoutMember(
        hangout_id=hangout.id,
        user_id=current_user.id,
        role="host",
        status="joined",
    )
    db.add(host_member)
    db.commit()
    db.refresh(hangout)
    return _serialize_hangout(db, hangout, destination, current_user.id)


@router.post("/hangouts/{hangout_id}/join", response_model=HangoutResponse)
def join_public_hangout(
    hangout_id: str,
    db: Session = Depends(get_db),
    current_user: User = Depends(get_current_user),
):
    """Joins an upcoming public hangout, enforcing capacity limits and host block rules."""
    _require_solo_eligible(db, current_user)

    h_uuid = parse_uuid(hangout_id)
    if h_uuid is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Hangout not found.",
        )

    hangout = (
        db.query(Hangout)
        .filter(Hangout.id == h_uuid, Hangout.status == "scheduled")
        .first()
    )
    if not hangout:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Hangout not found or no longer scheduled.",
        )

    destination = (
        db.query(Destination).filter(Destination.id == hangout.destination_id).first()
    )
    if not destination or not destination.is_solo_enabled:
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail="Hangouts are not enabled for this destination.",
        )

    if hangout.creator_user_id:
        blocked_ids = get_bidirectional_blocked_user_ids(db, current_user.id)
        if hangout.creator_user_id in blocked_ids:
            raise HTTPException(
                status_code=status.HTTP_403_FORBIDDEN,
                detail="You cannot join this hangout.",
            )

    existing_member = (
        db.query(HangoutMember)
        .filter(
            HangoutMember.hangout_id == hangout.id,
            HangoutMember.user_id == current_user.id,
        )
        .first()
    )
    if existing_member:
        if existing_member.status in ("joined", "checked_in"):
            return _serialize_hangout(db, hangout, destination, current_user.id)
        if existing_member.status == "removed":
            raise HTTPException(
                status_code=status.HTTP_403_FORBIDDEN,
                detail="You cannot rejoin this hangout.",
            )

    active_count = (
        db.query(func.count(HangoutMember.user_id))
        .filter(
            HangoutMember.hangout_id == hangout.id,
            HangoutMember.status.in_(("joined", "checked_in")),
        )
        .scalar()
        or 0
    )
    if int(active_count) >= hangout.max_attendees:
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail="This hangout has reached its maximum attendee limit.",
        )

    if existing_member:
        existing_member.status = "joined"
        existing_member.joined_at = _utcnow()
    else:
        db.add(
            HangoutMember(
                hangout_id=hangout.id,
                user_id=current_user.id,
                role="member",
                status="joined",
            )
        )

    db.commit()
    return _serialize_hangout(db, hangout, destination, current_user.id)


@router.post("/hangouts/{hangout_id}/leave", response_model=HangoutResponse)
def leave_public_hangout(
    hangout_id: str,
    db: Session = Depends(get_db),
    current_user: User = Depends(get_current_user),
):
    """Leaves a public hangout the current user has joined."""
    h_uuid = parse_uuid(hangout_id)
    if h_uuid is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Hangout not found.",
        )

    hangout = db.query(Hangout).filter(Hangout.id == h_uuid).first()
    if not hangout:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Hangout not found.",
        )

    member = (
        db.query(HangoutMember)
        .filter(
            HangoutMember.hangout_id == hangout.id,
            HangoutMember.user_id == current_user.id,
            HangoutMember.status.in_(("joined", "checked_in")),
        )
        .first()
    )
    if not member:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="You are not currently joined to this hangout.",
        )

    member.status = "left"
    db.commit()

    destination = (
        db.query(Destination).filter(Destination.id == hangout.destination_id).first()
    )
    return _serialize_hangout(db, hangout, destination, current_user.id)
