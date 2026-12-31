from datetime import datetime, timezone

from fastapi import APIRouter, Depends, HTTPException, status
from sqlalchemy import func, or_
from sqlalchemy.orm import Session

from app.core.database import get_db
from app.core.security import (
    create_access_token,
    get_current_user,
    get_password_hash,
    hash_user_id,
    parse_uuid,
    verify_password,
)
from app.models.safety import ModerationAction, SafetyReport, UserBlock, UserKeywordFilter
from app.models.social import (
    DMThread,
    Hangout,
    HangoutMember,
    Message,
    SoloProfile,
    TravelIntentWindow,
)
from app.models.trip import Trip
from app.models.user import (
    AccountDeletionRequest,
    AuthIdentity,
    DevicePushToken,
    User,
    UserConsent,
)
from app.schemas.user import (
    AccountDeleteRequest,
    AccountDeleteResponse,
    ConsentCreate,
    ConsentResponse,
    DEFAULT_POLICY_VERSION,
    Token,
    UserCreate,
    UserLogin,
    UserResponse,
)

router = APIRouter(prefix="/auth", tags=["Authentication"])


@router.post("/register", response_model=Token, status_code=status.HTTP_201_CREATED)
def register(user_in: UserCreate, db: Session = Depends(get_db)):
    """
    Registers a new user with a hashed password, creates an email AuthIdentity row,
    optionally records ToS/Privacy consents, and returns a JWT access token. If an
    optional guest_trip_id refers to an unclaimed guest trip, claims that trip for
    the new user.
    """
    normalized_email = user_in.email.strip().lower()

    existing_user = (
        db.query(User).filter(func.lower(User.email) == normalized_email).first()
    )
    if existing_user:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="A user with this email address already exists.",
        )

    if len(user_in.password.strip()) < 6:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Password must be at least 6 characters long.",
        )

    hashed_pw = get_password_hash(user_in.password)
    new_user = User(
        email=normalized_email,
        display_name=user_in.resolved_display_name(normalized_email),
        hashed_password=hashed_pw,
    )
    db.add(new_user)
    db.flush()

    email_identity = AuthIdentity(
        user_id=new_user.id,
        provider="email",
        provider_subject=normalized_email,
        provider_email=normalized_email,
    )
    db.add(email_identity)

    if user_in.accepted_policies:
        u_hash = hash_user_id(new_user.id)
        policy_ver = (user_in.policy_version or DEFAULT_POLICY_VERSION).strip()[:32]
        for ctype in ("tos", "privacy_policy"):
            db.add(
                UserConsent(
                    user_id=new_user.id,
                    user_hash=u_hash,
                    consent_type=ctype,
                    policy_version=policy_ver,
                    source_platform=user_in.source_platform,
                )
            )

    # Claim guest trip only if guest_trip_id refers to an unclaimed guest trip
    if user_in.guest_trip_id:
        guest_trip_uuid = parse_uuid(user_in.guest_trip_id)
        if guest_trip_uuid is not None:
            guest_trip = (
                db.query(Trip)
                .filter(
                    Trip.id == guest_trip_uuid,
                    Trip.is_guest.is_(True),
                    Trip.user_id.is_(None),
                    Trip.deleted_at.is_(None),
                )
                .first()
            )
            if guest_trip:
                guest_trip.user_id = new_user.id
                guest_trip.is_guest = False

    db.commit()
    db.refresh(new_user)

    access_token = create_access_token(subject=new_user.id)
    return Token(
        access_token=access_token,
        token_type="bearer",
        user=UserResponse.model_validate(new_user),
    )


@router.post("/login", response_model=Token)
def login(login_in: UserLogin, db: Session = Depends(get_db)):
    """Verifies active user email/password credentials and returns a JWT access token."""
    normalized_email = login_in.email.strip().lower()
    user = (
        db.query(User)
        .filter(func.lower(User.email) == normalized_email)
        .first()
    )

    if (
        not user
        or user.status != "active"
        or not user.hashed_password
        or not verify_password(login_in.password, user.hashed_password)
    ):
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Incorrect email or password.",
            headers={"WWW-Authenticate": "Bearer"},
        )

    access_token = create_access_token(subject=user.id)
    return Token(
        access_token=access_token,
        token_type="bearer",
        user=UserResponse.model_validate(user),
    )


@router.get("/me", response_model=UserResponse)
def get_me(current_user: User = Depends(get_current_user)):
    """Retrieves profile information for the currently authenticated user."""
    return UserResponse.model_validate(current_user)


@router.post(
    "/consent",
    response_model=ConsentResponse,
    status_code=status.HTTP_201_CREATED,
)
def log_consent(
    consent_in: ConsentCreate,
    db: Session = Depends(get_db),
    current_user: User = Depends(get_current_user),
):
    """Records a legal or feature consent row with a salted HMAC audit hash."""
    consent = UserConsent(
        user_id=current_user.id,
        user_hash=hash_user_id(current_user.id),
        consent_type=consent_in.consent_type,
        policy_version=consent_in.policy_version.strip(),
        source_platform=consent_in.source_platform,
    )
    db.add(consent)
    db.commit()
    db.refresh(consent)
    return ConsentResponse.model_validate(consent)


@router.delete("/account", response_model=AccountDeleteResponse)
def delete_account(
    payload: AccountDeleteRequest,
    db: Session = Depends(get_db),
    current_user: User = Depends(get_current_user),
):
    """
    Permanently deletes the authenticated user's account and personal data while
    preserving salted HMAC-SHA256 audit hashes on compliance and moderation rows
    and scrubbing message bodies to '[deleted]'.
    """
    if payload.confirm_text != "DELETE":
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail='Please type "DELETE" to confirm permanent account deletion.',
        )

    if current_user.hashed_password:
        if not payload.password or not verify_password(
            payload.password, current_user.hashed_password
        ):
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail="Incorrect password.",
            )

    now_utc = datetime.now(timezone.utc)
    uid = current_user.id
    u_hash = hash_user_id(uid)

    # 1. Preserve compliance & moderation audit trails with salted hash and null user_id
    db.query(UserConsent).filter(UserConsent.user_id == uid).update(
        {UserConsent.user_id: None, UserConsent.user_hash: u_hash},
        synchronize_session=False,
    )
    db.query(AccountDeletionRequest).filter(
        AccountDeletionRequest.user_id == uid
    ).update(
        {AccountDeletionRequest.user_id: None, AccountDeletionRequest.user_hash: u_hash},
        synchronize_session=False,
    )
    db.query(ModerationAction).filter(ModerationAction.target_user_id == uid).update(
        {
            ModerationAction.target_user_id: None,
            ModerationAction.target_user_hash: u_hash,
        },
        synchronize_session=False,
    )
    db.query(ModerationAction).filter(ModerationAction.moderator_id == uid).update(
        {ModerationAction.moderator_id: None},
        synchronize_session=False,
    )
    db.query(SafetyReport).filter(SafetyReport.reporter_id == uid).update(
        {SafetyReport.reporter_id: None},
        synchronize_session=False,
    )
    db.query(SafetyReport).filter(SafetyReport.reported_user_id == uid).update(
        {SafetyReport.reported_user_id: None},
        synchronize_session=False,
    )
    db.query(Hangout).filter(Hangout.creator_user_id == uid).update(
        {Hangout.creator_user_id: None},
        synchronize_session=False,
    )

    # 2. Scrub user-authored messages and detach sender_id
    db.query(Message).filter(Message.sender_id == uid).update(
        {
            Message.body: "[deleted]",
            Message.sender_id: None,
            Message.deleted_at: now_utc,
        },
        synchronize_session=False,
    )

    # 3. Record completed deletion request (with user_id=None and salted user_hash)
    deletion_record = AccountDeletionRequest(
        user_id=None,
        user_hash=u_hash,
        requested_via=payload.requested_via,
        status="completed",
        requested_at=now_utc,
        completed_at=now_utc,
    )
    db.add(deletion_record)

    # 4. Remove push tokens, social/safety personal rows, and detach forked trip refs
    db.query(DevicePushToken).filter(DevicePushToken.user_id == uid).delete(
        synchronize_session=False
    )
    db.query(UserBlock).filter(
        or_(UserBlock.blocker_id == uid, UserBlock.blocked_id == uid)
    ).delete(synchronize_session=False)
    db.query(UserKeywordFilter).filter(UserKeywordFilter.user_id == uid).delete(
        synchronize_session=False
    )
    db.query(TravelIntentWindow).filter(TravelIntentWindow.user_id == uid).delete(
        synchronize_session=False
    )
    db.query(HangoutMember).filter(HangoutMember.user_id == uid).delete(
        synchronize_session=False
    )
    db.query(DMThread).filter(
        or_(DMThread.user_a_id == uid, DMThread.user_b_id == uid)
    ).delete(synchronize_session=False)
    db.query(SoloProfile).filter(SoloProfile.user_id == uid).delete(
        synchronize_session=False
    )

    user_trip_ids = [
        row[0] for row in db.query(Trip.id).filter(Trip.user_id == uid).all()
    ]
    if user_trip_ids:
        db.query(Trip).filter(Trip.forked_from_trip_id.in_(user_trip_ids)).update(
            {Trip.forked_from_trip_id: None},
            synchronize_session=False,
        )

    # 5. Delete user row (cascades auth_identities, trips, trip_days, trip_items, checklist)
    db.delete(current_user)
    db.commit()

    return AccountDeleteResponse(
        status="deleted",
        deletion_request_id=deletion_record.id,
        message="Your account and personal data have been permanently deleted.",
    )
