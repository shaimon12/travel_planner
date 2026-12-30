from fastapi import APIRouter, Depends, HTTPException, status
from sqlalchemy import func
from sqlalchemy.orm import Session

from app.core.database import get_db
from app.core.security import (
    create_access_token,
    get_current_user,
    get_password_hash,
    parse_uuid,
    verify_password,
)
from app.models.trip import Trip
from app.models.user import AuthIdentity, User
from app.schemas.user import Token, UserCreate, UserLogin, UserResponse

router = APIRouter(prefix="/auth", tags=["Authentication"])


@router.post("/register", response_model=Token, status_code=status.HTTP_201_CREATED)
def register(user_in: UserCreate, db: Session = Depends(get_db)):
    """
    Registers a new user with a hashed password, creates an email AuthIdentity row,
    and returns a JWT access token. If an optional guest_trip_id refers to an
    unclaimed guest trip, claims that trip for the new user.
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
