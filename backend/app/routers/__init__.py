from fastapi import APIRouter

from app.routers.account import router as account_router
from app.routers.auth import router as auth_router
from app.routers.destinations import router as destinations_router
from app.routers.health import router as health_router
from app.routers.share import router as share_router
from app.routers.trips import router as trips_router

api_router = APIRouter()
api_router.include_router(health_router)
api_router.include_router(auth_router)
api_router.include_router(account_router)
api_router.include_router(destinations_router)
api_router.include_router(trips_router)
api_router.include_router(share_router)

__all__ = ["api_router"]
