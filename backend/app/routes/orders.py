
from fastapi import APIRouter

from app.schemas.orders import OrderCreate, OrderResponse
from app.services.order_service import process_order

router = APIRouter()


@router.post("/orders", response_model=OrderResponse)
def create_order(order: OrderCreate):
    return process_order(order)
