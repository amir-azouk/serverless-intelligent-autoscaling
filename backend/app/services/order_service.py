
import time
from datetime import datetime, timezone
from uuid import uuid4

from app.schemas.orders import OrderCreate, OrderResponse


def process_order(order: OrderCreate) -> OrderResponse:
    start_time = time.perf_counter()

    # Simulate order-processing work.
    time.sleep(0.05)

    processing_time = (time.perf_counter() - start_time) * 1000

    return OrderResponse(
        order_id=str(uuid4()),
        product_id=order.product_id,
        quantity=order.quantity,
        status="completed",
        processing_time_ms=round(processing_time, 2),
        timestamp=datetime.now(timezone.utc),
    )
