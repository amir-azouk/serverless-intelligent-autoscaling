
from pydantic import BaseModel, Field
from datetime import datetime


class OrderCreate(BaseModel):
    product_id: str = Field(min_length=1)
    quantity: int = Field(gt=0, le=100)


class OrderResponse(BaseModel):
    order_id: str
    product_id: str
    quantity: int
    status: str
    processing_time_ms: float
    timestamp: datetime
