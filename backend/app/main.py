from fastapi import FastAPI

from app.routes.orders import router as orders_router

app = FastAPI(
    title="Intelligent Serverless Autoscaling",
    description="Simulated order-processing application for autoscaling experiments.",
    version="1.0.0",
)


@app.get("/")
def root():
    return {
        "message": "Intelligent Serverless Autoscaling Application"
    }


@app.get("/health")
def health_check():
    return {"status": "healthy"}


app.include_router(orders_router)
