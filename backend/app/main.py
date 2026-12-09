from fastapi import FastAPI

app = FastAPI(
    title="Intelligent Serverless Autoscaling",
    description="An intelligent autoscaling system using predictive workload analysis.",
    version="1.0.0",
)


@app.get("/")
def root():
    return {
        "message": "Intelligent Serverless Autoscaling API is running"
    }


@app.get("/health")
def health_check():
    return {
        "status": "healthy"
    }