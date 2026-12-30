from fastapi import FastAPI

app = FastAPI(
    title="EvalForge",
    description="AI Evaluation and Reliability Platform",
    version="0.1.0",
)


@app.get("/")
def root():
    return {
        "project": "EvalForge",
        "status": "running",
        "version": "0.1.0",
    }


@app.get("/health")
def health_check():
    return {
        "status": "healthy",
        "service": "evalforge-api",
    }