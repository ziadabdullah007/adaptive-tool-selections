from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from app.api.routes import analytics, health, tasks


app = FastAPI(
    title="Adaptive Tool Selection API",
    version="1.0.0",
    description="Three-agent adaptive tool-selection research prototype",
)


from fastapi.middleware.cors import CORSMiddleware

app.add_middleware(
    CORSMiddleware,
    allow_origins=[
        "https://adaptive-tool-selection-frontend.onrender.com",
    ],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


app.add_middleware(
    CORSMiddleware,
    allow_origins=[
        "http://localhost:5173",
        "http://127.0.0.1:5173",
    ],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

app.include_router(health.router)
app.include_router(tasks.router)
app.include_router(analytics.router)


@app.get("/")
def root():
    return {
        "message": "Adaptive Tool Selection API",
        "docs": "/docs",
    }
