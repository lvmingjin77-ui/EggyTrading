from __future__ import annotations

from contextlib import asynccontextmanager

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from .api.routes import build_router
from .config import ensure_runtime_dirs, get_settings
from .services.factory import build_services


settings = get_settings()
ensure_runtime_dirs(settings)
services = build_services(settings)


@asynccontextmanager
async def lifespan(app: FastAPI):
    services.database.initialize()
    services.bootstrap_service.ensure_sample_dataset()
    try:
        yield
    finally:
        services.decision_agent_service.llm_client.close()


app = FastAPI(
    title="Eggy Quant Research API",
    version="0.9.0",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

app.include_router(build_router(services))
