from fastapi import APIRouter

from app.schemas.base import HealthResponse
from app.schemas.research import KnowledgeSearchRequest, QuantTaskRequest, QuantTaskResponse
from app.services.orchestrator import orchestrator


router = APIRouter()


@router.get("/ping", response_model=HealthResponse)
def ping() -> HealthResponse:
    return HealthResponse(status="ok", message="pong")


@router.post("/research/run", response_model=QuantTaskResponse)
def run_quant_research(payload: QuantTaskRequest) -> QuantTaskResponse:
    return orchestrator.run(payload)


@router.post("/knowledge/search")
def search_knowledge(payload: KnowledgeSearchRequest) -> dict:
    return orchestrator.search_knowledge(payload.query, payload.top_k)


@router.get("/catalog/templates")
def get_strategy_templates() -> dict:
    return {"templates": orchestrator.catalog.list_templates()}


@router.get("/system/topology")
def get_system_topology() -> dict:
    return orchestrator.topology()


@router.get("/experiments/recent")
def get_recent_experiments(limit: int = 10) -> dict:
    return {"items": orchestrator.experiment_store.recent(limit=limit)}
