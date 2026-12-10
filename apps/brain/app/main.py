import hashlib
import hmac
import os
import time
from typing import Optional

from dotenv import find_dotenv, load_dotenv
from fastapi import APIRouter, FastAPI, HTTPException, Request, status
from fastapi.responses import JSONResponse

# Load environment variables early so env-gated tracing/clients see them
load_dotenv(find_dotenv(usecwd=True))

def _configure_tracing() -> None:
    """Enable LangSmith tracing only when API key is present; no-op otherwise."""
    api_key = os.getenv("LANGSMITH_API_KEY") or os.getenv("LANGCHAIN_API_KEY")
    if api_key and os.getenv("LANGCHAIN_TRACING_V2", "").lower() != "false":
        os.environ.setdefault("LANGCHAIN_TRACING_V2", "true")
        os.environ.setdefault("LANGCHAIN_API_KEY", api_key)
        os.environ.setdefault("LANGCHAIN_PROJECT", os.getenv("LANGCHAIN_PROJECT", "sentinel-brain"))

_configure_tracing()

from pydantic import BaseModel
from app.schemas import IngestRequest, IngestResponse, RagQueryRequest, RagQueryResponse
from app.rag import query_rag
from app.ingestion import ingest_md_files, ingest_vtt_files
from app.test_schemas import ChapterTestResponse, GenerateTestRequest
from app.test_generator import generate_chapter_test_from_request
from app.test_graph import get_test_run, start_test_run, submit_test_run_decision
from app.doubt_graph import ask_doubt_with_memory

class TestRunDecisionRequest(BaseModel):
    approved: bool
    feedback: Optional[str] = None

class DoubtQueryRequest(BaseModel):
    session_id: str
    query: str
    collection_name: str
    course_name: Optional[str] = None
    class_filter: Optional[str] = None
    subject_filter: Optional[str] = None
    model: Optional[str] = None
    system_prompt: Optional[str] = None

app = FastAPI(title="Sentinel Brain")

# ---------- Security / HMAC Configuration ----------
def get_hmac_secret() -> str:
    return (
        os.getenv("BRAIN_SHARED_SECRET")
        or os.getenv("HMAC_SECRET")
        or os.getenv("INTERNAL_API_SECRET")
        or "sentinel-brain-secret"
    )

MAX_TIMESTAMP_SKEW_SECONDS = 300  # 5 minutes tolerance for timestamp drift


@app.middleware("http")
async def hmac_security_middleware(request: Request, call_next):
    """
    HMAC Authentication Middleware.
    Validates HMAC-SHA256 signatures on internal protected routes between Express and FastAPI.
    """
    if os.getenv("DISABLE_HMAC_FOR_DEV", "false").lower() == "true":
        return await call_next(request)

    path = request.url.path
    # Protect /rag/* endpoints as well as direct /query and /ingest endpoints
    is_protected = path.startswith("/rag/") or path in ["/query", "/ingest"]

    if is_protected and request.method != "OPTIONS":
        signature = (
            request.headers.get("X-Signature")
            or request.headers.get("X-Brain-Signature")
            or request.headers.get("X-Hub-Signature-256")
        )
        if not signature:
            return JSONResponse(
                status_code=status.HTTP_401_UNAUTHORIZED,
                content={"detail": "Unauthorized: Missing HMAC signature header (X-Signature)"},
            )

        if signature.startswith("sha256="):
            signature = signature[7:]

        raw_body = await request.body()
        secret = get_hmac_secret().encode("utf-8")

        # Timestamp replay-attack validation
        timestamp = request.headers.get("X-Timestamp")
        if not timestamp:
            return JSONResponse(
                status_code=status.HTTP_401_UNAUTHORIZED,
                content={"detail": "Unauthorized: Missing X-Timestamp header"},
            )

        try:
            ts_val = float(timestamp)
            if ts_val > 1e11:  # Convert milliseconds to seconds if needed
                ts_val = ts_val / 1000.0
            if abs(time.time() - ts_val) > MAX_TIMESTAMP_SKEW_SECONDS:
                return JSONResponse(
                    status_code=status.HTTP_401_UNAUTHORIZED,
                    content={"detail": "Unauthorized: Request timestamp expired or skewed"},
                )
            # Compute signature with timestamp: hmac(timestamp.body)
            ts_message = timestamp.encode("utf-8") + b"." + raw_body
            expected_signature = hmac.new(secret, ts_message, hashlib.sha256).hexdigest()

            if not hmac.compare_digest(signature.lower(), expected_signature.lower()):
                return JSONResponse(
                    status_code=status.HTTP_401_UNAUTHORIZED,
                    content={"detail": "Unauthorized: Invalid HMAC signature"},
                )
        except ValueError:
            return JSONResponse(
                status_code=status.HTTP_401_UNAUTHORIZED,
                content={"detail": "Unauthorized: Invalid timestamp header format"},
            )

    response = await call_next(request)
    return response


# ---------- Routes ----------
rag_router = APIRouter(prefix="/rag", tags=["RAG"])


@app.get("/")
def root():
    return {"message": "Welcome to the Sentinel Brain API"}


@app.get("/health")
def health():
    return {"status": "ok"}


@rag_router.post("/query", response_model=RagQueryResponse)
def rag_query_endpoint(request: RagQueryRequest):
    try:
        return query_rag(request)
    except ValueError as e:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=str(e))
    except Exception as e:
        if getattr(e, "code", None) == "QDRANT_DIMENSION_MISMATCH" or "QDRANT_DIMENSION_MISMATCH" in str(e):
            raise HTTPException(
                status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
                detail="Course vector store is outdated. Please re-run ingestion.",
            )
        raise HTTPException(status_code=status.HTTP_500_INTERNAL_SERVER_ERROR, detail=str(e))


@rag_router.post("/doubt")
def doubt_endpoint(request: DoubtQueryRequest):
    """Memory-enabled doubt query endpoint with follow-up rewriting."""
    try:
        return ask_doubt_with_memory(
            session_id=request.session_id,
            query=request.query,
            collection_name=request.collection_name,
            class_filter=request.class_filter,
            subject_filter=request.subject_filter,
            model=request.model,
            course_name=request.course_name,
            system_prompt=request.system_prompt,
        )
    except ValueError as e:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=str(e))
    except Exception as e:
        raise HTTPException(status_code=status.HTTP_500_INTERNAL_SERVER_ERROR, detail=str(e))


@rag_router.post("/ingest", response_model=IngestResponse)
def rag_ingest_endpoint(request: IngestRequest):
    try:
        files_to_process = request.files if request.files else request.file_paths
        result = ingest_md_files(
            course={"courseId": request.course_id, "qdrantCollection": request.collection_name},
            files=files_to_process,
            force_recreate=request.force_recreate,
            chapter=request.chapter,
            class_name=request.class_name,
            subject=request.subject,
        )
        return IngestResponse(
            upserted=result["upserted"],
            processed_files=result["processedFiles"],
            total_files=result["totalFiles"],
        )
    except ValueError as e:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=str(e))
    except Exception as e:
        raise HTTPException(status_code=status.HTTP_500_INTERNAL_SERVER_ERROR, detail=str(e))


@rag_router.post("/generate-test", response_model=ChapterTestResponse)
def generate_test_endpoint(request: GenerateTestRequest):
    """Generate a structured, curriculum-aligned chapter test."""
    try:
        return generate_chapter_test_from_request(request)
    except ValueError as e:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=str(e))
    except RuntimeError as e:
        raise HTTPException(status_code=status.HTTP_502_BAD_GATEWAY, detail=str(e))
    except Exception as e:
        raise HTTPException(status_code=status.HTTP_500_INTERNAL_SERVER_ERROR, detail=str(e))


@rag_router.post("/test-runs")
def create_test_run_endpoint(request: GenerateTestRequest):
    """Start an asynchronous LangGraph test generation pipeline run."""
    try:
        run_data = start_test_run(
            collection_name=request.collection_name,
            class_level=request.class_level,
            subject=request.subject,
            chapter_number=request.chapter_number,
            model=request.model,
        )
        return {
            "run_id": run_data.get("run_id"),
            "status": run_data.get("status", "awaiting_approval"),
            "draft": run_data.get("draft"),
            "verification": run_data.get("verification"),
            "meta": run_data.get("meta"),
            "events": run_data.get("events", []),
        }
    except Exception as e:
        raise HTTPException(status_code=status.HTTP_500_INTERNAL_SERVER_ERROR, detail=str(e))


@rag_router.post("/test-runs/{run_id}/decision")
def test_run_decision_endpoint(run_id: str, request: TestRunDecisionRequest):
    """Submit human approval or rejection to resume a paused test run."""
    res = submit_test_run_decision(run_id=run_id, approved=request.approved, feedback=request.feedback)
    if res is None:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=f"Test run '{run_id}' not found.")
    return {
        "run_id": run_id,
        "status": res.get("status"),
        "draft": res.get("draft"),
        "verification": res.get("verification"),
        "meta": res.get("meta"),
        "events": res.get("events", []),
        "decision": res.get("decision"),
    }


@rag_router.get("/test-runs/{run_id}")
def get_test_run_endpoint(run_id: str):
    """Retrieve state snapshot for an existing test run."""
    res = get_test_run(run_id=run_id)
    if res is None:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=f"Test run '{run_id}' not found.")
    return {
        "run_id": run_id,
        "status": res.get("status", "awaiting_approval"),
        "draft": res.get("draft"),
        "verification": res.get("verification"),
        "meta": res.get("meta"),
        "events": res.get("events", []),
        "decision": res.get("decision"),
    }


# Include the /rag router
app.include_router(rag_router)

# Aliases for direct /query and /ingest endpoints
@app.post("/query", response_model=RagQueryResponse, include_in_schema=False)
def query_alias(request: RagQueryRequest):
    return rag_query_endpoint(request)


@app.post("/ingest", response_model=IngestResponse, include_in_schema=False)
def ingest_alias(request: IngestRequest):
    return rag_ingest_endpoint(request)
