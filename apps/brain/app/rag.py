import os
import time
from typing import Any, Dict, List, Optional
from dotenv import find_dotenv, load_dotenv
from groq import Groq
from nomic import embed
from qdrant_client import QdrantClient
from qdrant_client.http import models

from app.query_norm import normalize_query
from app.schemas import RagQueryRequest, RagQueryResponse, Source

# Load environment variables
_env_file = find_dotenv(usecwd=True)
if not _env_file or not os.path.exists(_env_file):
    _curr = os.path.dirname(os.path.abspath(__file__))
    for _ in range(5):
        _target = os.path.join(_curr, ".env")
        if os.path.exists(_target):
            _env_file = _target
            break
        _curr = os.path.dirname(_curr)
load_dotenv(_env_file)

# ---------- Configuration ----------
def get_embedding_model() -> str:
    return os.getenv("NOMIC_EMBEDDING_MODEL", "nomic-embed-text-v1.5")

def get_default_groq_model() -> str:
    return os.getenv("GROQ_MODEL", "openai/gpt-oss-120b")


def get_min_confidence() -> float:
    raw = os.getenv("RAG_MIN_CONFIDENCE", "0.65")
    try:
        return float(raw)
    except (TypeError, ValueError):
        return 0.65


LOW_CONFIDENCE_MESSAGE = (
    "This was not found in the textbook. "
    "Please try rephrasing your question or pick a chapter."
)


# ---------- Lazy / Reusable Clients ----------
_groq_client: Optional[Groq] = None
_qdrant_client: Optional[QdrantClient] = None


def get_groq_client() -> Groq:
    global _groq_client
    if _groq_client is None:
        api_key = os.getenv("GROQ_API_KEY") or os.getenv("GROK_API_KEY")
        _groq_client = Groq(api_key=api_key)
    return _groq_client


def get_qdrant_client() -> QdrantClient:
    global _qdrant_client
    if _qdrant_client is None:
        url = os.getenv("QDRANT_URL", "http://localhost:6333")
        api_key = os.getenv("QDRANT_API_KEY")
        _qdrant_client = QdrantClient(
            url=url,
            port=443 if url.startswith("https") else 6333,
            timeout=60,
            api_key=api_key,
            check_compatibility=False,
            prefer_grpc=False,
        )
    return _qdrant_client



import nomic

_nomic_authenticated = False

def ensure_nomic_auth():
    global _nomic_authenticated
    if not _nomic_authenticated:
        key = os.getenv("NOMIC_API_KEY")
        if key:
            try:
                nomic.login(key)
            except Exception:
                pass
        _nomic_authenticated = True

def get_embedding(text: str, model: Optional[str] = None) -> List[float]:
    """Generate query embedding vector using Nomic embed."""
    ensure_nomic_auth()
    embedding_model = model or get_embedding_model()
    output = embed.text(
        texts=[text],
        model=embedding_model,
        task_type="search_query",
    )
    return output["embeddings"][0]



def get_system_prompt(
    course_name: str = "",
    class_name: Optional[str] = None,
    subject: Optional[str] = None,
) -> str:
    """Build NCERT tutor system prompt from course_name, class, and subject."""
    parts = []
    if class_name:
        parts.append(f"Class {class_name}")
    if subject:
        parts.append(str(subject))
    class_subj = " ".join(parts).strip()

    if course_name and class_subj and course_name.lower() != class_subj.lower():
        target = f"{course_name} ({class_subj})"
    else:
        target = class_subj or course_name or "NCERT"

    return (
        f"You are a helpful NCERT tutor for {target}.\n"
        "Follow these rules strictly:\n"
        "1. Answer ONLY from the provided textbook context. Do not use outside knowledge or invent facts not present in the context.\n"
        "2. If the provided context does not answer the question, say clearly that it is not covered in the textbook.\n"
        "3. Never mention MERN, coding, programming, web development, or any other courses, and never include any 'motivation tip' or external links.\n"
        "4. Reply in the student's language (English, Hindi, or Hinglish) matching how the question is asked.\n"
        "5. Keep answers short and simple for a school student, and use numbered steps (1., 2., 3.) for procedures or processes.\n"
        "6. Reply in the same script as the student's question: keep Romanized Hinglish in Roman script, and use Devanagari only if the student's question is in Devanagari."
    )


def similarity_search(
    collection_name: str, 
    query: str, 
    limit: int = 4,
    class_filter: Optional[str] = None,
    subject_filter: Optional[str] = None,
) -> List[Dict[str, Any]]:
    """Retrieve relevant chunks from Qdrant vector store."""
    if not collection_name:
        raise ValueError("collectionName is required for retrieval")

    client = get_qdrant_client()
    query_vector = get_embedding(query)

    query_filter = None
    must_conditions = []
    if class_filter:
        class_val = str(class_filter)
        must_conditions.append(
            models.Filter(
                should=[
                    models.FieldCondition(key="class_name", match=models.MatchValue(value=class_val)),
                    models.FieldCondition(key="class", match=models.MatchValue(value=class_val)),
                ]
            )
        )
    if subject_filter:
        subj_val = str(subject_filter)
        subj_variants = list(dict.fromkeys([subj_val, subj_val.lower(), subj_val.capitalize(), subj_val.upper()]))
        must_conditions.append(
            models.Filter(
                should=[
                    models.FieldCondition(key="subject", match=models.MatchValue(value=variant))
                    for variant in subj_variants
                ]
            )
        )
    
    if must_conditions:
        query_filter = models.Filter(must=must_conditions)

    try:
        results = client.query_points(
            collection_name=collection_name,
            query=query_vector,
            query_filter=query_filter,
            limit=limit,
            with_payload=True,
        )
        points = results.points
    except Exception as error:
        err_msg = str(error)
        if "Index required but not found for" in err_msg:
            # Self-healing: automatically create missing payload keyword index and retry
            import re
            match = re.search(r'Index required but not found for ["\\]*(\w+)["\\]*', err_msg)
            if match:
                missing_field = match.group(1)
                try:
                    client.create_payload_index(
                        collection_name=collection_name,
                        field_name=missing_field,
                        field_schema=models.PayloadSchemaType.KEYWORD,
                    )
                    results = client.query_points(
                        collection_name=collection_name,
                        query=query_vector,
                        query_filter=query_filter,
                        limit=limit,
                        with_payload=True,
                    )
                    points = results.points
                except Exception:
                    raise error
            else:
                raise error
        elif "Vector dimension error" in err_msg or "dimension mismatch" in err_msg.lower():
            mismatch_err = RuntimeError("QDRANT_DIMENSION_MISMATCH: Vector dimension error")
            setattr(mismatch_err, "code", "QDRANT_DIMENSION_MISMATCH")
            setattr(mismatch_err, "details", {"message": err_msg})
            raise mismatch_err from error
        else:
            raise error

    docs = []
    for point in points:
        payload = point.payload or {}
        text = (
            payload.get("page_content")
            or payload.get("text")
            or payload.get("content")
            or ""
        )
        score = float(point.score) if point.score is not None else 0.0
        docs.append({
            "chunk_text": text,
            "score": score,
            "payload": payload,
        })

    return docs


def ask(
    query: str,
    opts: Optional[Dict[str, Any]] = None,
    *,
    collection_name: Optional[str] = None,
    course_name: Optional[str] = None,
    model: Optional[str] = None,
    limit: int = 4,
    class_filter: Optional[str] = None,
    subject_filter: Optional[str] = None,
    system_prompt: Optional[str] = None,
) -> Dict[str, Any]:
    """
    Ported ask() function.
    Uses Nomic embeddings, Qdrant similarity search, and Groq for chat completions.
    """
    opts = opts or {}
    collection = collection_name or opts.get("collectionName") or opts.get("collection_name")
    course = course_name or opts.get("courseName") or opts.get("course_name") or ""
    chosen_model = model or opts.get("model") or get_default_groq_model()

    if not collection:
        raise ValueError("collectionName is required for retrieval")

    start_time = time.time()

    target_class_filter = class_filter or opts.get("class_filter") or opts.get("class_name") or opts.get("className") or opts.get("class")
    target_subject_filter = subject_filter or opts.get("subject_filter") or opts.get("subject")

    # 1. Normalize query for retrieval only (keep original query for answer language)
    normalized_query, normalization_status = normalize_query(query)

    # 2. Retrieve context from Qdrant
    docs = similarity_search(
        collection_name=collection, 
        query=normalized_query, 
        limit=limit,
        class_filter=target_class_filter,
        subject_filter=target_subject_filter,
    )
    chunks_retrieved = len(docs)
    confidence = (sum(d["score"] for d in docs) / len(docs)) if docs else 0.0
    min_confidence = get_min_confidence()
    gated = (chunks_retrieved == 0) or (confidence < min_confidence)

    if gated:
        answer = LOW_CONFIDENCE_MESSAGE
    else:
        context = "\n\n".join(d["chunk_text"] for d in docs if d.get("chunk_text"))[:3500]

        # 2. Build Prompts
        resolved_system_prompt = (
            system_prompt
            or opts.get("system_prompt")
            or opts.get("systemPrompt")
            or get_system_prompt(
                course_name=course,
                class_name=target_class_filter,
                subject=target_subject_filter,
            )
        )
        user_prompt = f"Context (from textbook materials):\n{context}\n\nQuestion: {query}"

        # 3. LLM Completion via Groq
        groq = get_groq_client()
        completion = groq.chat.completions.create(
            model=chosen_model,
            temperature=0.2,
            max_tokens=1000,
            messages=[
                {"role": "system", "content": resolved_system_prompt},
                {"role": "user", "content": user_prompt},
            ],
        )

        answer = (completion.choices[0].message.content or "").strip()

    latency_ms = int((time.time() - start_time) * 1000)

    sources = [Source(chunk_text=d["chunk_text"], score=d["score"]) for d in docs if d.get("chunk_text")]

    return {
        "answer": answer,
        "sources": [s.model_dump() for s in sources],
        "confidence": confidence,
        "meta": {
            "latencyMs": latency_ms,
            "course": course,
            "collection": collection,
            "model": chosen_model,
            "chunks_retrieved": chunks_retrieved,
            "gated": gated,
            "min_confidence": min_confidence,
            "normalized_query": normalized_query,
            "normalization": normalization_status,
        },
    }


def query_rag(request: RagQueryRequest) -> RagQueryResponse:
    """Helper method to process a RagQueryRequest schema and return a RagQueryResponse."""
    course = request.course_name or request.course_id or ""
    result = ask(
        query=request.query,
        collection_name=request.collection_name,
        course_name=course,
        model=request.model,
        class_filter=request.class_filter,
        subject_filter=request.subject_filter,
        system_prompt=request.system_prompt,
    )
    return RagQueryResponse(
        answer=result["answer"],
        sources=[Source(**s) for s in result["sources"]],
        confidence=result["confidence"],
        meta=result["meta"],
    )
