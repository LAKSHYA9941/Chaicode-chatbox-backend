# Brain Implementation Progress

## STEP 3 — Make fallbacks visible
- **Status:** Complete
- **Files Changed:** `apps/brain/app/test_schemas.py`, `apps/brain/app/test_generator.py`
- **How to Test:** Send `POST /rag/generate-test` with `{"collection_name":"science_grade_7","class_level":"7","subject":"Science","chapter_number":"2"}`. Check that response includes `meta` with `generator_provider`, `generator_model`, `verifier_provider`, `verifier_model`, `degraded`, and `latency_ms: {fetch, generate, verify, repair, total}`.

## STEP 4 — Eval harness + draft eval set
- **Status:** Complete
- **Files Changed:** `apps/brain/evals/class7_science.jsonl`, `apps/brain/evals/run_eval.py`
- **How to Test:** Run `python apps/brain/evals/run_eval.py`. It benchmarks retrieval hit rate, answers with batched LLM-judge scoring, evaluates out-of-scope confidence filtering, prints a summary table, and writes results to `apps/brain/evals/results.json`.

## STEP 5 — LangGraph test pipeline
- **Status:** Complete
- **Files Changed:** `apps/brain/app/test_graph.py`, `apps/brain/app/main.py`
- **How to Test:** Send `POST /rag/test-runs` with `{"collection_name":"science_grade_7","class_level":"7","subject":"Science","chapter_number":"2"}`. Verify returned `run_id`, `status: "awaiting_approval"`, draft, and audit events. Send `POST /rag/test-runs/{run_id}/decision` with `{"approved": true}` to resume to `"completed"`. Send `GET /rag/test-runs/{run_id}` to inspect state, and test unknown `run_id` for clean 404.

## STEP 6a — Express gateway proxy
- **Status:** Complete
- **Files Changed:** `controllers/testControllers.js`, `routes/testRoutes.js`, `index.js`
- **How to Test:** Start Express and Brain; call `POST /api/tests` (authenticated), `GET /api/tests/:runId` (authenticated), and `POST /api/tests/:runId/decision` (authenticated + superuser).

## STEP 6b — Next.js Frontend
- **Status:** Complete
- **Files Changed:** `Chaicode-chatbox-frontend/src/hooks/useTestRun.js`, `Chaicode-chatbox-frontend/src/app/Tests/page.js`
- **How to Test:** Open `/Tests` in Next.js while logged in, select a chapter, click "Start Test Pipeline", inspect draft/verification/degraded badges, and approve/reject as superuser.

## STEP 6c — Memory-enabled doubt flow
- **Status:** Complete
- **Files Changed:** `apps/brain/app/doubt_graph.py`, `apps/brain/app/main.py`
- **How to Test:** Send `POST /rag/doubt` with `{"session_id":"s1","query":"What is litmus?","collection_name":"science_grade_7","class_filter":"7","subject_filter":"Science"}`, then follow up with `{"session_id":"s1","query":"aage?","collection_name":"science_grade_7","class_filter":"7","subject_filter":"Science"}`.

## STEP 6d — Env-gated tracing
- **Status:** Complete
- **Files Changed:** `apps/brain/app/main.py`
- **How to Test:** Set `LANGSMITH_API_KEY` (or `LANGCHAIN_API_KEY`) in `.env` to enable `LANGCHAIN_TRACING_V2=true` (`LANGCHAIN_PROJECT=sentinel-brain`); leave unset for a no-op.

## PART 1 — Split test_generator.py into app/test/
- **Status:** Complete (on branch `refactor/split-test-generator`; `ingest_vtt_files` exists as alias in `app/ingestion.py`)
- **Files Changed:** `apps/brain/app/test/{__init__,retrieval,context,prompts,llm_json,verification,postprocess,pipeline}.py`, `apps/brain/app/test_generator.py`
- **How to Test:** Run `py_compile` on `app/test/*.py` and `app/test_generator.py`, `python -c "import app.main"`, and `TestClient` `GET`/`POST` unknown `run_id` 404 check.

## PART 2 — Hinglish query normalization + retrieval probe
- **Status:** Complete (adopted Variant B: normalized query with existing `search_query` embedding; `RAG_MIN_CONFIDENCE=0.65` unchanged)
- **Files Changed:** `apps/brain/app/query_norm.py`, `apps/brain/app/rag.py`, `apps/brain/app/doubt_graph.py`, `apps/brain/evals/probe_hinglish.py`, `apps/brain/evals/probe_results.json`
- **How to Test:** Run `evals/probe_hinglish.py` for the 4-variant retrieval-only comparison, and verify `meta.normalized_query` / `meta.normalization` on `/rag/query` and `/rag/doubt`.

## PART 0 — Harden /rag/doubt memory + script rule
- **Status:** Partial (rewrite + retrieval + memory isolation verified; live Groq answer completion blocked by expired `GROQ_API_KEY` 401)
- **Files Changed:** `apps/brain/app/doubt_graph.py`, `apps/brain/app/rag.py`
- **How to Test:** Run `py_compile` on `doubt_graph.py` and `rag.py`; send 3 `/rag/doubt` turns (`s1` turn 1, `s1` `"aage?"`, `s2` `"aage?"`) with valid `GROQ_API_KEY`.

## PART 1 — Express /rag/doubt proxy + fallback
- **Status:** Complete
- **Files Changed:** `controllers/askControllers.js`
- **How to Test:** Set `USE_DOUBT_GRAPH=true`, `POST /api/ask` with `{query, courseId, sessionId}`; verify `/rag/doubt` receives `session_id = ${req.user.id}:${sessionId}` with HMAC + 25s timeout and falls back to `/rag/query` then Node `ask()` on error.

## PART 2 — Frontend sessionId lifecycle
- **Status:** Complete
- **Files Changed:** `Chaicode-chatbox-frontend/src/hooks/useChat.js`
- **How to Test:** Run `node --check Chaicode-chatbox-frontend/src/hooks/useChat.js`; open Dashboard chat, send two turns, clear chat or switch course, and verify a fresh UUID `sessionId` is sent.

## PART 3 — End-to-end verification notes
- **Status:** Complete (note: LangGraph `MemorySaver` stores session memory in-process and is lost on Brain server restart)
- **Files Changed:** `apps/brain/PROGRESS.md`
- **How to Test:** Login in frontend, ask `"What is litmus?"` then `"aage?"` in the same course; verify follow-up stays on litmus, and reset occurs on clear-chat/course switch.

## THIN GATEWAY PART 0 — Inventory
- **Status:** Complete (read-only grep across controllers, routes, services, config, scripts, index.js, package.json)
- **Importers of `config/genai.js`:** `controllers/adminController.js`, `controllers/askControllers.js`, `controllers/voiceController.js`, `services/ingestionService.js`, `config/ingest.js`, `index.js`
- **Importers of `services/ingestionService.js`:** `controllers/adminController.js`

## THIN GATEWAY PART 1 — Brain-only Q&A
- **Status:** Complete (`USE_DOUBT_GRAPH ? /rag/doubt : /rag/query`; `USE_PYTHON_BRAIN` ignored; 503 on brain failure)
- **Files Changed:** `controllers/askControllers.js`
- **How to Test:** Mock `fetch` for 200 and 503 against `askQuestion` with `USE_DOUBT_GRAPH` true/false.

## THIN GATEWAY PART 2 — Delete voice feature
- **Status:** Complete (deleted `controllers/voiceController.js` and `routes/voiceRoutes.js`; removed `/api/voice` from `index.js`)
- **Files Changed:** `index.js`, deleted `controllers/voiceController.js`, `routes/voiceRoutes.js`
- **How to Test:** Confirm `index.js` imports cleanly and `/api/voice` is not mounted.

## THIN GATEWAY PART 3 & 4 — Markdown memory ingestion proxy
- **Status:** Complete (`/rag/ingest` already accepts JSON `files: [{originalname, content}]`, so Brain was left untouched; fixed missing `X-Timestamp` HMAC header in Express)
- **Files Changed:** `routes/adminRoutes.js`, `controllers/adminController.js`
- **How to Test:** Upload a `.md` file via `/api/admin/ingest/:courseId` (accepted, no disk temp file) and a `.vtt` file (rejected with 400).

## THIN GATEWAY PART 5 — Delete Qdrant files and prune packages
- **Status:** Complete (deleted `services/ingestionService.js`, `config/ingest.js`, `config/genai.js`, `dim.js`, `test-qdrant.js`; removed `@qdrant/js-client-rest`, `langchain`, `@langchain/*`, `@huggingface/inference`, `neo4j-driver`, `node-webvtt`, `openai`, `zod`; kept `multer`)
- **Files Changed:** `index.js`, `package.json`, `package-lock.json`
- **How to Test:** Run `node --check` on touched JS files and verify Express grep + mocked tests.
