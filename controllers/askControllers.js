import crypto from "crypto";
import NodeCache from "node-cache";
import { ask } from "../config/genai.js";
import { Course } from "../models/Course.model.js";
import { Message } from "../models/Message.model.js";

const courseCache = new NodeCache({ stdTTL: 600 }); // Cache courses for 10 minutes
const DOUBT_TIMEOUT_MS = 25000;

const callPythonBrainEndpoint = async ({
  brainUrl,
  secret,
  endpointPath,
  body,
  timeoutMs,
}) => {
  const payload = JSON.stringify(body);
  const timestamp = Date.now().toString();
  const messageToSign = timestamp + "." + payload;
  const signature = crypto.createHmac("sha256", secret).update(messageToSign).digest("hex");

  const controller = new AbortController();
  const timer = timeoutMs
    ? setTimeout(() => controller.abort(new Error(`Brain request timeout after ${timeoutMs}ms`)), timeoutMs)
    : null;

  try {
    const brainRes = await fetch(`${brainUrl}${endpointPath}`, {
      method: "POST",
      headers: {
        "Content-Type": "application/json",
        "X-Signature": signature,
        "X-Timestamp": timestamp,
      },
      body: payload,
      signal: controller.signal,
    });

    if (!brainRes.ok) {
      const errorData = await brainRes.json().catch(() => ({}));
      if (brainRes.status === 503 && errorData?.detail?.includes?.("outdated")) {
        const mismatchErr = new Error("Course vector store is outdated");
        mismatchErr.code = "QDRANT_DIMENSION_MISMATCH";
        mismatchErr.details = errorData?.detail || null;
        throw mismatchErr;
      }
      const err = new Error(errorData?.detail || `Brain API error: ${brainRes.statusText}`);
      err.status = brainRes.status;
      throw err;
    }

    return await brainRes.json();
  } finally {
    if (timer) clearTimeout(timer);
  }
};

export const askQuestion = async (req, res, next) => {
  try {
    const { query, coursename, courseId } = req.body;
    if (!query) return res.status(400).json({ error: "Missing query" });

    const selectedCourseId = courseId || coursename; // backward compat
    if (!selectedCourseId) {
      return res.status(400).json({ error: "Missing courseId" });
    }

    // Check cache for course
    let course = courseCache.get(selectedCourseId);
    if (!course) {
      course = await Course.findOne({ courseId: selectedCourseId }).lean();
      if (course) {
        courseCache.set(selectedCourseId, course);
      }
    }

    if (!course || !course.isActive) {
      return res.status(404).json({ error: "Course not found or inactive" });
    }

    const rawClientSessionId = req.body?.sessionId || req.body?.clientSessionId;
    const clientSessionId =
      typeof rawClientSessionId === "string" && rawClientSessionId.trim()
        ? rawClientSessionId.trim()
        : crypto.randomUUID();

    const userId = req.user?.id || req.user?._id?.toString();
    const started = Date.now();
    let answer;
    const usePythonBrain = String(process.env.USE_PYTHON_BRAIN).toLowerCase() === "true" || process.env.USE_PYTHON_BRAIN === "1";
    const useDoubtGraph = String(process.env.USE_DOUBT_GRAPH).toLowerCase() === "true" || process.env.USE_DOUBT_GRAPH === "1";
    const brainUrl = process.env.BRAIN_URL || "http://localhost:8000";
    const secret = process.env.BRAIN_SHARED_SECRET || process.env.HMAC_SECRET || "sentinel-brain-secret";

    const queryBody = {
      query,
      collection_name: course.qdrantCollection,
      course_id: course.courseId,
      course_name: course.name,
      ...(req.body?.class_filter ? { class_filter: req.body.class_filter } : {}),
      ...(req.body?.subject_filter ? { subject_filter: req.body.subject_filter } : {}),
    };

    try {
      let doubtSucceeded = false;

      if (useDoubtGraph) {
        if (!userId) {
          throw new Error("Authenticated user id is required for doubt sessions");
        }
        try {
          const doubtData = await callPythonBrainEndpoint({
            brainUrl,
            secret,
            endpointPath: "/rag/doubt",
            body: {
              session_id: `${userId}:${clientSessionId}`,
              query,
              collection_name: course.qdrantCollection,
              course_name: course.name,
              ...(req.body?.class_filter ? { class_filter: req.body.class_filter } : {}),
              ...(req.body?.subject_filter ? { subject_filter: req.body.subject_filter } : {}),
            },
            timeoutMs: DOUBT_TIMEOUT_MS,
          });
          answer = doubtData.answer;
          doubtSucceeded = true;
        } catch (doubtErr) {
          if (doubtErr?.code === "QDRANT_DIMENSION_MISMATCH") {
            throw doubtErr;
          }
          console.warn("Doubt endpoint failed, falling back to /rag/query:", doubtErr.message);
        }
      }

      if (!doubtSucceeded) {
        let querySucceeded = false;
        if (usePythonBrain || useDoubtGraph) {
          try {
            const data = await callPythonBrainEndpoint({
              brainUrl,
              secret,
              endpointPath: "/rag/query",
              body: queryBody,
            });
            answer = data.answer;
            querySucceeded = true;
          } catch (queryErr) {
            if (queryErr?.code === "QDRANT_DIMENSION_MISMATCH" || !useDoubtGraph) {
              throw queryErr;
            }
            console.warn("/rag/query fallback failed, falling back to Node ask():", queryErr.message);
          }
        }

        if (!querySucceeded) {
          // Node.js genai.js fallback
          ({ answer } = await ask(query, {
            courseName: course.name,
            collectionName: course.qdrantCollection,
          }));
        }
      }
    } catch (err) {
      if (err?.code === "QDRANT_DIMENSION_MISMATCH") {
        return res.status(503).json({
          error: "VECTOR_DIMENSION_MISMATCH",
          message:
            "Course vector store is outdated. Please re-run ingestion for this course to regenerate embeddings.",
          details: err.details || null,
        });
      }
      throw err;
    }


    const latencyMs = Date.now() - started;

    // fire-and-forget logging
    Message.create({
      userId: req.user?._id || null,
      courseId: course.courseId,
      query,
      answer,
      latencyMs,
    }).catch(e => console.warn("message log failed", e.message));

    res.json({
      ragAnswer: answer,
      sessionId: clientSessionId,
      meta: { latencyMs, course: course.courseId },
      quota: req.rateLimit ?? null,
    });
  } catch (err) {
    if (err?.code === "QDRANT_DIMENSION_MISMATCH") {
      return res.status(503).json({
        error: "VECTOR_DIMENSION_MISMATCH",
        message:
          "Course vector store is outdated. Please re-run ingestion for this course to regenerate embeddings.",
        details: err.details || null,
      });
    }
    console.error("Error in askQuestion:", err); // More detailed error logging
    res.status(500).json({
      error: "Error processing your request",
      details: process.env.NODE_ENV === "development" ? err.message : undefined,
    });
  }
};