import crypto from "crypto";
import NodeCache from "node-cache";
import { Course } from "../models/Course.model.js";
import { Message } from "../models/Message.model.js";

const courseCache = new NodeCache({ stdTTL: 600 }); // Cache courses for 10 minutes
const BRAIN_TIMEOUT_MS = 25000;

const callPythonBrainEndpoint = async ({
  brainUrl,
  secret,
  endpointPath,
  body,
  timeoutMs = BRAIN_TIMEOUT_MS,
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
      const err = new Error(errorData?.detail || `Brain API error: ${brainRes.statusText}`);
      err.status = brainRes.status;
      err.details = errorData?.detail || null;
      if (brainRes.status === 503 && errorData?.detail?.includes?.("outdated")) {
        err.code = "VECTOR_DIMENSION_MISMATCH";
      }
      throw err;
    }

    return await brainRes.json();
  } finally {
    if (timer) clearTimeout(timer);
  }
};

export const askQuestion = async (req, res) => {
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
    const useDoubtGraph =
      String(process.env.USE_DOUBT_GRAPH).toLowerCase() === "true" ||
      process.env.USE_DOUBT_GRAPH === "1";
    const brainUrl = (process.env.BRAIN_URL || "http://localhost:8000").replace(/\/+$/, "");
    const secret = process.env.BRAIN_SHARED_SECRET || process.env.HMAC_SECRET || "sentinel-brain-secret";

    let endpointPath = "/rag/query";
    let body = {
      query,
      collection_name: course.qdrantCollection,
      course_id: course.courseId,
      course_name: course.name,
      ...(req.body?.class_filter ? { class_filter: req.body.class_filter } : {}),
      ...(req.body?.subject_filter ? { subject_filter: req.body.subject_filter } : {}),
    };

    if (useDoubtGraph) {
      if (!userId) {
        return res.status(401).json({ error: "Authentication required for chat sessions" });
      }
      endpointPath = "/rag/doubt";
      body = {
        session_id: `${userId}:${clientSessionId}`,
        query,
        collection_name: course.qdrantCollection,
        course_name: course.name,
        ...(req.body?.class_filter ? { class_filter: req.body.class_filter } : {}),
        ...(req.body?.subject_filter ? { subject_filter: req.body.subject_filter } : {}),
      };
    }

    let brainData;
    try {
      brainData = await callPythonBrainEndpoint({
        brainUrl,
        secret,
        endpointPath,
        body,
        timeoutMs: BRAIN_TIMEOUT_MS,
      });
    } catch (err) {
      console.error(`Brain request failed (${endpointPath}):`, {
        message: err.message,
        status: err.status,
        code: err.code,
        details: err.details || null,
      });
      if (err?.code === "VECTOR_DIMENSION_MISMATCH") {
        return res.status(503).json({
          error: "VECTOR_DIMENSION_MISMATCH",
          message:
            "Course vector store is outdated. Please re-run ingestion for this course to regenerate embeddings.",
        });
      }
      return res.status(503).json({
        error: "BRAIN_UNAVAILABLE",
        message: "The AI tutor service is temporarily unavailable. Please try again shortly.",
      });
    }

    const answer = brainData?.answer ?? "";
    const sources = Array.isArray(brainData?.sources) ? brainData.sources.slice(0, 3) : [];
    const gated = Boolean(brainData?.gated ?? brainData?.meta?.gated);
    const confidence =
      typeof brainData?.confidence === "number" ? brainData.confidence : null;
    const latencyMs = Date.now() - started;

    // fire-and-forget logging
    Message.create({
      userId: req.user?._id || null,
      courseId: course.courseId,
      query,
      answer,
      latencyMs,
    }).catch((e) => console.warn("message log failed", e.message));

    res.json({
      ragAnswer: answer,
      sources,
      gated,
      confidence,
      sessionId: clientSessionId,
      meta: { latencyMs, course: course.courseId },
      quota: req.rateLimit ?? null,
    });
  } catch (err) {
    console.error("Error in askQuestion:", err);
    res.status(500).json({
      error: "Error processing your request",
      details: process.env.NODE_ENV === "development" ? err.message : undefined,
    });
  }
};
