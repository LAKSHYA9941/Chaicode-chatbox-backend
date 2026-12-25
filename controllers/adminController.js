import crypto from "crypto";
import asyncHandler from "../utils/asynchandler.js";
import { Course } from "../models/Course.model.js";
import { Ingestion } from "../models/Ingestion.model.js";

export const createCourse = asyncHandler(async (req, res) => {
  const { courseId, name, iconUrl, description, qdrantCollection } = req.body;
  if (!courseId || !name) {
    return res.status(400).json({ message: "courseId and name are required" });
  }

  const exists = await Course.findOne({ $or: [{ courseId }, { qdrantCollection }] });
  if (exists) {
    return res.status(409).json({ message: "Course with same id or collection exists" });
  }

  const collectionName = (qdrantCollection || `course_${courseId}`).toLowerCase();

  const doc = await Course.create({
    courseId: courseId.toLowerCase(),
    name,
    iconUrl: iconUrl || null,
    description: description || "",
    qdrantCollection: collectionName,
    createdBy: req.user?._id || null,
  });

  res.status(201).json({ course: doc });
});

export const listCourses = asyncHandler(async (_req, res) => {
  const items = await Course.find().sort({ createdAt: -1 });
  res.json({ courses: items });
});

export const updateCourse = asyncHandler(async (req, res) => {
  const { courseId } = req.params;
  const payload = req.body;
  const updated = await Course.findOneAndUpdate({ courseId }, payload, { new: true });
  if (!updated) return res.status(404).json({ message: "Course not found" });
  res.json({ course: updated });
});

export const deleteCourse = asyncHandler(async (req, res) => {
  const { courseId } = req.params;
  const course = await Course.findOne({ courseId });
  if (!course) return res.status(404).json({ message: "Course not found" });

  await Course.deleteOne({ _id: course._id });
  res.json({ message: "Course deleted" });
});

export const ingestCourse = asyncHandler(async (req, res) => {
  const { courseId } = req.params;
  const forceRecreate = String(req.body?.forceRecreate).toLowerCase() === "true";
  const course = await Course.findOne({ courseId });
  if (!course) return res.status(404).json({ message: "Course not found" });

  if (!req.files || req.files.length === 0) {
    return res.status(400).json({ message: "No files uploaded" });
  }

  const ingestion = await Ingestion.create({
    courseId: course.courseId,
    status: "running",
    files: req.files.map((f) => ({ filename: f.originalname || f.filename, size: f.size })),
    startedAt: new Date(),
    createdBy: req.user?._id || null,
  });

  try {
    const filePayload = req.files.map((f) => ({
      originalname: f.originalname || f.filename,
      content: f.buffer ? f.buffer.toString("utf8") : "",
    }));

    const brainUrl = (process.env.BRAIN_URL || "http://localhost:8000").replace(/\/+$/, "");
    const secret = process.env.BRAIN_SHARED_SECRET || process.env.HMAC_SECRET || "sentinel-brain-secret";

    const requestBody = {
      course_id: course.courseId,
      collection_name: course.qdrantCollection,
      files: filePayload,
      force_recreate: forceRecreate,
      ...(req.body?.class_name || req.body?.class ? { class_name: String(req.body.class_name || req.body.class) } : {}),
      ...(req.body?.subject ? { subject: String(req.body.subject) } : {}),
      ...(req.body?.chapter ? { chapter: String(req.body.chapter) } : {}),
    };

    const payload = JSON.stringify(requestBody);
    const timestamp = Date.now().toString();
    const signature = crypto
      .createHmac("sha256", secret)
      .update(`${timestamp}.${payload}`)
      .digest("hex");

    const brainRes = await fetch(`${brainUrl}/rag/ingest`, {
      method: "POST",
      headers: {
        "Content-Type": "application/json",
        "X-Signature": signature,
        "X-Timestamp": timestamp,
      },
      body: payload,
    });

    if (!brainRes.ok) {
      const errorData = await brainRes.json().catch(() => ({}));
      const err = new Error(errorData?.detail || `Brain API error: ${brainRes.statusText}`);
      err.status = brainRes.status;
      throw err;
    }

    const result = await brainRes.json();
    const upsertedCount = result.upserted ?? 0;
    const processedFiles = result.processedFiles ?? result.processed_files ?? req.files.length;
    const totalFiles = result.totalFiles ?? result.total_files ?? req.files.length;

    await Course.updateOne({ _id: course._id }, {
      $set: { "stats.lastIngestAt": new Date() },
      $inc: { "stats.vectors": upsertedCount },
    });
    await Ingestion.updateOne({ _id: ingestion._id }, {
      $set: {
        status: "completed",
        finishedAt: new Date(),
        upserted: upsertedCount,
        totalChunks: upsertedCount,
        progress: {
          processedFiles,
          totalFiles,
          lastFile: filePayload[filePayload.length - 1]?.originalname || null,
          lastDocs: upsertedCount,
          totalDocs: upsertedCount,
          updatedAt: new Date(),
        },
      },
    });
    res.json({
      message: "Ingestion completed",
      result,
      forceRecreate,
      progress: [],
    });
  } catch (e) {
    console.error("Ingestion failed via Brain:", e.message);
    await Ingestion.updateOne({ _id: ingestion._id }, {
      $set: { status: "failed", finishedAt: new Date(), error: e.message },
    });
    const statusCode = e?.status && e.status >= 400 && e.status < 500 ? e.status : 503;
    res.status(statusCode).json({
      message: "Ingestion failed",
      error: e.message,
    });
  }
});



export const getInsights = asyncHandler(async (_req, res) => {
  const { User } = await import("../models/User.models.js");
  const now = new Date();
  const startOfToday = new Date(now.getFullYear(), now.getMonth(), now.getDate());
  const sevenDaysAgo = new Date(now.getTime() - 6 * 24 * 60 * 60 * 1000);
  const startOfWeek = new Date(now.getTime() - 7 * 24 * 60 * 60 * 1000);
  const startOfMonth = new Date(now.getFullYear(), now.getMonth(), 1);
  const fifteenMinutesAgo = new Date(now.getTime() - 15 * 60 * 1000);

  const totalUsers = await User.countDocuments();
  const totalMessages = await (await import("../models/Message.model.js")).Message.countDocuments();

  const byCourseAgg = await (await import("../models/Message.model.js")).Message.aggregate([
    { $group: { _id: "$courseId", messages: { $sum: 1 } } },
    { $sort: { messages: -1 } },
  ]);

  const ingestions = await Ingestion.find().sort({ createdAt: -1 }).limit(20);
  const courses = await Course.find();

  const [signupsToday, signupsThisWeek, signupsThisMonth, activeWindowCount, redisActiveCount] = await Promise.all([
    User.countDocuments({ createdAt: { $gte: startOfToday } }),
    User.countDocuments({ createdAt: { $gte: startOfWeek } }),
    User.countDocuments({ createdAt: { $gte: startOfMonth } }),
    User.countDocuments({ lastLoginAt: { $gte: fifteenMinutesAgo } }),
    ,
  ]);

  const activeNow = redisActiveCount ?? activeWindowCount;

  const signupTrendRaw = await User.aggregate([
    { $match: { createdAt: { $gte: sevenDaysAgo } } },
    {
      $group: {
        _id: {
          $dateToString: {
            format: "%Y-%m-%d",
            date: "$createdAt",
            timezone: "UTC",
          },
        },
        signups: { $sum: 1 },
      },
    },
    { $sort: { _id: 1 } },
  ]);

  const signupTrendMap = signupTrendRaw.reduce((acc, item) => {
    acc[item._id] = item.signups;
    return acc;
  }, {});

  const signupTrend = Array.from({ length: 7 }).map((_, index) => {
    const date = new Date(now.getTime() - (6 - index) * 24 * 60 * 60 * 1000);
    const key = date.toISOString().slice(0, 10);
    return {
      date: key,
      signups: signupTrendMap[key] ?? 0,
    };
  });

  res.json({
    stats: {
      totalUsers,
      totalMessages,
    },
    userActivity: {
      today: signupsToday,
      week: signupsThisWeek,
      month: signupsThisMonth,
      activeNow,
    },
    signupTrend,
    messagesByCourse: byCourseAgg,
    recentIngestions: ingestions,
    courses,
  });
});
