import "dotenv/config";
import express from "express";
import cors from "cors";
import helmet from "helmet";
import rateLimit from "express-rate-limit";
import fs from "fs";
import askRoutes from "./routes/askRoutes.js";
import authRoutes from "./routes/authRoutes.js";
import oauthRoutes from "./routes/oauthRoutes.js";
import adminRoutes from "./routes/adminRoutes.js";
import courseRoutes from "./routes/courseRoutes.js";
import healthRoutes from "./routes/healthRoutes.js";
import testRoutes from "./routes/testRoutes.js";
import errorHandler from "./middlewares/errorHandler.js";
import connectDB from "./DB/index.js";
import { Course } from "./models/Course.model.js";

const app = express();
app.set("trust proxy", 1);
const PORT = process.env.PORT || 5000;

/* ---------- database connection ---------- */
connectDB();

// seed defaults
(async () => {
  try {
    const defaultCourses = [
      { courseId: "nodejs", name: "Node.js", qdrantCollection: "courses", description: "Server-side JavaScript runtime", isActive: true },
      { courseId: "python", name: "Python", qdrantCollection: "courses", description: "Versatile programming language", isActive: true },
      { courseId: "ncert_science_7", name: "Class 7 Science", qdrantCollection: "science_grade_7", description: "NCERT Grade 7 Science Textbook", isActive: true },
    ];

    for (const c of defaultCourses) {
      const exists = await Course.findOne({ courseId: c.courseId });
      if (!exists) {
        await Course.create(c);
        console.log(`✅ Seeded course: ${c.courseId} (${c.name})`);
      }
    }
  } catch (e) {
    console.warn("Seed error:", e.message);
  }
})();

/* ---------- middleware ---------- */
// Security
app.use(helmet());
const limiter = rateLimit({
  windowMs: 60 * 1000,
  limit: 120,
});
app.use(limiter);
app.use(
  cors({
    origin: process.env.FRONTEND_URL || "http://localhost:3000",
    credentials: true,
  })
);
app.use(express.json());
// ensure uploads dir exists
try { fs.mkdirSync("uploads", { recursive: true }); } catch { }

/* ---------- routes ---------- */
app.use("/api/ask", askRoutes);
app.use("/api/auth", authRoutes);
app.use("/api/oauth", oauthRoutes);
app.use("/api/admin", adminRoutes);
app.use("/api/courses", courseRoutes);
app.use("/api/health", healthRoutes);
app.use("/api/tests", testRoutes);

app.get("/", (req, res) => res.send("Hello World!"));

/* ---------- error handler ---------- */
app.use(errorHandler);

/* ---------- start server ---------- */
app.listen(PORT, () => {
  console.log(`✅ Backend running at http://localhost:${PORT}`);
  console.log(`🧠 Python Brain URL: ${process.env.BRAIN_URL || "http://localhost:8000"}`);
});