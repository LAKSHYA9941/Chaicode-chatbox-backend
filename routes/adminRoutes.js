import { Router } from "express";
import multer from "multer";
import authenticateToken from "../middlewares/authMiddleware.js";
import requireSuperuser from "../middlewares/roleMiddleware.js";
import {
  createCourse,
  listCourses,
  updateCourse,
  deleteCourse,
  ingestCourse,
  getInsights,
} from "../controllers/adminController.js";

const router = Router();
const upload = multer({
  storage: multer.memoryStorage(),
  limits: {
    fileSize: 5 * 1024 * 1024, // 5 MB per file
    files: 50,
  },
  fileFilter: (_req, file, cb) => {
    const name = (file.originalname || "").toLowerCase();
    if (name.endsWith(".md")) {
      cb(null, true);
    } else if (name.endsWith(".vtt")) {
      cb(new Error(".vtt files are no longer supported; please upload .md files only"));
    } else {
      cb(new Error("Only .md files are allowed"));
    }
  },
});

const handleUpload = (req, res, next) => {
  upload.array("files", 50)(req, res, (err) => {
    if (err) {
      return res.status(400).json({ message: err.message });
    }
    next();
  });
};

router.use(authenticateToken, requireSuperuser);

router.post("/courses", createCourse);
router.get("/courses", listCourses);
router.put("/courses/:courseId", updateCourse);
router.delete("/courses/:courseId", deleteCourse);

router.post("/ingest/:courseId", handleUpload, ingestCourse);

router.get("/insights", getInsights);

export default router;
