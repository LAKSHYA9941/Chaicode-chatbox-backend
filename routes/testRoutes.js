import { Router } from "express";
import { authenticateToken } from "../middlewares/authMiddleware.js";
import { requireSuperuser } from "../middlewares/roleMiddleware.js";
import { dailyQuotaLimiter } from "../middlewares/rateLimiter.js";
import { createTestRun, submitTestRunDecision, getTestRun } from "../controllers/testControllers.js";

const router = Router();

// Start test run: authenticated + quota limited
router.post("/", authenticateToken, dailyQuotaLimiter, createTestRun);

// Submit approval/rejection: authenticated + superuser only
router.post("/:runId/decision", authenticateToken, requireSuperuser, submitTestRunDecision);

// Get test run status: authenticated
router.get("/:runId", authenticateToken, getTestRun);

export default router;
