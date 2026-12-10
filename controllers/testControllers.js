import crypto from "crypto";

const getBrainUrl = () => process.env.BRAIN_URL || "http://localhost:8000";

function createHmacHeaders(payloadStr = "") {
  const secret = process.env.BRAIN_SHARED_SECRET || process.env.HMAC_SECRET || "sentinel-brain-secret";
  const timestamp = Date.now().toString();
  const messageToSign = timestamp + "." + payloadStr;
  const signature = crypto.createHmac("sha256", secret).update(messageToSign).digest("hex");
  return {
    "Content-Type": "application/json",
    "X-Signature": signature,
    "X-Timestamp": timestamp,
  };
}

export const createTestRun = async (req, res, next) => {
  try {
    const { collection_name, class_level, subject, chapter_number, model } = req.body;
    if (!collection_name || !class_level || !subject || !chapter_number) {
      return res.status(400).json({ error: "Missing required fields: collection_name, class_level, subject, chapter_number" });
    }

    const payload = JSON.stringify({
      collection_name,
      class_level: String(class_level),
      subject,
      chapter_number: String(chapter_number),
      model: model || null,
    });

    const headers = createHmacHeaders(payload);
    const brainRes = await fetch(`${getBrainUrl()}/rag/test-runs`, {
      method: "POST",
      headers,
      body: payload,
    });

    const data = await brainRes.json().catch(() => ({}));
    if (!brainRes.ok) {
      return res.status(brainRes.status).json(data);
    }

    return res.status(201).json(data);
  } catch (error) {
    next(error);
  }
};

export const submitTestRunDecision = async (req, res, next) => {
  try {
    const { runId } = req.params;
    const { approved, feedback } = req.body;
    if (typeof approved !== "boolean") {
      return res.status(400).json({ error: "Field 'approved' (boolean) is required." });
    }

    const payload = JSON.stringify({ approved, feedback: feedback || null });
    const headers = createHmacHeaders(payload);

    const brainRes = await fetch(`${getBrainUrl()}/rag/test-runs/${runId}/decision`, {
      method: "POST",
      headers,
      body: payload,
    });

    const data = await brainRes.json().catch(() => ({}));
    if (!brainRes.ok) {
      return res.status(brainRes.status).json(data);
    }

    return res.status(200).json(data);
  } catch (error) {
    next(error);
  }
};

export const getTestRun = async (req, res, next) => {
  try {
    const { runId } = req.params;
    const headers = createHmacHeaders("");

    const brainRes = await fetch(`${getBrainUrl()}/rag/test-runs/${runId}`, {
      method: "GET",
      headers,
    });

    const data = await brainRes.json().catch(() => ({}));
    if (!brainRes.ok) {
      return res.status(brainRes.status).json(data);
    }

    return res.status(200).json(data);
  } catch (error) {
    next(error);
  }
};
