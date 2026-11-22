import { QdrantClient } from "@qdrant/js-client-rest";
import "dotenv/config";

console.log("Testing QdrantClient with checkCompatibility: false...");

const qdrantUrl = process.env.QDRANT_URL || "https://qdrant-deployment-vsci.onrender.com";
const apiKey = process.env.QDRANT_API_KEY;

const client = new QdrantClient({ 
  url: qdrantUrl, 
  port: qdrantUrl.startsWith("https") ? 443 : 6333,
  apiKey: apiKey,
  checkCompatibility: false
});

try {
    const result = await client.getCollections();
    console.log("✅ Success! Connected via QdrantClient.");
    console.log("Collections:", result.collections.map(c => c.name).join(", ") || "None");
} catch (e) {
    console.error("❌ Connection failed:", e.message);
    if (e.cause) console.error("Cause:", e.cause);
}
