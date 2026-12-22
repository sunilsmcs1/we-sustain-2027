// Small Gemini REST helper. The API key is read from the Netlify environment variable GEMINI_API_KEY
// and never sent to the browser. Set MOCK=1 to test without a key.
const BASE = "https://generativelanguage.googleapis.com/v1beta/models";
export const MODEL = process.env.GEMINI_MODEL || "gemini-3.5-flash-lite";
export const EMBED_MODEL = process.env.GEMINI_EMBED_MODEL || "gemini-embedding-001";
const MOCK = process.env.MOCK === "1";

function key() {
  const k = process.env.GEMINI_API_KEY;
  if (!k && !MOCK) throw new Error("GEMINI_API_KEY is not set in Netlify environment variables");
  return k;
}

async function post(url, body, tries = 4) {
  let last;
  for (let a = 0; a < tries; a++) {
    const r = await fetch(url, {
      method: "POST",
      headers: { "Content-Type": "application/json", "x-goog-api-key": key() },
      body: JSON.stringify(body),
    });
    if (r.ok) return r.json();
    last = `${r.status} ${(await r.text()).slice(0, 300)}`;
    if (r.status < 429 && r.status !== 408) break; // do not retry client errors
    await new Promise((s) => setTimeout(s, 800 * (a + 1)));
  }
  throw new Error("Gemini API error: " + last);
}

function parseJSON(t) {
  try { return JSON.parse(t); } catch {}
  const m = t.match(/\{[\s\S]*\}/);
  if (m) { try { return JSON.parse(m[0]); } catch {} }
  return {};
}

export async function gen(prompt, { system, json = true, temperature = 0 } = {}) {
  if (MOCK) return json ? mockJSON(prompt, system) : "mock answer";
  const body = {
    contents: [{ role: "user", parts: [{ text: prompt }] }],
    generationConfig: { temperature, ...(json ? { responseMimeType: "application/json" } : {}) },
  };
  if (system) body.systemInstruction = { parts: [{ text: system }] };
  const out = await post(`${BASE}/${MODEL}:generateContent`, body);
  const text = out?.candidates?.[0]?.content?.parts?.map((p) => p.text || "").join("") || "";
  return json ? parseJSON(text) : text;
}

export async function embed(texts, taskType) {
  if (MOCK) return texts.map((t) => { const v = new Array(8).fill(0); for (const c of t) v[c.charCodeAt(0) % 8] += 1; return v; });
  const out = [];
  for (let i = 0; i < texts.length; i += 50) {
    const r = await post(`${BASE}/${EMBED_MODEL}:batchEmbedContents`, {
      requests: texts.slice(i, i + 50).map((t) => ({ model: `models/${EMBED_MODEL}`, content: { parts: [{ text: t }] }, taskType })),
    });
    out.push(...r.embeddings.map((e) => e.values));
  }
  return out;
}

function mockJSON(p, s = "") {
  if (s.includes("normalise")) return { query: "stalking online messages", lang: "en", in_scope: true };
  if (s.includes("verify")) return { claims: [{ claim: "Stalking is an offence", cited: ["BNS-78"], supported: true }] };
  if (s.includes("legal information assistant")) return { answer: "Repeated unwanted online contact can be stalking under [BNS-78].", citations: ["BNS-78"], refused: false };
  if (p.includes("normalised")) return { normalised: "ನೀನು ಕೆಟ್ಟವನು", english_gloss: "you are bad" };
  if (p.includes("idioms")) return { notes: "Direct insult aimed at one person." };
  if (p.includes("Check this decision")) return { agree: true, critique: "Label fits." };
  return { label: "Offensive_Targeted_Insult_Individual", evidence: ["ketta"] };
}

// Very small per-instance rate limit (best effort on serverless).
const hits = new Map();
export function rateLimited(ip, perMin = Number(process.env.RATE_PER_MIN || 10)) {
  const now = Date.now(), w = 60_000;
  const arr = (hits.get(ip) || []).filter((t) => now - t < w);
  arr.push(now); hits.set(ip, arr);
  return arr.length > perMin;
}

export function checkPassword(req, body) {
  const need = process.env.DEMO_PASSWORD;
  if (!need) return true;
  return (body?.password || req.headers.get("x-demo-password")) === need;
}

export const json = (obj, status = 200) =>
  new Response(JSON.stringify(obj), { status, headers: { "Content-Type": "application/json; charset=utf-8", "Cache-Control": "no-store" } });
