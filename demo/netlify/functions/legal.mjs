// Paper 23 demo: citation-grounded multilingual legal RAG (normaliser -> hybrid BM25 + dense retrieval -> cited answer -> claim verifier).
// Nothing the user types is stored.
import { gen, embed, rateLimited, checkPassword, json, MODEL } from "./lib/gemini.mjs";
import KB from "./lib/kb.json" with { type: "json" };

const TOK = /[\p{L}\p{N}_\u0900-\u097F\u0C80-\u0CFF]+/gu;
const toks = (s) => (s.match(TOK) || []).map((t) => t.toLowerCase());
const docText = (r) => `${r.act} section ${r.section} ${r.title} ${r.topics.join(" ")} ${r.text}`;

// BM25 (k1 = 1.5, b = 0.75), as in the paper.
const D = KB.map((r) => toks(docText(r)));
const N = D.length, AVG = D.reduce((a, d) => a + d.length, 0) / N;
const DF = new Map(); D.forEach((d) => new Set(d).forEach((t) => DF.set(t, (DF.get(t) || 0) + 1)));
const TF = D.map((d) => { const m = new Map(); d.forEach((t) => m.set(t, (m.get(t) || 0) + 1)); return m; });
function bm25(q) {
  const s = new Array(N).fill(0);
  for (const t of new Set(toks(q))) {
    const df = DF.get(t); if (!df) continue;
    const idf = Math.log(1 + (N - df + 0.5) / (df + 0.5));
    TF.forEach((tf, i) => { const f = tf.get(t) || 0; if (f) s[i] += (idf * f * 2.5) / (f + 1.5 * (0.25 + 0.75 * D[i].length / AVG)); });
  }
  return s;
}
const rank = (sc) => sc.map((v, i) => [v, i]).sort((a, b) => b[0] - a[0]).map((x) => x[1]);
function rrf(lists, k = 60) {
  const sc = new Map();
  lists.forEach((l) => l.forEach((i, r) => sc.set(i, (sc.get(i) || 0) + 1 / (k + r + 1))));
  return [...sc.entries()].sort((a, b) => b[1] - a[1]).map((x) => x[0]);
}
const norm = (v) => { const n = Math.hypot(...v) || 1; return v.map((x) => x / n); };
let DOC_EMB = null; // cached per warm function instance
async function denseRank(q) {
  if (!DOC_EMB) DOC_EMB = (await embed(KB.map((r) => docText(r).slice(0, 2000)), "RETRIEVAL_DOCUMENT")).map(norm);
  const [qe] = (await embed([q], "RETRIEVAL_QUERY")).map(norm);
  return rank(DOC_EMB.map((d) => d.reduce((a, x, i) => a + x * qe[i], 0)));
}

const SYS_NORM = `You normalise a victim's question (English, Kannada, Hindi or code-mixed) into a short English legal search query. Output JSON {"query":str,"lang":str,"in_scope":bool}. in_scope=false if the question is not about cybercrime, online harassment, online fraud, digital evidence, reporting or data privacy in India.`;
const SYS_ANS = `You are a legal information assistant for women victims of cybercrime in India. Use ONLY the numbered KB sections given.
Rules: (1) every legal claim must cite section ids exactly as given in brackets, e.g. [BNS-78]; (2) never cite an id not provided; (3) if the sections do not answer the question, or the provision is struck down, say so and do not invent law; (4) not legal advice - suggest legal aid; (5) answer in the user's language (en/kn/hi), keep section ids in Latin script.
Output JSON {"answer":str,"citations":[ids],"refused":bool}.`;
const SYS_VER = `You verify a legal answer against the KB sections. Split the answer into atomic claims. For each claim output supported true/false using ONLY the KB text.
Output JSON {"claims":[{"claim":str,"cited":[ids],"supported":bool}]}`;
const ctx = (recs) => recs.map((r) => `[${r.id}] ${r.act} s.${r.section} (${r.title}; status: ${r.status})\n${r.text.slice(0, 1800)}`).join("\n\n");

export default async (req) => {
  if (req.method !== "POST") return json({ error: "POST only" }, 405);
  const ip = req.headers.get("x-nf-client-connection-ip") || "x";
  if (rateLimited(ip)) return json({ error: "Too many requests. Please wait a minute." }, 429);
  let body; try { body = await req.json(); } catch { return json({ error: "Bad request" }, 400); }
  if (!checkPassword(req, body)) return json({ error: "Wrong demo password" }, 401);
  const q = String(body.question || "").trim().slice(0, 1200);
  if (!q) return json({ error: "Please type a question." }, 400);
  try {
    const t0 = Date.now(), steps = {};
    const n = await gen(q, { system: SYS_NORM });
    steps.normaliser = { query: n.query || q, language: n.lang || "?", in_scope: n.in_scope !== false };
    if (n.in_scope === false) {
      return json({ steps, answer: "This assistant only covers cybercrime, online harassment, online fraud, digital evidence, reporting and data privacy in India. For other matters, please contact your District Legal Services Authority (helpline 15100).", citations: [], sections: [], model: MODEL, ms: Date.now() - t0 });
    }
    const sq = steps.normaliser.query;
    const ids = rrf([rank(bm25(sq)), await denseRank(sq)]).slice(0, 5);
    const recs = ids.map((i) => KB[i]);
    steps.retrieval = recs.map((r) => r.id);
    const a = await gen(`Question: ${q}\n\nKB sections:\n${ctx(recs)}`, { system: SYS_ANS });
    let answer = a.answer || "", citations = (a.citations || []).filter((c) => recs.some((r) => r.id === c));
    const v = await gen(`Answer:\n${answer}\n\nKB sections:\n${ctx(recs)}`, { system: SYS_VER });
    const claims = Array.isArray(v.claims) ? v.claims : [];
    const removed = claims.filter((c) => !c.supported).map((c) => c.claim);
    steps.verifier = { claims: claims.length, removed };
    if (claims.length && removed.length) {
      const keep = claims.filter((c) => c.supported).map((c) => c.claim);
      answer = keep.length ? keep.join(" ") : "I cannot confirm an answer from the verified provisions. Please consult a lawyer or your District Legal Services Authority (helpline 15100).";
    }
    const used = new Set(citations);
    const sections = recs.map((r) => ({ id: r.id, act: r.act, section: r.section, title: r.title, status: r.status, source_url: r.source_url, cited: used.has(r.id) }));
    return json({ steps, answer, citations, sections, model: MODEL, ms: Date.now() - t0 });
  } catch (e) {
    return json({ error: String(e.message || e) }, 500);
  }
};

export const config = { path: "/api/legal" };
