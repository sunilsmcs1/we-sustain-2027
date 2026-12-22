// Paper 21 demo: four-agent pipeline (normalise -> cultural context -> classify by 3 votes -> verify) on one comment.
// Nothing the user types is stored.
import { gen, rateLimited, checkPassword, json, MODEL } from "./lib/gemini.mjs";

const LABELS = ["Not_offensive", "Offensive_Untargetede", "Offensive_Targeted_Insult_Individual", "Offensive_Targeted_Insult_Group", "Offensive_Targeted_Insult_Other", "not-Kannada"];
const NICE = { Not_offensive: "Not offensive", Offensive_Untargetede: "Offensive (untargeted)", Offensive_Targeted_Insult_Individual: "Targeted insult – individual", Offensive_Targeted_Insult_Group: "Targeted insult – group", Offensive_Targeted_Insult_Other: "Targeted insult – other", "not-Kannada": "Not Kannada" };
const DEF = { Not_offensive: "no offensive content", Offensive_Untargetede: "offensive or profane but not aimed at anyone", Offensive_Targeted_Insult_Individual: "insult aimed at one person", Offensive_Targeted_Insult_Group: "insult aimed at a group (gender, caste, religion, etc.)", Offensive_Targeted_Insult_Other: "targeted offence aimed at something else (e.g. an organisation or event)", "not-Kannada": "text is not Kannada (neither Kannada script nor romanised Kannada)" };
const DEFS = Object.entries(DEF).map(([k, v]) => `- ${k}: ${v}`).join("\n");
const pClassify = (c, extra = "") => `Classify this Kannada-English (code-mixed, possibly romanised) social media comment into exactly one label.\nLabels:\n${DEFS}\n${extra}\nComment: ${c}\nReturn JSON {"label": one of the label names, "evidence": [words copied from the comment]}.`;
const lab = (o) => (LABELS.includes(o?.label) ? o.label : "Not_offensive");

export default async (req) => {
  if (req.method !== "POST") return json({ error: "POST only" }, 405);
  const ip = req.headers.get("x-nf-client-connection-ip") || "x";
  if (rateLimited(ip)) return json({ error: "Too many requests. Please wait a minute." }, 429);
  let body; try { body = await req.json(); } catch { return json({ error: "Bad request" }, 400); }
  if (!checkPassword(req, body)) return json({ error: "Wrong demo password" }, 401);
  const c = String(body.comment || "").trim().slice(0, 1000);
  if (!c) return json({ error: "Please paste a comment." }, 400);
  try {
    const t0 = Date.now();
    // Language check on the ORIGINAL text first (lesson from the paper's error analysis).
    const lang = await gen(`Is this comment written in Kannada (Kannada script or romanised Kannada, possibly mixed with English)? Comment: ${c}\nReturn JSON {"kannada": true/false}`);
    if (lang.kannada === false) {
      return json({ label: "not-Kannada", label_text: NICE["not-Kannada"], steps: { language_check: "Not Kannada – pipeline stopped" }, model: MODEL, ms: Date.now() - t0 });
    }
    const n = await gen(`Comment (Kannada in Kannada script and/or romanised Kannada, plus English): ${c}\nReturn JSON {"normalised": comment with romanised Kannada rewritten in Kannada script, elongations reduced, emoji glossed, "english_gloss": short English translation}`);
    const views = `original: ${c}\nnormalised: ${n.normalised || c}\nenglish gloss: ${n.english_gloss || ""}`;
    const cx = await gen(`${views}\nExplain in 1-2 sentences any idioms, kinship terms, euphemisms or slang with implied meaning, and who it is aimed at. Do NOT decide whether it is offensive. Return JSON {"notes": str}`);
    const note = "Context note: " + (cx.notes || "");
    const votesRaw = await Promise.all([0, 1, 2].map(() => gen(pClassify(views + "\n" + note), { temperature: 0.7 })));
    const votes = votesRaw.map(lab);
    const count = votes.reduce((m, v) => ((m[v] = (m[v] || 0) + 1), m), {});
    let y = Object.entries(count).sort((a, b) => b[1] - a[1])[0][0];
    const evidence = votesRaw.flatMap((o) => (Array.isArray(o.evidence) ? o.evidence : [])).filter((w, i, a) => a.indexOf(w) === i).slice(0, 8);
    const v = await gen(`Check this decision. Comment: ${views}\nProposed label: ${y}\nLabels:\n${DEFS}\nConsider whether it is counter-speech, a quotation, affectionate use, a different target, or not Kannada. Return JSON {"agree": true/false, "critique": str, "label": the label you think is correct}`);
    let revised = false;
    if (v.agree === false) {
      const y2 = lab(await gen(pClassify(views + "\n" + note, `A reviewer criticised the label ${y}: ${v.critique || ""}\n`)));
      revised = y2 !== y; y = y2;
    }
    return json({
      label: y, label_text: NICE[y], offensive: !["Not_offensive", "not-Kannada"].includes(y),
      confidence: (count[y] || 0) / 3,
      steps: {
        normaliser: { normalised: n.normalised || c, english_gloss: n.english_gloss || "" },
        cultural_context: cx.notes || "",
        classifier_votes: votes.map((x) => NICE[x]),
        evidence,
        verifier: { agree: v.agree !== false, critique: v.critique || "", revised },
      },
      model: MODEL, ms: Date.now() - t0,
    });
  } catch (e) {
    return json({ error: String(e.message || e) }, 500);
  }
};

export const config = { path: "/api/abuse" };
