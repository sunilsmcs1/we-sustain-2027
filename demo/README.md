# WE-SUSTAIN 2027 live demo (Netlify)

Two tabs: **Legal Assistant** (Paper 23, citation-grounded legal RAG) and **Abuse Checker** (Paper 21, four-agent pipeline).
The Gemini key stays on the server (Netlify Function); nothing users type is stored.

## Deploy on Netlify
1. Netlify → Add new site → Import from Git → choose GitHub repo `we-sustain-2027`.
2. Base directory: `demo` · Build command: (leave empty) · Publish directory: `demo/public` (auto from netlify.toml).
3. Site configuration → Environment variables → add:
   - `GEMINI_API_KEY` = your Gemini key (required)
   - `DEMO_PASSWORD` = any password (optional; the page will ask for it)
   - `RATE_PER_MIN` = 10 (optional; requests per minute per visitor)
4. Deploy. Open the site and try the example buttons.

Model: `gemini-3.5-flash-lite` (change with `GEMINI_MODEL`). Each legal question uses ~3 calls + embeddings; each comment ~7 calls.
