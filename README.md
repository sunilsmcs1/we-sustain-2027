# WE-SUSTAIN 2027 — code, data and results

Code, data and result files for two papers submitted to WE-SUSTAIN 2027 (NIT Warangal):

- **Paper 21** — *A Multi-Agent LLM Framework for Detecting Gendered Online Abuse in Kannada–English Code-Mixed Social Media* → [`paper21/`](paper21)
- **Paper 23** — *A Citation-Grounded Multilingual RAG Assistant for Women Victims of Cybercrime under India's IT Act and Bharatiya Nyaya Sanhita* → [`paper23/`](paper23)

Authors: Suneel C. Shinde, Shrihari Joshi, Aishwarya Vantamutte, Shweta Sankpal, Anand Mirje — KLE College of Engineering and Technology, Chikodi.

## Setup
```
pip install -r requirements.txt
export GEMINI_API_KEY=...   # your own key; never commit it
```
All LLM calls use `gemini-3.5-flash-lite` (temperature as in the scripts, minimal thinking level). Runs reported in the papers were made on Google Colab (T4 GPU for the encoders) in December 2026.

## Paper 21
Data: DravidianCodeMix Kannada–English offensive-language set, loaded from Hugging Face (`community-datasets/offenseval_dravidian`, config `kannada`; 6,217 train / 777 held-out test). The labels mark offensiveness and target, not gender.
```
cd paper21
python paper21_experiments.py --part tfidf    --out results
python paper21_experiments.py --part encoders --out results          # MuRIL, IndicBERT v2, XLM-R; seeds 13,42,7
python paper21_experiments.py --part llm      --out results --subset 300 --model gemini-3.5-flash-lite
python paper21_experiments.py --part llm --mock --dry --limit 6      # offline test, no API
```
`results/`: `tfidf.json`, `encoders.json` (per seed and mean), `llm.json` (zero-shot, few-shot, MA-4, ablations −N/−C/−V on a 300-comment subset), `significance_and_confusion.json` (McNemar tests and confusion matrices).

## Paper 23
Data: `data/kb_sections.jsonl` — 33 provisions (IT Act 2000, BNS 2023, BNSS 2023, BSA 2023, DPDP Act 2023) with source links and in-force status; `data/testset_v0.1.jsonl` — 100 fictional questions (44 English, 27 Kannada, 29 Hindi) with gold sections and key points.
```
cd paper23
python rag_pipeline.py --kb data/kb_sections.jsonl --test data/testset_v0.1.jsonl --out results --model gemini-3.5-flash-lite
```
Systems: `none` (B0, no retrieval), `bm25` (B1), `dense` (B2), `hybrid` (B3), `full` (S: hybrid + scope check + claim verifier). `results/summary.json` holds all metrics.

**Note:** the knowledge base gives legal *information*, not legal advice. Section texts were taken from India Code; some procedural sections are condensed, and the gold labels have not yet been reviewed by an independent legal expert.
