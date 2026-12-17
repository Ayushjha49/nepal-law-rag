# Nepal Law RAG: project plan

> **Working agreement (from 11 Dec 2026):**
> - Work autonomously inside each stage, and commit after each completed step (plain message, no trailers; pushing is done by hand after each checkpoint).
> - Stop and wait only at:
>   - the learning checkpoint (C1–C6)
>   - downloads over 50 MB
>   - deleting, moving or renaming files, or layout changes beyond this plan
>   - anything involving `.env` or the API key
>   - decision points with a close or surprising result
> - Otherwise decide by this plan's rules and log the reason. If a long Gemini run stops on 429, record where it stopped and report it at the checkpoint.

## Context

**Where we are (checked in the repo, 11 Dec 2026):**
- The Labour Act pipeline works end to end: 183 sections, 547 pieces, bge-small, bge-reranker-base, RRF, and the top 10 different sections sent whole to `gemini-3.1-flash-lite`.
- Dev set: 100 questions (67 single, 8 multi, 25 not_in_act). Retrieval with RRF: Recall@10 0.960, MRR 0.766.
- The RRF end-to-end run is stopped at **14 of 100** (Gemini 503 errors). The RRF code is already committed (`15859aa`), and the working tree is clean.
- Learning log has Steps 1–4. Steps 5 (recall curve), 6 (rerankers) and 7 (RRF) are missing.
- **The same RRF logic is written twice** (`src/eval_retrieval.py:113-135` and `src/eval_answers.py:122-163`). This is the kind of drift that caused the Step 3 bug.
- **A trap:** `eval_retrieval.py rrf` uses the MiniLM reranker by default; `eval_answers.py` uses bge-reranker-base.
- `src/answer.py` uses old retrieval (plain top-10 pieces, duplicates allowed, no whole sections) and a different model (`gemini-3.5-flash`).
- Section 2 is a single 791-word piece, but the embedding limit is 512 tokens, so most of it is never embedded.
- There are no tests. pytest, LangGraph and FastAPI are not installed.

**Goal:** a project that is honest, measured and ready for production, and that I fully understand. It needs measured retrieval and answer quality, an agentic layer, four Acts, a deployed API, and a README with real numbers and an error analysis.

**Decided with Ayush:**
- About 30 h/week. No deadline: quality and accuracy come before speed.
- **Must-have Acts (exactly four):** Labour, **Constitution (main motive: understanding and quoting it)**, Consumer Protection, Privacy. RTI, Civil Code and the rest are nice-to-have (Stage 10).
- Agent: plain Python first, then port to LangGraph.
- Blind set: written by 3–5 friends or classmates.

PDF check (all have a text layer, so no OCR is needed):

| Act | Pages | Words |
|---|---|---|
| Labour | 82 | 28,400 |
| Constitution | 161 | 52,800 |
| Consumer Protection | 34 | 11,100 |
| Privacy | 19 | 6,100 |

---

## How every stage works

### The experiment loop (every change, no exceptions)
1. **Predict** with the free check first. Run retrieval-only eval (no Gemini) and write down what we expect.
2. **Build one change.** Only one.
3. **Run the same evaluation**: same questions, same Gemini model, same settings otherwise.
4. **Compare in a table** against the baseline, and list every question that flipped (better or worse).
5. **Read the failures** and the flipped answers by hand.
6. **Decide:** keep, drop, or adjust. Write the decision and the numbers in LEARNING_LOG.md.
7. If the difference is smaller than the **noise floor** (measured in Stage 2), call it "no change".

### The learning checkpoint (last step of EVERY stage, never skipped)
- **C1.** Explain what we built and where it sits in the whole system. Use the Concept / Analogy / In our project / Interview answer format.
- **C2.** Before/after numbers for the stage, and what they mean.
- **C3.** Problems we hit, why they happened, and why we chose this fix over the alternatives.
- **C4.** 2–3 check questions, **one at a time**. If an answer is off, explain again a different way.
- **C5.** The 3 most likely interview questions about this stage, with short model answers.
- **C6.** Update `docs/LEARNING_LOG.md`, the local project notes (never committed) and the "Plan changes" log here. Give a 5-line summary of code changes and commits made in the stage. Review the plan for the next stage. **Wait for "go".**

### Time-box rule
If a stage takes **more than 50% longer than its estimate** (e.g. a 20 h stage reaches 30 h), stop at that point and run its learning checkpoint early. Then decide together: **continue** (with a new estimate), **cut scope** (drop steps marked Nice, or move them to Stage 10), or **move on** (record what is unfinished). The decision goes in the "Plan changes" log.

### Repository rule
Committed files (this plan, `docs/LEARNING_LOG.md`, the README, code, comments, commit messages) never mention AI assistance or the tools used to write them. The dev set is described honestly as a "development set used during tuning", without claims about who wrote each question.

### Gemini free-tier rules (all stages)
- Retrieval-only eval is free: always run it first, and spend Gemini calls only when it predicts a change.
- Exponential backoff on 503 errors (Stage 0). On 429 (quota), stop cleanly and resume later. Results files already resume.
- An LLM response cache keyed by (model, prompt): re-scoring and regression checks then cost nothing (Stage 1).
- Develop agent ideas on a 20-question subset. Run the full set once per decision.
- If `gemini-3.1-flash-lite` is retired mid-project: re-run the current baseline on the new model once, record it in Plan changes, and continue.

---

## Proposed code layout (Ayush must approve in Step 1.1; nothing moves before that)

Plain Python modules in `src/`, no package tricks. Each module has one job and can be tested alone.

| Module | Job | How we test it alone |
|---|---|---|
| `config.py` | All paths, model names, k values and constants in one place | — |
| `corpus.py` | Load pieces, sections and vectors (later per Act) | Counts match: 183 sections, 547 pieces, vectors shape (547, 384) |
| `retrieval.py` | `dense_search`, `rerank`, `rrf_fuse`, `retrieve(question)` → ranked sections | `rrf_fuse` on toy lists checked by hand; full retrieval gives the same 100 rankings as today |
| `prompting.py` | Rules text, `build_prompt(question, sections)` | Prompt for a fixed input matches a saved expected text |
| `llm.py` | Gemini call with backoff, cache, and timing/token logging | A fake client that fails twice with 503, then succeeds |
| `metrics.py` | `is_refusal`, `cited_sections`, `recall_at_k`, `reciprocal_rank`, … | pytest with real answer strings (e.g. "Sections 29 and 31") |
| `pipeline.py` | `answer_question(q)` = retrieve → prompt → LLM. Returns answer, sections, timings, tokens | Dry-run mode (no LLM): prompts identical to the saved RRF run |
| `agent.py` (Stage 4) | Grade → rewrite → retry loop | Grader scored alone as a classifier; trace for each question |
| `api.py` (Stage 8) | FastAPI wrapper around `pipeline` / `agent` | FastAPI TestClient with a fake LLM |
| `eval_retrieval.py`, `eval_answers.py`, `answer.py` | Thin runners that use the modules above | — |
| `compare.py` (new) | Scoreboard: two result files → standard table + flipped questions | Run on two existing result files |

- Tests go in `tests/`. They never download models or call Gemini, so CI can run them.
- Offline scripts (`extract`, `clean`, `split`, `prepare`, `make_pieces`, `embed_pieces`) stay as they are until Stage 5, when they get a per-Act setting.
- Old exploration scripts (`search.py`, `embed.py`, `show_top*.py`, `peek.py`, `check_spacing.py`, `list_models.py`): Ayush decides whether to keep, move to `src/scratch/`, or delete.

---

## Stage order and why

| # | Stage | Must / Nice | Why here |
|---|---|---|---|
| 0 | Close out pending work + start blind set | Must | Finish the running experiment before starting new ones. Blind writers need weeks of lead time. |
| 1 | Shared modules + tests + `answer.py` aligned | Must | Every later stage changes retrieval or eval; one shared copy stops the drift we already hit once. The app must use what we measure. |
| 2 | Better evaluation | Must | The "cited" metric already gave full marks to a wrong answer. Fix the yardstick before trusting more experiments. |
| S | **Showable v1** (README v1 + simple demo) | Must | First moment with trustworthy numbers (faithfulness, latency, cost). Gives something to show job applications now. |
| 3 | Retrieval fixes (Labour) | Must | Known misses, cheap to fix, measured with the new yardstick. Gives the agent a strong baseline to beat. |
| 4 | Agentic RAG | Must | Only worth adding if it beats a strong non-agent pipeline. Measured on one Act, so nothing else is changing. |
| 5 | Multi-Act foundation | Must | Generalise the pipeline once, while there is only one Act to check against (regression). |
| 6 | Constitution | Must | The main motive. Articles, Parts and Schedules are new structure. |
| 7 | Consumer Protection → Privacy | Must | Small, clean Acts. They test routing and overlap (privacy is also Constitution Article 28). |
| 8 | API, Docker, CI, load test, deploy | Must | Wrap a settled system. API shape depends on multi-Act citations. |
| 9 | Final blind eval, error analysis, README, resume bullets | Must | Honest numbers only after the system is frozen. |
| 10 | Extras (incl. more Acts) | Nice | Only after 9. |

Estimated total: about 250–325 hours, so roughly 8.5–11 weeks at 30 h/week, checkpoints included. Estimates get revised at every checkpoint.

### Minimum resume-worthy version (MRV)
**Stages 0–4 + Showable v1 + a light deploy update (agent in the demo) + a mini blind evaluation on the Labour Act.**
- About 135–175 h, so roughly 5–6 weeks at 30 h/week. Showable v1 lands after about 60–80 h (2–3 weeks).
- It already has: measured retrieval and answer quality (faithfulness, cost, latency), an agentic layer compared against a strong baseline, a public demo, and blind numbers.
- **Mini blind evaluation:** split the Labour blind questions in half at random when they arrive. Half A is run once at MRV for the README; Half B stays untouched for the final Stage 9 run. Neither half is ever used for tuning.

### If I fall behind: cut in this order (first cut first)
1. Stage 10 extras (all of it).
2. Stage 8 Nice items: web/Gradio polish, load test with real Gemini (keep the fake-LLM load test).
3. Stage 3.5 embedding model upgrade, and Stage 3.3 BM25 on Labour (re-tested in Stage 6 anyway).
4. Stage 7 Privacy, then Stage 7 Consumer Protection. The routing experiment then runs on Labour + Constitution only.
5. **Never cut:** Stages 0–2, Showable v1, Stage 4's measured comparison, the Constitution (Stages 5–6, the main motive) once MRV is done, and the Stage 9 blind evaluation + README.

---

## Stage 0: Close out pending work (≈8–12 h)

**Goal:** finish the RRF end-to-end run, fill the learning log, and start the blind-set process.

**Steps**
- 0.1 Add exponential backoff to `ask_llm` in `src/eval_answers.py`: waits of 1, 2, 4 and 8 min on 503/UNAVAILABLE, then stop cleanly. 429 still stops at once. Check: a tiny script with a fake function that fails twice.
- 0.2 Resume the run: `python src/eval_answers.py 10 gemini-3.1-flash-lite rrf` (from question 14). Can run overnight.
- 0.3 Compare `unique` and `rrf` on 100 questions: table, flipped questions, then read the failures.
- 0.4 LEARNING_LOG entries for Step 5 (recall curve, `where_is_gold`), Step 6 (rerankers), Step 7 (RRF retrieval), Step 8 (RRF end to end).
- 0.5 Commit the results file + log (pushing is done by hand at the checkpoint).
- 0.6 Write `docs/BLIND_SET_BRIEF.md` for friends: topics of the Labour Act and the Constitution, "write how you'd really ask", 10–20 questions each, include some the law may not answer. They never see the golden set or the system. Send it.

**Deliverables:** backoff code, `eval/answers_..._top10_rrf.json` (100/100), log Steps 5–8, blind-set brief.
**Metrics / baseline:** in pile, cited, wrongly refused, no-answer refused, compared with `unique` on 100 (0.947 / 0.947 / 3 / 25 of 25).
**Exit:** RRF run complete, comparison table in the log, committed, brief sent.
**Decision:** if RRF end to end is not better than `unique` (beyond one question), keep RRF anyway only if retrieval MRR gains hold, and write down why. Otherwise go back to `unique` as the baseline.
**0.C Learning checkpoint** (C1–C6).

---

## Stage 1: Shared modules, tests, aligned app (≈18–25 h)

**Goal:** one copy of every pipeline part, used by both eval scripts and the app, with small tests. **No number may change.**

**Steps**
- 1.1 Show the layout above. Ayush approves or edits it. Nothing moves before that.
- 1.2 Install pytest (≈3 MB). Create `metrics.py` + `tests/test_metrics.py`. Recall and MRR examples are worked by hand.
- 1.3 `config.py`, `corpus.py`, `retrieval.py` (dense, rerank, RRF). Reranker name defined once, which removes the MiniLM trap. `tests/test_rrf.py` on toy lists.
- 1.4 Point `eval_retrieval.py` at `retrieval.py`. **Regression:** all 100 per-question rankings and Recall@10/MRR identical (0.960 / 0.766).
- 1.5 `prompting.py`, `llm.py` (backoff moved here, plus cache), `pipeline.py` with a dry-run mode.
- 1.6 Point `eval_answers.py` at `pipeline`. **Regression (no Gemini calls):** for all 100 questions, the retrieved sections and `prompt_words` equal the saved RRF run.
- 1.7 `answer.py` uses `pipeline` and `gemini-3.1-flash-lite`. Manual check: rows 15 and 41 give the same sections as the eval.
- 1.8 Each results file records run metadata: git commit, model, mode, k, date.

**Deliverables:** modules, `tests/`, aligned `answer.py`.
**Metric:** a regression with no differences (same numbers before and after).
**Exit:** `pytest` passes; retrieval numbers and prompts are identical; the app and eval share code.
**Decision:** if any ranking differs, stop and find out why before moving on. A difference means the old scripts disagreed somewhere.
**1.C Learning checkpoint.**

---

## Stage 2: Better evaluation (≈22–30 h)

**Goal:** metrics that catch wrong answers, plus latency, cost and run-to-run noise.

**Steps**
- 2.1 Citation regex. Collect real citation strings from all saved answers ("Sections 29 and 31", "Sections 29, 30 and 31", "Section 77(5)"). Write tests first, then fix. Re-score saved answers for free and compare the old and new "cited" scores.
- 2.2 Latency and tokens. Time embed, rerank and LLM separately. Read Gemini `usage_metadata` (input and output tokens). Cost per 1,000 queries at the published paid price (free tier = $0 today, so we report "would cost"). Report p50 and p95.
- 2.3 `compare.py` scoreboard: one standard table + list of flipped questions. Used in every later experiment.
- 2.4 Noise floor. Re-run the baseline once more (100 calls), cache off, and count answers that flip. **Decision:** if more than 2 flip, test `temperature=0` as its own experiment. If it is stable, adopt it as the new baseline (logged in Plan changes).
- 2.5 Faithfulness rubric: Correct & supported / Partly correct (missing part) / Unsupported claim / Wrong / **Faithful but wrong** (accurate quote, wrong rule; e.g. row 94) / Correct refusal / Wrong refusal. Harmful labels (Wrong, Faithful but wrong, Unsupported claim) are also reported as their own count. "Missing" is judged against the reference answer, not only against what the question asks (rule added 17 Dec 2026). A labelling script shows question, reference answer, answer and cited section text side by side, and writes `eval/faithfulness_labels.csv`.
- 2.6 Hand-check 25 answers. Stratified sample: single, multi, not_in_act, past failures (15, 37, 75, 83, 86, 94).
- 2.7 LLM-as-judge (decision step). Gemini judge with the same rubric, scored against the 25 hand labels. *(Outcome, 17 Dec 2026: v2 passed this rule but failed the first unseen spot check, so it is used for triage only and faithfulness comes from hand labels; see Plan changes.)* **If agreement ≥ 22/25 and every hand-labelled harmful answer is also labelled harmful by the judge (rule added 17 Dec 2026):** use it on all questions in future runs, and hand-check 10 per stage as a spot check. **If not:** improve the judge prompt once; if still below, stay with hand checks only. Note the bias risk: Gemini judging Gemini.

**Deliverables:** fixed `metrics.py` + tests, `compare.py`, timing/token logging, noise floor number, faithfulness labels, judge agreement.
**Metrics:** Recall@10, MRR, in pile, cited (fixed), **faithfulness %**, wrong refusals, no-answer refusals, latency p50/p95, tokens/query, cost/1,000 queries.
**Baseline:** the Stage 0 RRF run.
**Exit:** a single scoreboard prints all metrics for any run; the noise floor and faithfulness % of the baseline are known.
**2.C Learning checkpoint.**

---

## Milestone S: Showable v1 (≈10–15 h)

**Goal:** a public repo with a README v1 (honest Labour Act numbers so far, clear run instructions) and, if cheap, a simple public demo. Something to send with job applications now.

**Steps**
- S.1 README v1 draft:
  - what the project does, and a short pipeline diagram (text)
  - the Stage 0–2 results tables: retrieval, end to end, faithfulness, latency, cost/1,000 queries
  - known failures, labelled clearly: "development-set numbers; blind evaluation in progress"
  - setup and run instructions (`pip install -r requirements.txt`, `.env` with `GEMINI_API_KEY`, the offline pipeline, `answer.py`, the two eval scripts)
  - a "Roadmap" section: agent, Constitution and more Acts, API
- S.2 Make `requirements.txt` (pinned versions) and check the run instructions work in a fresh virtual environment.
- S.3 Demo, decision step. Try a small Gradio app on Hugging Face Spaces (free CPU, the Gemini key stored as a Space secret, a daily request cap so strangers cannot use up the free quota). I'll give the Gradio download size before installing.
  - **If it works within ~4 h:** keep it and link it from the README.
  - **If not:** record a short terminal demo GIF/video of `answer.py` and link that instead. Retry the live demo in Stage 8.
- S.4 Ayush reads the README with a recruiter's eye: are numbers clear in 30 seconds? Is anything over-claimed?
- S.5 Repo goes public (Ayush pushes). Final check before pushing that no committed file mentions AI assistance.

**Deliverables:** `README.md` v1, `requirements.txt`, demo link or recording.
**Exit:** a stranger can understand the results and run the project from the README alone; the repo is public.
**S.C Learning checkpoint** (short: how to explain the project in 60 seconds and in 5 minutes).

---

## Stage 3: Retrieval fixes on the Labour Act (≈25–35 h)

**Goal:** fix the known misses one change at a time, without overfitting the dev set.

**Steps**
- 3.0 Grow the dev set by 20–30 harder Labour questions (rows 101+), mostly "situation, not legal term" and "needle in a list". Labels come from reading the law, **never** from the system. Reason: only 2 current questions test situation wording, too few to measure a fix.
- 3.1 Token audit: count tokens of every piece with the bge tokenizer and list every piece over 512. Section 2 is known; are there others?
- 3.2 Split Section 2 into one piece per definition, with labels like `Section 2(x): "labour" means…`. Test: the definition count matches the text, and the joined pieces equal the original. Measure: row 8 and all retrieval metrics (free), then end to end.
- 3.3 BM25 as a third RRF list (`rank_bm25`, tiny). Exact legal terms and numbers. **Decision:** keep if Recall/MRR improve beyond noise. It is likely to matter more for the Constitution ("Article 17"), so even if it is neutral here, re-test it in Stage 6.
- 3.4 Always-on query rewrite: one Gemini call turns everyday words into legal terms; search with original + rewrite, fused. Measure quality **and** the extra latency and tokens. Watch not_in_act refusals. **Decision:** keep only if gains beat the noise floor and add no new failures. Either way, its numbers become the bar the agent must beat in Stage 4.
- 3.5 (Nice, only if the remaining misses look like embedding weakness) Try `bge-base-en-v1.5` (≈440 MB download, so say the size first). `bge-m3` (≈2.3 GB) only if there is a strong reason.

**Deliverables:** larger dev set, token audit, new pieces + embeddings, BM25 result, rewrite result.
**Metrics / baseline:** full Stage 2 scoreboard against the Stage 2 baseline; target rows 8, 83, 94, 75, 86.
**Exit:** each change kept or dropped with a table, and a new baseline set.
**3.C Learning checkpoint.**

---

## Stage 4: Agentic RAG (≈35–45 h)

**Goal:** retrieve → grade → (rewrite → retry, max 2) → answer or refuse, and prove whether it is worth its cost.

**Steps**
- 4.1 Design on paper: state (question, queries tried, sections, grades, steps), nodes, edges, step limit, the grader's JSON output (`{"enough": bool, "useful_sections": [...]}`). Draw the diagram.
- 4.2 Build and measure the **grader alone** as a classifier. Gold labels already tell us whether the right section is in the pile. Report precision and recall of "enough".
- 4.3 Agent loop in plain Python in `agent.py`. Save a trace for every question (each step, query, grade).
- 4.4 Evaluate against (a) the Stage 3 baseline and (b) always-on rewrite. Report quality plus **LLM calls/query, latency p50/p95, tokens/query**. Develop on a 20-question subset, then do one full run.
- 4.5 **Decision:** if the agent beats both beyond noise, it becomes the default. If not, keep it as an optional "deep" mode and report honestly that the simple pipeline was as good and cheaper. Both are good interview stories.
- 4.6 Port to LangGraph (small pip install; I'll say the size first). Regression with the LLM cache: same decisions and traces on the dev set. Write down what LangGraph adds (typed state, conditional edges, checkpointing, streaming, tracing) and what it costs.

**Deliverables:** `agent.py` (plain), LangGraph version, traces, grader report, comparison table.
- 4.7 **MRV wrap-up:** update the demo to the Stage 4 default pipeline; run blind Half A (Labour) once; README v2 with agent vs pipeline numbers and the Half A results.

**Exit:** agent decision made with numbers; both versions give the same traces; MRV reached (demo updated, README v2 published).
**4.C Learning checkpoint.** This is also a natural point to pause for other projects if needed.

---

## Stage 5: Multi-Act foundation (≈12–18 h)

**Goal:** make the pipeline work for any Act, with the Labour Act results unchanged.

**Steps**
- 5.1 Propose (for approval) a per-Act data layout and settings: unit name (Section or Article), structure (Chapters, Parts, Schedules), file names. Make the offline scripts take an Act id.
- 5.2 Regression: rebuilding the Labour Act with the general scripts gives identical sections, pieces and embeddings.
- 5.3 Citations with Act names, e.g. `[Labour Act 2074, Section 42]` and `[Constitution, Article 17]`. Update the prompt rules, the citation regex + tests, and the gold format in the golden set (`labour:42;constitution:17`). Re-run Labour; numbers must hold within noise.
- 5.4 Write down the routing plan for Stage 7: (a) one global index over all Acts as baseline, versus (b) a router that picks the Act(s) or "none" and filters.

**Exit:** the Labour Act is rebuilt identically, Act-named citations are measured, and the layout is approved.
**5.C Learning checkpoint.**

---

## Stage 6: Constitution (≈40–55 h), the heart of the project

**Goal:** accurate retrieval and **exact quoting** of the Constitution.

**Steps**
- 6.1 Source check: the file is the 2015 unofficial translation. Find out which amendments came later and whether an amended English text exists. Record this in `sources.csv` and decide (update the source, or state the gap clearly in answers and the README).
- 6.2 Extract and clean: running headers ("Constitution of Nepal 2015, Unofficial English Translation"), page numbers "- 7 -", "Explanation:" blocks.
- 6.3 Split by Article with the expected-next-number rule. Gap check: the Preamble, every Article (308 expected; verify against the text), the Parts, and the Schedules handled separately.
- 6.4 Pieces by clause, with labels like `Constitution | Part 3 Fundamental Rights | Article 17: Right to freedom | Clause (2)`. Token audit.
- 6.5 Golden set: 50–60 Constitution questions (rights, structure, procedures, everyday situations, "quote Article X", not_in_constitution, and a few that overlap with the Labour Act).
- 6.6 Direct-reference lookup: "Article 17(2)" or "Section 42" goes straight to the text with a deterministic regex route. New metric: **quote fidelity** (the quoted text is a verbatim substring of the source).
- 6.7 Run the full scoreboard per Act and combined. Labour numbers must not drop beyond noise (cross-Act interference). Re-test BM25 here.
- 6.8 Extend the blind-set brief if needed (the Constitution was in the first brief).

**Exit:** gap check clean; Constitution scoreboard with faithfulness and quote fidelity; Labour unchanged.
**6.C Learning checkpoint.**

---

## Stage 7: Consumer Protection → Privacy (≈25–35 h, one Act at a time)

**For each Act:**
- Clean and split, gap check, pieces + token audit.
- 15–25 golden questions.
- Send a blind brief for this Act.
- Scoreboard; earlier Acts must not drop.

**After Privacy (4 Acts live):** routing experiment, (a) global index versus (b) router.
- New metric: **Act accuracy**, meaning the right Act(s) were chosen.
- Overlap questions (privacy is in both Constitution Article 28 and the Privacy Act) are gold multi-Act cases.
- **Decision:** use the router only if it improves quality or latency beyond noise without losing overlap questions.

**Exit:** all 4 must-have Acts live, routing decision made with numbers, all per-Act scoreboards within targets.
**7.C Learning checkpoint** (one, after both Acts; a short mini-checkpoint after Consumer Protection).

---

## Stage 8: API, Docker, CI, load test, deploy (≈35–45 h)

**Steps**
- 8.1 FastAPI (small install): `POST /ask` returns answer, citations, section texts, timings and refusal flag; also `GET /search` and `GET /health`. Input limits, timeouts, a clear error on Gemini quota, no logging of the user's text beyond what we need. Tests with TestClient and a fake LLM.
- 8.2 A minimal web page or Gradio front end (Nice).
- 8.3 Dockerfile. **Size warning:** Docker Desktop is a large download (around 1 GB or more). Option: skip local Docker and let Hugging Face build the image remotely.
- 8.4 GitHub Actions CI: `pytest` + a linter on every push. No models, no API key.
- 8.5 Load test with `locust` (≈20 MB). Retrieval-only and fake-LLM endpoints for throughput and p95; a small real-Gemini test inside the free limits.
- 8.6 Deploy to **Hugging Face Spaces (Docker)**. Its free CPU tier has enough RAM for torch + bge-small + bge-reranker-base. Render's free tier (512 MB) does not. The Gemini key is stored as a Space secret. Measure cold start.
- 8.7 Prompt-injection check: a few attack questions ("ignore your rules…") in the test set.

**Exit:** public URL works; CI green; load-test numbers recorded.
**Decision:** if latency on the free CPU is too high (p95 over about 10 s), try a smaller reranker or a lower rerank depth as a measured experiment.
**8.C Learning checkpoint.**

---

## Stage 9: Final honest evaluation, README, resume (≈25–35 h)

**Steps**
- 9.1 Freeze the system (git tag). Label the blind questions by reading the law. The system is **never** run on them before this step.
- 9.2 Run the blind set **once**. Report dev numbers and blind numbers side by side.
- 9.3 Error analysis: put every blind failure in a bucket (retrieval miss, routing miss, grader mistake, unfaithful generation, wrong refusal, label error), with counts and 3–5 worked examples.
- 9.4 README: problem, architecture diagram, how to run, results tables (retrieval, end to end, cost/latency, agent vs pipeline), error analysis, limitations (unofficial translations, amendments, not legal advice), demo link.
- 9.5 Resume bullets written **only** from the final measured numbers.

**Exit:** README published; bullets drafted.
**9.C Final learning checkpoint** (whole-system walkthrough + a mock interview).

---

## Stage 10: Nice to have (only after Stage 9)

- More Acts, one at a time with the same per-Act steps as Stage 7: RTI (small, ~4,300 words), Civil Code (404 pages, ~91,500 words; check crowding and latency), Penal Code, Companies (broken spacing), Income Tax (Schedule), Electronic Transactions, Motor Vehicles.
- Nepali-language questions.
- An MCP server exposing the law tools.
- Streaming answers.
- Comparing a stronger Gemini model.
- Fine-tuning the embedder on our questions.

---

## Blind test set protocol

- **Brief:** Labour + Constitution in Stage 0, then one per Act as it is added.
- **Size:** 3–5 friends, 10–20 questions each per Act; aim for about 100–150 in total across the 4 Acts (weighted toward the Constitution).
- **Storage:** `eval/blind/`. They are labelled by reading the law, and the system is never run on them until 9.2. The one exception is Labour Half A, run once at MRV (Step 4.7).
- **If writers do not deliver:** ask in a class group. Accept a smaller set and state its size honestly in the README.

## Downloads (slow internet), with sizes stated before each install

| Tool | Size | When |
|---|---|---|
| pytest | ≈3 MB | Stage 1 |
| rank_bm25 | tiny | Stage 3 |
| langgraph | small, plus its dependencies | Stage 4 |
| fastapi + uvicorn | ≈5 MB | Stage 8 |
| locust | ≈20 MB | Stage 8 |

Optional and large: bge-base (≈440 MB), Docker Desktop (around 1 GB or more), bge-m3 (≈2.3 GB).

## Risks and what we do

| Risk | What we do |
|---|---|
| Gemini 503s, quota, or model retirement | Backoff, cache, retrieval-first checks, overnight runs. Re-baseline once if the model changes. |
| Overfitting the dev set | Grow it with harder questions (3.0); blind set for final numbers. |
| Unofficial or outdated translations (the Constitution has amendments) | Source check in 6.1; disclaimer in answers and README. |
| A PDF structure breaks the splitter (Constitution Parts, Explanations and Schedules) | Gap checks; that Act's stage absorbs the time; it does not block other Acts. |
| LLM judge is biased or wrong | Happened: v2 missed a Wrong answer (row 16) in the first unseen spot check. The judge is triage only; faithfulness comes from hand labels. Answers that do not cite every gold section are flagged for a human regardless of the judge. |
| The agent does not beat the simple pipeline | Report it honestly; it becomes an optional mode. Still a strong story. |
| Blind writers drop out | Fallback in the protocol above. |
| Free CPU too slow after deploy | Measured experiment with a smaller reranker or lower rerank depth. |
| Scope creep | The Must/Nice marks above; anything new goes to Stage 10 unless the plan changes log says why. |

## Verification (how we know the plan is being followed)

- Every stage ends with a scoreboard table (`compare.py`) in LEARNING_LOG.md, `pytest` passing, and a completed C1–C6 checkpoint.
- Refactors are checked by **identical outputs** (regression), not by "looks fine".
- Final claims in the README and resume come only from Stage 9 blind-set runs.

---

## Plan changes

| Date | Change | What we learned | Why the plan changed |
|---|---|---|---|
| 2026-12-11 | Plan created | Repo check: RRF code committed, run at 14/100; RRF duplicated in two scripts; MiniLM default trap; Section 2 = 791 words | — |
| 2026-12-11 | Scope set to exactly 4 Acts: Labour, Constitution, Consumer Protection, Privacy. RTI and Civil Code moved to nice-to-have. Old Stage 8 (Civil Code) removed; later stages renumbered (API = 8, Final = 9, Extras = 10). | Ayush's decision on scope | Smaller, focused corpus centred on the Constitution; about 60 h less work |
| 2026-12-11 | (1) Repository rule: no mention of AI assistance in any committed file; plan reworded so `docs/PLAN.md` can be committed. (2) New Milestone S "Showable v1" after Stage 2. (3) Minimum resume-worthy version defined (Stages 0–4 + Showable v1 + light deploy + Labour blind Half A), with a cut order. (4) Time-box rule: over +50% of estimate → stop and decide. (5) Labour blind set split into Half A (MRV) and Half B (final). | Ayush is applying for jobs now and has 3 more projects after this one | Need something showable early, a clear smaller finish line, and a guard against stages dragging on |
| 2026-12-11 | Working agreement changed: autonomous work inside each stage, a commit after each completed step, and stops only at checkpoints, >50 MB downloads, file deletes/moves/layout changes, `.env`/key matters, and close or surprising decisions. A 5-line code/commit summary added to C6. | Step-by-step "go" approvals slowed progress; the checkpoints are where understanding happens | Faster progress without losing the learning checkpoints |
| 2026-12-11 | Stage 0 done. Baseline is now `rrf` (in pile 0.960, 2 wrong refusals, 25/25 refused). No plan change, but the hand-check sample in 2.6 must include rows 8 and 94. | Row 94 went from an honest refusal to a misleading answer that the metrics scored as an improvement | Confirms Stage 2 (faithfulness) must come before more retrieval experiments |
| 2026-12-15 | Stage 0 checkpoint (C1–C6) done. Proposed for Stage 2.5: add a rubric label "Faithful but wrong" (accurate quote, wrong rule), and report harmful labels as their own count. Approved by Ayush on 15 Dec and added to 2.5. Old exploration scripts moved to `src/scratch/` (Step 1.1). Stage 0 exit item "brief sent" was still open: blind brief not sent as of 15 Dec; Ayush sends it on 15 Dec. | Row 94 is faithful to its cited text (2(m)) but wrong (Section 66 applies) | A check against the cited text alone would score row 94 as correct |
| 2026-12-15 | Stage 1 done. Regression: 0 differences (retrieval 300/300 rankings, 400/400 saved prompts). Additions beyond the step list: temperature in the LLM cache key; temperature, reranker and embedding model in run metadata. For 2.4: `eval_answers.py` still needs a command-line switch for cache off and temperature. | A cache key or metadata that leaves out a setting makes a changed run look unchanged | Found at the C4 check questions; cheap to fix before Stage 2 depends on it |
| 2026-12-16 | Stage 2.2 rule: latency (p50/p95), tokens and cost are computed only from fresh LLM calls (`from_cache` is False); cached answers are left out. `eval_answers.py` and `compare.py` already filter this way. | A cached answer returns in about 0 s and has no new token cost | Mixing cached and fresh answers would make the system look faster and cheaper than it is |
| 2026-12-16 | Stage 8 decision added: decide whether the deployed API uses the LLM cache at all. Only if it does, make the cache safe for concurrent requests (e.g. SQLite instead of the JSON file). | The cache is one JSON file, read and rewritten by a single process; it was built for repeatable evaluation runs | Several requests writing the file at once could lose entries or corrupt it; a deployed API may not need the cache at all |
| 2026-12-16 | Blind questions from writer A arrived (`eval/blind/writerA.txt`, 20 questions). Act assigned by reading the question only: 8 Labour (lines 1, 2, 3, 4, 5, 13, 14, 17), 12 Constitution. Lines 9, 10 and 18 were unclear; Ayush decided to treat them as Constitution for the split, without asking the writer (real users will not name the Act either). At labelling time, check both Acts for these three and set the gold from whichever Act answers (or not_in_act); if one turns out to be Labour, it gets its own coin flip into Half A or B then, and the existing split does not change. Labour split at random per writer: Python `random.Random(20261216).shuffle`, first half = Half A (lines 1, 3, 13, 14), rest = Half B (2, 4, 5, 17); recorded in `eval/blind/labour_split.csv`. Rule for later writers: split each writer separately the same way; an odd one out goes to the smaller half overall (coin flip if equal). The system was not run on any of these questions. | Split per writer so both halves get every writer's style | Half A is run once at MRV (4.7); Half B stays untouched for Stage 9 |
| 2026-12-17 | Stage 2.6 done. Rubric rule added (and so also in the judge prompt): a missing part is judged against the reference answer, not only against what the question asks. Rows 3 and 37 are Partly correct under this rule; row 86 relabelled Partly correct for consistency with rows 39 and 48. Final hand labels: `eval/faithfulness_labels_ayush.csv`; the blind second labels (`_second.csv`) are kept unchanged as the agreement record. | Two labellers agreed on 23 of 25 labels and on 25 of 25 harmful / not harmful; both disagreements were the same question (complete against the question or against the reference?) | One fixed rule makes labels repeatable and gives the 2.7 judge the same standard. Faithfulness is conservative: 12/18 under this rule, 14/18 if judged against the question only |
| 2026-12-17 | Stage 2.4 done. Noise floor: 1 of 100 outcomes flipped between two identical runs (row 94), so no `temperature=0` experiment (rule: more than 2). Baseline stays the original `rrf` run. Open for the Stage 2 checkpoint: `is_refusal` counts an answer that gives content and then the refusal sentence as refused (row 94 in the rerun); a separate "mixed" outcome would change a metric's definition. | Same retrieval in 100/100, 95/100 texts differ, but outcomes are stable; cost per 1,000 questions is $0.88, not the $0.52 smoke-test estimate | A change that moves one question is within noise and must not be called an improvement |
| 2026-12-17 | Stage 2.7 first judge run: 22 / 25 (25 / 25 on harmful), but the rubric named three of the 25 test rows (94, 37, 3) as examples; 19 / 22 on the other rows. Decision (Ayush, option A): fix the test, not the judge. Test-row examples replaced by general descriptions; re-run to `faithfulness_labels_judge_clean.csv` (`judge.py tag=clean`); the plan's 2.7 rule is applied to the clean run. The one allowed prompt improvement is still unused. Also: `judge.py` pauses 5 s between fresh calls, and `llm.py` waits 60 s once on a per-minute 429 (a per-day or second 429 still stops). This changes the Stage 0 rule "429 stops at once" for `eval_answers.py` too. | Examples in a judge prompt must never come from the test set; all three judge disagreements were stricter than the human, and one invented a claim about the reference | A judge agreement measured on rows it was shown is not evidence |
| 2026-12-17 | Stage 2.7 clean judge run (no test rows in the rubric): 22 / 25 again, but 0 of 1 harmful answers caught (row 94 labelled Partly correct). New adoption rule: ≥ 22 / 25 AND every hand-labelled harmful answer labelled harmful. Clean run fails it. The plan's one prompt improvement is now used: judge-only instructions (the human rubric is unchanged) to (A) check whether the rule the answer relies on decides the user's situation, compared with the gold sections (5, not 2, when it leads to a different conclusion), and (B) only call something missing if it is in the reference answer. Re-run on the same 25 with `tag=v2`; if it fails either part, the judge is not used and we stay with hand checks. Independently: `metrics.needs_review` flags every answer that gives content without citing every gold section (including mixed answer-then-refusal replies), shown by `compare.py` and `eval_answers.py` for a human to read. | With only one harmful answer in the sample, catching it is weak evidence; the review flag does not depend on the judge. The v2 prompt was written after seeing these 25 answers, so its score on them is not an unseen test; the per-stage spot checks are | A judge that agrees on labels but misses the one misleading answer fails at the job it is for |
| 2026-12-17 | Stage 2.7 decided: judge v2 **adopted**. Agreement 24 / 25 (only row 67 differs; the judge's reading is defensible, since the reference says "to and from"), harmful 1 / 1 caught, harmful / not harmful 25 / 25. Checked: the v2 instructions contain no section number, topic or wording from the 25 test answers. Use from now on: (1) the judge labels every answer in future runs; (2) each stage, 10 judged answers are hand-checked as a spot check; (3) `needs_review` answers (content given, a gold section not cited, or mixed) always go to a human, whatever the judge says. The v2 prompt is frozen; any edit needs a new check against the 25 hand labels. Remaining Stage 2 exit work: a judge mode for whole runs, faithfulness % in the scoreboard, and the baseline's faithfulness % (about 75 Gemini calls, started by Ayush). | Caveats: only 1 harmful answer in the sample, and v2 was designed after seeing the clean run fail on the same 25 answers, so 24 / 25 is a development score, not an unseen test; the spot checks are the real test. 2 of the 24 matching labels gave a false reason about the reference (rows 3 and 78) | Both adoption conditions met; the spot checks and the review flag cover the caveats |
| 2026-12-17 | Blind questions from writers B, C and D arrived (`eval/blind/writerB.txt` 20, `writerC.txt` 15, `writerD.txt` 20 questions; D's file has a header and blank lines, so its questions are on odd lines 3–41, and `line` means the line in the file). Act assigned by reading the question only, same as writer A; unclear ones count as Constitution. B: 13 Labour (1–12, 14), 7 Constitution (13, 15–20), unclear 13. C: 7 Labour (1–6, 14), 8 Constitution (7–13, 15), unclear 8 (working abroad) and 12 (disability rights). D: 10 Labour (3–21 odd), 10 Constitution (23–41 odd), unclear 33 (no money for a lawyer, like A line 9). At labelling time, check both Acts for every unclear line (and for Labour questions that may belong to another Act, e.g. SSF, bonus, foreign employment, they become not_in_act for the Labour Act if it does not answer them). Split: one generator `random.Random(20261217)`, writers in order B, C, D; each writer's Labour lines sorted, shuffled, first half = Half A, second half = Half B; the odd one out (last after the shuffle) goes to the smaller half overall, coin flip `random() < 0.5` = Half A if equal. B's odd one (line 2) had a tie at 10–10: flip 0.368 = Half A; C's odd one (line 4) went to the smaller half (B). Recorded in `eval/blind/labour_split.csv` (A rows unchanged). Totals: **38 Labour (Half A 19, Half B 19), 37 Constitution**, 75 questions from 4 writers. Writer E's file is empty and not yet split. The system was not run on any of these questions. | The per-writer split keeps both halves balanced (19 / 19) | Half A is run once at MRV (4.7); Half B stays untouched for Stage 9 |
| 2026-12-17 | Whole-run judge on the `rrf` baseline. Found on unseen answers: the judge labelled 7 of 27 clean refusals as answers (rows 10, 29, 34, 35, 44, 60, 64; none in the validation 25). Rule change: refusals are labelled by code (refusal sentence in the first line: Correct refusal if not_in_act, else Wrong refusal); mixed answers go to a human; only real answers go to the judge, whose prompt stays frozen. Raw judge file kept unchanged; code labels applied when scoring (`label_faithfulness.final_labels`). Baseline faithfulness by the judge: 55 / 73 = 75%, harmful 1 / 100 (row 94) *(withdrawn the same day: the spot check found row 16 Wrong, which the judge missed; these are not results)*, 17 partly correct, 25 / 25 correct refusals, 2 wrong refusals. Stage 2 exit item "faithfulness % of the baseline known" is met; the first 10-answer spot check is still open. | A judge is only validated for the kinds of answer its sample contains; the validation's refusals were easy | Deterministic rules where code can decide; the judge only where judgement is needed |
| 2026-12-17 | Stage 2 spot check (10 real answers, unseen, seed 20261217): judge v2 agreed on 8 / 10 but caught **0 of 1** harmful answers. Row 16 (chemical supplier) cites 72(2), which applies to equipment manufacturers and installers, so it states a false obligation (Wrong); the judge said Correct & supported. Row 23 leaves out the home-treatment year in 143(2) that the reference gives (Partly correct); the judge said Correct & supported. Decision (Ayush): the judge's faithfulness is **not a headline**; the judge is triage only (`compare.py` rows renamed). The baseline is hand-labelled in full: 45 remaining real answers (`label_faithfulness.py rest ayush_rest`); `label_faithfulness.py hand` gives the hand-only number. The 75% / "1 harmful" in the row above is withdrawn. | A judge tuned on 25 answers passed them and failed on new kinds (refusals in the whole run, a sub-section applied to the wrong person here). The review flag also misses row 16 because it cites the gold section | Faithfulness numbers in the README must come from hand labels |
