# Learning log: Nepal Law RAG

One entry per step. For each step: what we did, why, the problem, the fix, and how I would explain it in an interview.

---

## Earlier steps (summary from the first chat)

These were done before this log started. One line each.

1. **Government sites unreachable.** They timed out from my network. Fix: downloaded the 11 Acts from international mirrors (FAOLEX, ICNL, Wayback Machine and others).
2. **Section number alone on a line.** PyMuPDF put "12." on one line and the title on the next. Fix: `clean.py` joins marker-only lines to the next line.
3. **"Section 151." bug.** A cross-reference broke across lines and looked like a new section. Fix: a marker right after words like "section" or "chapter" belongs to the previous sentence.
4. **Fake section starts.** Fix: the expected-next-number rule in `split.py` (after section N, only "N+1." can start a new section). Getting 183 sections with no gaps proves nothing was skipped.
5. **Law text must stay exact.** Fix: keep the original `text` untouched, and make a separate cleaned `text_for_embedding` for search.
6. **Finding is not answering.** The search can find a related section that does not contain the answer. Fix: the prompt tells Gemini to refuse when the answer is not in the given sections.
7. **512-token limit.** Eight long sections are cut off by the embedding model. Not fixed yet, but noted.
8. **Answer hidden inside a big section.** Fix: cut sections into sub-section pieces (547 pieces). The example question moved from rank 7 to rank 1.
9. **Wrong labels in my golden set.** 6 of my first 10 "not in Act" questions were actually answered by the Act. Fix: check every label by reading the section, never by using the search system.
10. **Gemini free-tier limits.** Fix: use `gemini-3.1-flash-lite`, and always use the same model when comparing two settings.
11. **Pieces can show Gemini the wrong half of a section.** Rows 30 and 37 were wrongly refused with 5 pieces. Tackled in Step 2 below.

---

## Step 1: Set up git (5 Dec 2026)

**What we did:** `git init`, renamed the branch to `main`, added `.DS_Store` to `.gitignore`, then made the first commit (`03986eb`, 45 files).

**Why:** git keeps save points (commits) of the project. Before changing working code, we want a save point we can go back to. Commits stay on my Mac. Nothing goes to GitHub until I run `git push`.

**Words I learned:**
- *commit*: a save point with an ID.
- *staging area*: the "cart" of files to save (`git add`).
- *branch*: a named line of history.
- *`.gitignore`*: a list of files git must never save.

**Problem:** `git commit` opened the vim editor and left a "swap file" behind, so vim showed a warning screen I could not get out of.

**Fix:** closed the terminal, ran `pkill vim`, deleted the swap file, checked with `git log` that nothing was saved by accident, then committed with `-m "message"` on one line.

**Safety check:** `.env` (my API key) did not appear in `git status`, so it can never be uploaded by mistake.

**Interview version:**
I version-controlled the project from the start and made sure secrets are excluded with `.gitignore`, so the API key can never leak into the history.
Every experiment gets its own commit, so each result can be traced back to the exact code that produced it.

---

## Step 2: Experiment: give Gemini whole sections instead of pieces (5 Dec 2026)

**What we did:** added a `whole` switch to `src/eval_answers.py`. The search still runs on small pieces. But for each piece found, Gemini gets the whole section it belongs to, each section only once.

Run with: `python src/eval_answers.py 10 gemini-3.1-flash-lite whole`
Results saved to: `eval/answers_gemini-3.1-flash-lite_top10_whole.json` (the old results file is untouched).

**Why:** pieces are good for finding answers, but sometimes Gemini got the wrong part of the right section. Example: for "careless damage", it got the "intentional damage" rule of Section 131.

**Fair test:** same 60 questions, same model (`gemini-3.1-flash-lite`), same top 10 pieces. Only one thing changed: what Gemini reads. I checked that the search found the same sections for all 60 of 60 questions in both runs.

**Results:**

| Setting | Right section in pile | Right section cited | Wrongly refused | No-answer refused correctly |
|---|---|---|---|---|
| Pieces | 0.958 | 0.938 | 3 (15, 18, 41) | 12 of 12 |
| Whole sections | 0.958 | 0.958 | 2 (15, 41) | 12 of 12 |

**What changed, in the actual answers:**
- Row 18 (inspector stopped work): before, a refusal. After, a correct answer (apply within 7 days, decided within 15 days, Section 77(5) and 77(6)).
- Row 37 (careless damage): before, a **wrong** answer about intentional damage that still got full marks, because it cited Section 131. After, the correct careless-damage rule (Section 131(3)).
- Row 30 (pay during strike): before, only half the rule. After, both halves (half pay if legal, no pay if illegal).

**Cost:** Gemini reads about 1,490 words per question instead of about 510 (an estimate), so roughly 3 times more text. That means slower answers and higher cost on a paid plan.

**Problems found:**
1. My "cited" metric only checks that the right section number appears. It gave full marks to a wrong answer (old row 37). I need a faithfulness check: read answers by hand to see if they are actually true.
2. Rows 15 and 41 still fail because the search never finds the right section. Whole mode cannot fix that. They need better search (hybrid search, reranker).

**How far to trust it:** a one-question difference in the score, from one run. But reading the answers shows clearly better answers in three rows.

**Interview version:**
I search over small sub-section pieces for precision, but give the LLM the full parent section for context. This fixed answers where the model saw the wrong half of a section, without hurting refusals (12 of 12 still correct), at about 3 times the prompt size.
It also showed me that "cited the right section" is a weak metric: one answer cited the right section but stated the wrong rule, which is why I am adding a hand-checked faithfulness review.

---

## Step 3: Experiment: one slot per section (6 Dec 2026)

**What we did:** added a `unique` mode to `src/eval_answers.py`. The search takes the top 30 pieces, walks down the list best first, and keeps only the first piece of each section until it has 10 different sections. Gemini still gets whole sections. Also fixed the "Recall@5" label in `src/eval_retrieval.py` (it now prints Recall@10, built from `recall_k`).

Run with: `python src/eval_answers.py 10 gemini-3.1-flash-lite unique`
Results saved to: `eval/answers_gemini-3.1-flash-lite_top10_unique.json`

**Why:** for row 15, all 10 search slots were filled by pieces of only two sections (52 and 53), so other sections never got a chance. Duplicates waste slots. In the `whole` run, Gemini saw only about 7 different sections per question on average, not 10.

**Bug found on the way:** my two scripts measured different searches. `eval_retrieval.py` already kept one piece per section (Recall@10 = 0.979), but `eval_answers.py` kept duplicates (right section in pile = 0.958). So my retrieval score described a slightly better search than the one Gemini actually got. Lesson: the evaluation must use exactly the same retrieval as the real system.

**Measure first:** before spending Gemini calls, I ran `eval_retrieval.py` to predict the result. It showed row 41 found at rank 9 (so this change should fix it) and row 15 still missed (so this change cannot fix it).

**Fair test:** same 60 questions, same model, same top 10, whole sections in both runs. Only the duplicate removal changed.

**Results:**

| Setting | Right section in pile | Right section cited | Wrongly refused | No-answer refused correctly | Section text per question |
|---|---|---|---|---|---|
| Pieces | 0.958 | 0.938 | 3 (15, 18, 41) | 12 of 12 | about 510 words (estimate) |
| Whole sections | 0.958 | 0.958 | 2 (15, 41) | 12 of 12 | 1,489 words |
| Whole + one per section | 0.979 | 0.979 | 1 (15) | 12 of 12 | 2,075 words |

Full prompt length (measured for the first time): 2,163 words on average, 3,312 at most.

**What changed in the answers:** row 41 (working on the weekly day off) went from a refusal to the correct answer: substitute leave within twenty-one days [Section 42].

**Cost:** about 40% more section text than the `whole` run (10 different sections instead of about 7).

**Still failing:** row 15. Section 163 is not in the top 10 different sections. It needs a better search, not a different prompt.

**Words I learned:**
- *Recall@10*: (right sections found in the top 10) / (right sections needed).
- *Reciprocal rank*: 1 / (position of the first right section), or 0 if missing. Rank 1 gives 1.0, rank 2 gives 0.5, rank 9 gives 0.11.
- *MRR*: the average reciprocal rank over all answerable questions. Example: ranks 1, 2 and 9 give (1.0 + 0.5 + 0.11) / 3 = 0.54.

**How far to trust it:** these fixes were chosen after looking at these same failures, so the 60-question set now flatters the system. With only one failure left, this set cannot guide more experiments. Next: grow the golden set with harder questions, and keep a separate blind test set for the final numbers.

**Interview version:**
I found that my retrieval metric and my end-to-end evaluation were using slightly different retrieval logic, so I aligned them. Then I removed duplicate sections from the top 10, which raised end-to-end recall from 0.958 to 0.979 and fixed one more wrong refusal, at about 40% more prompt text.
Because I tuned on the same questions I measured on, I treat these as development numbers, and the final numbers will come from a separate blind test set.

---

## Step 4: Grow the golden set from 60 to 100 questions (6 Dec 2026)

**What we did:** added 40 questions (rows 61 to 100), each about a section not used before:
- 16 normal single questions
- 6 "needle in a list" questions (the answer is one item in a long list or definition): rows 71, 78, 83, 89, 92, 97
- 5 multi questions
- 13 not_in_act questions

8 of them are written very casually, the way people really type: rows 61, 63, 69, 71, 82, 85, 89, 97.

New totals: 67 single, 8 multi, 25 not_in_act.

Also: `random_section.py` now reads the "already used" sections straight from the golden set, instead of from a hand-typed list (which was out of date: 16 sections listed, 42 really used).

**Why:** after Step 3, only one failure was left. The old 60 questions were also the ones we had looked at while tuning, so they flattered the system. We needed new, harder questions to find new weaknesses.

**How the labels were checked:** read each section and wrote the reference answer only from its text. Searched the whole Act for each question's key words, to make sure no other section also answers it (this turned the pregnancy question into a multi, 6;81). For not_in_act questions, searched for all likely words and found no real answer.

**Results (one slot per section, whole sections, gemini-3.1-flash-lite, top 10):**

| Questions | Recall@10 | MRR | Wrongly refused | No-answer refused correctly |
|---|---|---|---|---|
| Old 60 (48 answerable) | 0.979 | 0.733 | 1 (15) | 12 of 12 |
| New 40 (27 answerable) | 0.889 | 0.646 | 2 (83, 94) | 13 of 13 |
| All 100 (75 answerable) | 0.947 | 0.702 | 3 (15, 83, 94) | 25 of 25 |

Average prompt length: 2,211 words.

**The new failures and why:**
- Row 83 (threat to call the police unless I keep working unpaid; Section 4, forced labour): the question describes a situation, the law names the idea. The search followed the word "stole" to Section 131.
- Row 94 (manpower agency without a licence; Section 66): seven license sections from the same chapter filled the list. Same pattern as row 15.
- Row 86 (complaint to the boss; Sections 113 and 114): found 114, missed 113. "Unpaid benefits" pulled in Section 148 first.
- Row 75 (pregnant, lighter work, pay cut; Sections 81 and 6): found 81, missed 6, because the pay rule hides in a section about discrimination. Gemini answered half and honestly said the rest was not in the given sections.

**Two failure patterns:** (1) the general topic crowds out the specific rule (rows 15, 94, 86), and (2) the user describes a situation while the law uses a legal name for it (rows 83, 75).

**Problem:** These 40 questions were written after reading the law, so they may still be easier than real users' questions.

**Fix:** the final blind test set will be written by other people.

**Interview version:**
When my development set got close to perfect, I grew it from 60 to 100 questions with harder cases. Recall@10 on the new questions was 0.889 versus 0.979 on the old ones, which showed the old set was flattering the system.
Reading the failures showed two patterns: general topics crowding out the specific rule, and users describing a situation while the law uses a legal term. That told me which retrieval fix to try next.

---

## Step 5: Recall curve and "where is the gold section?" (8 Dec 2026)

**What we did:** added a recall curve to `src/eval_retrieval.py` (Recall@10, @15, @20, @30, each section counted once), and a helper `src/where_is_gold.py <ids>` that shows how deep the right section sits in the fast search: its rank among all 547 pieces, and its rank among different sections.

**Why:** before trying a fix, I wanted to know *how far* the missed sections were from the top 10. A section at rank 12 needs a small push; a section at rank 60 needs a different idea.

**Results (fast search only, 100 questions, 75 answerable):**

| Recall@10 | Recall@15 | Recall@20 | Recall@30 |
|---|---|---|---|
| 0.947 | 0.973 | 0.973 | 0.973 |

| Row | Gold section | Best piece rank (of 547) | Rank as a different section |
|---|---|---|---|
| 8 | 2 | 5 | 5 (found) |
| 75 | 6 | 16 | 11 |
| 86 | 113 | 20 | 15 |
| 15 | 163 | 32 | 14 |
| 94 | 66 | 58 | 33 |
| 83 | 4 | 114 | 59 |

**What it showed:**
- Two misses (75, 86) sit just outside the top 10. Taking 15 sections would catch them, but the prompt would grow by about 50%.
- The piece rank decides whether a reranker *can* help, because the reranker only re-sorts the top 50 pieces. Rows 75, 86 and 15 are inside that window. Rows 94 (piece 58) and 83 (piece 114) are outside it, so no reranker over 50 pieces can rescue them.

**Problem:** "take more sections" is the cheap fix, but it costs prompt size and does nothing for rows 83 and 94.

**Fix:** use this map to choose the next experiment: a reranker for the near misses (Step 6), and something that changes the *query* for the deep misses (planned: query rewriting).

**Interview version:**
Before changing retrieval, I measured how deep each missed answer was ranked. That told me which misses a reranker over the top 50 candidates could fix, and which needed a different idea, like query rewriting.
I chose the fix from that measurement, not by trying things at random.

---

## Step 6: Experiment: cross-encoder rerankers (8 Dec 2026)

**What we did:** added a `rerank [model]` mode to `src/eval_retrieval.py`. Fast search takes the top 50 pieces; a cross-encoder reads the question and each piece *together* and gives a new score; we sort by that score and keep each section once. `src/try_reranker.py <ids>` shows before/after for chosen rows. Tried two rerankers: `cross-encoder/ms-marco-MiniLM-L-6-v2` (small) and `BAAI/bge-reranker-base` (larger).

**Why:** the fast search (bi-encoder) turns the question and the piece into vectors *separately*, so it matches topics well but misses details. A cross-encoder sees both texts at once and can judge "does this piece answer this question?". Rows 15, 75 and 86 were near misses (Step 5), which is exactly what a reranker should fix.

**Fair test:** same 100 questions, same pieces, same embeddings, no Gemini. Only the ordering changed.

**Results:**

| Setting | Recall@10 | MRR | Misses |
|---|---|---|---|
| Fast search only | 0.947 | 0.702 | 15, 75 (half), 83, 86 (half), 94 |
| + MiniLM reranker | 0.913 | 0.755 | 8, 30, 54, 83, 86, 94, 96 (half) |
| + bge-reranker-base | 0.940 | 0.755 | 8, 30, 83, 94, 96 (half) |

**What changed:**
- bge-reranker-base fixed rows 15 (Section 163, now rank 1), 75 and 86, and raised MRR from 0.702 to 0.755: right sections moved higher.
- But it *lost* rows 8, 30 and 96 (half), which the fast search had found. Recall went down a little.
- Row 8 is interesting: the fast search has Section 2 at rank 5, but both rerankers push it out. Section 2 is one 791-word piece, and the reranker also reads at most 512 tokens, so it likely never sees the definition the question asks about.
- MiniLM was worse than bge on recall (0.913): it lost more rows (30, 54, 86, 96).

**Problem:** a reranker is not a pure improvement. It fixes some questions and breaks others, so replacing the fast search with it trades one set of failures for another.

**Also found:** `eval_retrieval.py` uses MiniLM unless you name a reranker, while `eval_answers.py` always uses bge-reranker-base. Easy to compare the wrong things by accident. To be fixed by defining the reranker in one place (plan, Stage 1).

**Fix:** keep both opinions instead of choosing one (Step 7).

**Interview version:**
I added a cross-encoder reranker over the top 50 candidates. It raised MRR from 0.70 to 0.76 and fixed three near misses, but it also dropped sections the first-stage search had found, so recall fell slightly.
That showed me a reranker is a trade-off, not a free win, which led me to fuse both rankings instead.

---

## Step 7: Experiment: Reciprocal Rank Fusion (RRF) (8 Dec 2026)

**What we did:** added an `rrf [model]` mode to `src/eval_retrieval.py`. We keep two ranked lists of sections, the fast search (over all pieces) and the bge reranker (over the top 50 pieces), and give each section a fused score:

score(section) = 1 / (60 + rank in list 1) + 1 / (60 + rank in list 2)

A section missing from a list gets nothing from that list. Then we sort by the fused score and keep the top 10.

**Worked example:** a section at rank 5 in the fast search and rank 1 in the reranker scores 1/65 + 1/61 = 0.0154 + 0.0164 = 0.0318. A section at rank 1 in the fast search but rank 20 in the reranker scores 1/61 + 1/80 = 0.0164 + 0.0125 = 0.0289. Doing well in both lists beats being first in only one.

**Why 60:** the constant keeps the top ranks from dominating. With 60, rank 1 and rank 10 differ only a little (1/61 vs 1/70), so a section that both lists agree on wins. This is the usual value from the original RRF paper. We did not tune it, so as not to overfit 100 questions.

**Why:** Step 6 showed the two searches fail on *different* questions. Fusion uses ranks only, so the two very different score scales (cosine similarity vs reranker logits) do not need to be matched.

**Fair test:** same 100 questions, same pieces, no Gemini.

**Results:**

| Setting | Recall@10 | MRR | Single R@10 | Multi R@10 | Misses |
|---|---|---|---|---|---|
| Fast search only | 0.947 | 0.702 | 0.955 | 0.875 | 15, 75 (half), 83, 86 (half), 94 |
| bge-reranker-base | 0.940 | 0.755 | 0.940 | 0.938 | 8, 30, 83, 94, 96 (half) |
| **RRF (both)** | **0.960** | **0.766** | 0.955 | **1.000** | 8, 83, 94 |

**What changed:** RRF kept the reranker's fixes (15, 75, 86), and won back 30 and 96. It has the best Recall@10 and the best MRR of all settings, and every multi question now has all its gold sections.

**Still failing, and why:**
- Row 8 (Section 2): the reranker ranks the long definitions piece low, and that pulls it out of the fused top 10. Fix planned: split Section 2 into one piece per definition.
- Row 83 (Section 4, forced labour): piece rank 114. The question describes a situation; the law uses a legal term. Fix planned: query rewriting.
- Row 94 (Section 66): piece rank 58, just outside the reranker's 50 candidates, and licence sections crowd it out.

**How far to trust it:** the gain over fast search is about one question in recall (0.947 to 0.960) and a clear gain in MRR. These are development numbers: I looked at these same questions while choosing the fix.

**Interview version:**
Because the embedding search and the cross-encoder failed on different questions, I fused their rankings with Reciprocal Rank Fusion. It got the best of both: Recall@10 0.96 and MRR 0.77, better than either alone, with no score calibration needed.
The three remaining misses each have a known cause, long definitions, legal-term mismatch and topic crowding, and each has a planned fix.

---

## Step 8: RRF end to end with Gemini, 100 questions (11 Dec 2026)

**What we did:** finished the full run `python src/eval_answers.py 10 gemini-3.1-flash-lite rrf`. It had stopped at question 14 on Gemini 503 (overload) errors. First I replaced the fixed 30-second retry with **exponential backoff**: wait 1, 2, 4, then 8 minutes on a 503, then stop. A 429 (quota used up) still stops at once, because waiting cannot fix it. The run resumed from question 15 and finished with no errors.

**Why:** Step 7 showed RRF is the best retrieval. The question here: does better retrieval give better *answers*?

**Fair test:** same 100 questions, same model (`gemini-3.1-flash-lite`), top 10 different sections, whole sections in both runs. Only the retrieval changed (`unique` fast search vs RRF).

**Results:**

| Setting | In pile | Cited | Wrongly refused | No-answer refused | Avg prompt words |
|---|---|---|---|---|---|
| `unique` (fast search) | 0.947 | 0.947 | 3 (15, 83, 94) | 25 of 25 | 2,211 |
| `rrf` | **0.960** | **0.960** | 2 (8, 83) | 25 of 25 | 2,272 |

**Every flipped question, read by hand:**
- Row 15 (provident fund not deposited): refusal → **correct** answer: complain to the Office, which can order double compensation [Section 163(2)(d)].
- Row 75 (pregnant, lighter work, pay cut): half → **full** correct answer. Section 81 for lighter work, plus Section 6: no pay cut.
- Row 86 (complaint to the boss): half → **full** correct answer. 15 days [Section 113], then the Office [Section 114].
- Row 8 (who counts as a labour): correct → **refused**. RRF dropped Section 2 from the pile (the long definitions piece; see Step 7).
- Row 94 (unlicensed manpower agency): honest refusal → **misleading answer**. Section 66 was still not in the pile, but Section 2 now was. Gemini quoted Section 2(m), "employer … includes a labour provider in the case of a labour supplied pursuant to this Act", and implied the agency is the employer. But 2(m) covers *licensed* supply. For an unlicensed agency, Section 66 says the worker is deemed a labour of the **main** employer. The quote is real; the conclusion is wrong.

**Problem:** by our metrics, row 94 looks like an improvement ("no longer wrongly refused"). In reality, an honest refusal became a confident, misleading answer. "Refused or not" and "cited the gold section" cannot see this. This is the second time (after old row 37) that a metric rewarded a wrong answer.

**Decision:** keep RRF as the new baseline. By the plan's rule, the end-to-end gain is only one question net, so RRF stays only if its retrieval MRR gain holds, and it does (0.766 vs 0.702). Three answers got clearly better (15, 75, 86); two got worse (8, 94).

**What it costs:** about 3% more prompt words (2,272 vs 2,211), and the reranker runs on every question (timing not measured yet; planned in Stage 2).

**What we learned:** a refusal is a *safe* failure; a wrong answer is a *harmful* one. The evaluation must tell them apart, so a faithfulness check is the next priority (Stage 2), with row 94 in the hand-check sample.

**Interview version:**
Fusing embedding search with a cross-encoder raised end-to-end recall from 0.947 to 0.960 and fixed three answers, with all 25 unanswerable questions still refused.
Reading every changed answer showed that one honest refusal had become a misleading answer that my metrics scored as an improvement, which is why I added a faithfulness evaluation before running more experiments.

---

## Stage 0 checkpoint: corrections to my own understanding (15 Dec 2026)

Things I mostly had right, but sharpened in the check questions:

- **RRF gives up confidence.** It keeps only the order of each list. A reranker gap of +9 vs -8 counts the same as +1.1 vs +1.0. That is the price of needing no score calibration. RRF still has one setting (k = 60); we just did not tune it.
- **Faithful is not the same as correct.** Row 94 quoted Section 2(m) accurately, so it is *faithful* to its cited text, but it is *wrong*: Section 66 is the rule for unlicensed agencies. A hand-check must compare against the reference answer and the gold section too, not only the cited text.
- **Which numbers are noisy.** Retrieval is deterministic: running `eval_retrieval.py` twice gives the same numbers, so "single run" is not a source of noise there. It is for Gemini answers (measured in Stage 2.4).
- **Blind-set size sets the error bar.** With about 40 Labour blind questions, one question is about 2.5 points of recall. Blind 0.88 vs dev 0.96 is a real gap, but "8 points" is not a precise number.
- **Looking at blind failures uses them up.** Once I design a fix after reading blind failures, that blind score is no longer clean. That is why the Labour blind set is split: Half A for the MRV README, Half B untouched until the final run.

**Interview version:**
My development numbers are optimistic because I tuned on those questions and wrote them while reading the law, so I keep a blind set written by other people and only report final numbers from it.
I also learned to separate faithfulness from correctness: an answer can quote the law accurately and still apply the wrong rule.

---

## Step 9: Shared modules, tests and a regression check (Stage 1, 15 Dec 2026)

**What we did:** moved every part of the pipeline into one module each, and made the scripts thin runners on top:

| Module | Job |
|---|---|
| `config.py` | paths, model names, k values (the reranker is named here only) |
| `corpus.py` | load pieces, sections, vectors, golden set |
| `retrieval.py` | fast search, reranker, `rrf_fuse`, and `Retriever.search(question, mode)` for modes pieces / dense / rerank / rrf |
| `prompting.py` | the rules text and the two prompt builders |
| `llm.py` | Gemini call with backoff on 503, a response cache, token and time counts |
| `metrics.py` | recall, reciprocal rank, refusal check, cited sections |
| `pipeline.py` | `answer_question` = retrieve → prompt → LLM, with a dry-run mode |

`eval_retrieval.py`, `eval_answers.py` and `answer.py` now all call these modules. Old exploration scripts moved to `src/scratch/`. 32 pytest tests use toy data and fake models, so they never download a model or call Gemini.

**Why:** the RRF logic was written twice (once in each eval script), and the two scripts used different rerankers by default. That kind of drift caused the Step 3 bug. With one copy, the eval and the app cannot disagree.

**How we checked that nothing changed (regression):** before touching the code, I saved the old script's per-question rankings for all three retrieval modes. Then I compared:

| Check | Result |
|---|---|
| Retrieval rankings, fast search / rerank / RRF (top 10 and full ranking, 100 questions each) | 100 / 100 identical in every mode |
| Retrieval printed output, fast search | identical line for line |
| Saved Gemini runs, dry run (sections sent + prompt length per question) | rrf 100/100, unique 100/100, whole 60/60, pieces top10 60/60, pieces top5 60/60, gemini-3.5-flash 20/20 |
| Scores recomputed from saved answers | equal to the tables above (rrf 0.960 / 2 wrong refusals / 25 of 25) |
| `answer.py` rows 15 and 41 | same 10 sections and prompt lengths as the eval |

**Problems:**
- The regression showed that the log's average prompt lengths were cut off, not rounded (2,210.64 written as 2,210). Fixed in Step 8 above. Every per-question count was identical, so no code change caused it.
- `eval_retrieval.py rrf` without a model name used to run MiniLM. It now runs bge-reranker-base (from `config.py`), the one every logged result used. An old command without a model name now gives a different, correct number.
- Not yet checked: a real Gemini call through the new `llm.py`. Everything was tested with a fake client.

**Design choices:**
- The cache key is (model, temperature, rules, prompt): everything that can change the answer. Changing the rules is a new experiment, so it must not reuse old answers. Temperature was missing at first; I caught it at the checkpoint, before the temperature=0 experiment in Stage 2.4 could silently reuse default-temperature answers. The cache is on by default; the noise floor run (Stage 2.4) must turn it off.
- Run metadata (git commit, uncommitted changes in code/data/golden set, model, temperature, mode, k, embedding model, reranker, date) is saved with every answer, not once per file, because a resumed run can be on a newer commit. Temperature, reranker and embedding model were added at the checkpoint: the commit already fixes them, but writing them out makes each answer readable on its own.
- The heavy libraries are imported inside the model-loading functions, so the tests run in about a second.

**Interview version:**
I refactored the pipeline into small shared modules so the evaluation and the app run exactly the same code, and proved the refactor changed nothing by comparing all 100 per-question rankings and prompts before and after.
The tests use fake models and a fake LLM client, so they run in a second and never touch the network.

---

## Step 10: Citation regex (Stage 2.1, 15 Dec 2026)

**What we did:** collected every citation form in all six saved answer files, wrote tests from those real strings first, then rewrote `cited_sections` in `metrics.py`. It now reads lists after "Section"/"Sections" ("Sections 40, 41, and 45", "Section 131 and 134", "[Section 52(6), Section 53(6)]") and ignores sub-section numbers ("[Section 141 (2) and (3)]" gives only 141).

**What the saved answers showed:** Gemini nearly always cites one section per bracket (`[Section 31]`, `[Section 19(4)]`). Only two answers out of about 400 used a list, and both were refusals naming the "nearest sections".

**Prediction (written before re-scoring):** no score changes.

**Result (re-scored for free, no Gemini):**

| File | Answerable | Cited, old regex | Cited, new regex | Answers whose cited set changed |
|---|---|---|---|---|
| top10 (pieces) | 48 | 0.938 | 0.938 | none |
| top10 whole | 48 | 0.958 | 0.958 | none |
| top10 unique | 75 | 0.947 | 0.947 | none |
| top10 rrf | 75 | 0.960 | 0.960 | 83 (+134), 93 (+41, 43, 44, 45) |
| top5 (pieces) | 48 | 0.833 | 0.833 | none |
| gemini-3.5-flash top5 | 19 | 0.895 | 0.895 | none |

**What it means:** the old regex was not hurting our numbers so far. The fix protects future runs, for example the agent in Stage 4, which may cite more sections at once.

**Problem found on the way:** a refusal's "nearest sections" line is now read in full. If it ever names the gold section, a refusal would earn "cited" credit. This happens 0 times today. Possible fix: treat a refusal as citing nothing. That changes the metric's definition, so it is a decision for the Stage 2 checkpoint.

**Interview version:**
Before fixing the citation parser, I collected every real citation format from 400 saved answers and wrote tests from them, including a trap where sub-section numbers look like section numbers.
I predicted the fix would change no current scores and confirmed it by re-scoring the saved answers for free.

---

## Step 11: Latency, tokens, cost and a scoreboard (Stage 2.2–2.3, 15 Dec 2026)

**What we did:**
- The fast search, the reranker and Gemini are now timed separately for every question, with p50 and p95. p50 is the typical question; p95 is a slow one (only 5 in 100 are slower).
- Every answer saves its input, output and **thinking** tokens. Google bills thinking tokens as output, so leaving them out would under-count the cost.
- Cost per 1,000 questions uses the published paid price for `gemini-3.1-flash-lite` (standard tier): $0.25 per 1M input tokens, $1.50 per 1M output tokens (Gemini API pricing page, checked 15 Dec 2026). We use the free tier, so this is what the same traffic *would* cost.
- `src/compare.py A B`: one standard table, plus every question whose outcome flipped and how many answer texts changed at all. Scoring moved into `metrics.py`, so `eval_answers.py` and `compare.py` cannot score differently (both checked: output identical on all saved files).
- `eval_answers.py` options: `cache=off`, `temperature=0`, `tag=name` (writes to a separate file, so a re-run does not just "resume" the finished one).

**Worked example (cost):** the smoke test used 1,823 input and 44 output tokens.
One question: 1,823 × $0.25 / 1M + 44 × $1.50 / 1M = $0.000456 + $0.000066 = $0.000522. So 1,000 questions ≈ **$0.52**. Real numbers come from the 100-question rerun.

**Retrieval latency (100 questions, this Mac, models on the Apple GPU, measured with nothing else running):**

| Part | p50 | p95 |
|---|---|---|
| Fast search (embed question + dot product with 547 vectors) | 0.016 s | 0.019 s |
| Reranker (bge-reranker-base on 50 pieces) | 3.57 s | 4.80 s |

**What it showed:** the reranker is about 99% of retrieval time. It reads 50 (question, piece) pairs of up to 512 tokens each through a 278M-parameter model, while the fast search is one small embedding and a matrix product. A first run while other jobs shared the machine gave a similar 3.6 s, so this is not noise.

**Problem:** the RRF gain (one question net, MRR 0.70 → 0.77) costs about 3.5 s per question. Whether that is worth it depends on the Gemini time (measured in 2.4) and on what users accept.

**Not fixed yet, on purpose:** fewer candidates (50 → 20), a shorter input limit, or a smaller reranker would each be a separate experiment with before/after recall, run later.

**Interview version:**
I timed each stage separately and found the cross-encoder reranker took about 3.5 seconds per query, almost all of retrieval time, versus 16 ms for the embedding search.
That turned "add a reranker" from a free accuracy win into a measured trade-off between one extra correct answer per hundred and latency.

---

## Step 12: Faithfulness hand labels and labeller agreement (Stage 2.5–2.6, 17 Dec 2026)

**What we did:**
- `src/label_faithfulness.py` shows each answer next to the question, the reference answer and the full text of the cited and gold sections. The labeller picks one of 7 rubric labels and writes a short note.
- Sample of 25 answers from the `rrf` baseline: 7 past failures (8, 15, 37, 75, 83, 86, 94) plus a seeded random sample of 10 single, 3 multi and 5 not_in_act. The seed keeps the sample the same every time.
- Two people labelled the same 25 answers separately, then `label_faithfulness.py agree` compared them.

**Why:** "cited" and "in pile" only check section numbers. Row 94 scored full marks while giving a misleading answer. A faithfulness label checks what the answer actually *says*.

**Final labels (`eval/faithfulness_labels_ayush.csv`):**

| Label | Count | Rows |
|---|---|---|
| Correct & supported | 12 | 15, 75, 96, 47, 78, 67, 71, 89, 42, 70, 87, 50 |
| Partly correct | 5 | 3, 37, 39, 48, 86 |
| Faithful but wrong | 1 | 94 |
| Unsupported claim / Wrong | 0 | – |
| Correct refusal | 5 | 56, 91, 84, 68, 88 |
| Wrong refusal | 2 | 8, 83 |

| Metric | Value |
|---|---|
| Faithfulness (Correct & supported among answered) | **12 / 18 = 67%** |
| Harmful (Unsupported, Wrong, Faithful but wrong) | **1 / 25** (row 94) |
| not_in_act refused correctly | 5 / 5 |
| Agreement between labellers, exact label | 23 / 25 (20 / 22 on rows where the second labeller was fully blind) |
| Agreement on harmful vs not harmful | 25 / 25 |

**What the numbers mean:**
- Every "Partly correct" answer is true and cited, just incomplete. Only one answer in 25 could mislead someone (row 94), and both labellers caught it.
- 23 of 25 is good agreement for a 7-label rubric. In 2.7 the judge needs 22 of 25, so it only has to come close to how well two humans agree.

**Problem 1: the rubric was ambiguous.** Both disagreements (rows 3 and 37) asked the same thing: is an answer complete if it answers the question, or only if it covers everything in the reference answer? Row 37 asks about *careless* damage. The reference also gives dismissal for *intentional* damage (131(4)(e)). Row 3 opens with the exception ("may cause overtime if…") and never states the general rule that overtime cannot be forced (29(1)).
**Fix:** a written rule, now in the rubric and so also in the judge prompt: a missing part is judged **against the reference answer**. Rows 3 and 37 are Partly correct.

**Problem 2: one labeller was not consistent.** Row 86 was first labelled Correct & supported, although it misses the Office's 21-day limit and the receipt from the reference. Rows 39 and 48 have the same kind of gap and were labelled Partly correct. **Fix:** row 86 was relabelled Partly correct. A clear rule is what keeps one labeller consistent across 25 answers, not only two labellers with each other.

**Note: faithfulness is conservative.** Some reference answers include neighbouring rules the user did not directly ask about: intentional damage in row 37, the arson exception in row 39, who pays the premiums in row 48. Under the reference rule, leaving these out costs points. If completeness were judged against the question only, faithfulness would be 14 / 18 = 78% instead of 67%. We report the stricter number.

**Kept as a record:** the blind second labels (`eval/faithfulness_labels_second.csv`) were not changed after the comparison, so the 23 / 25 agreement stays checkable.

**Interview version:**
I hand-labelled 25 answers with a 7-label faithfulness rubric. A second labeller agreed on 23 of 25 labels and on every harmful vs safe call, and only one answer in 25 was misleading.
Both disagreements came from one unclear rule (complete against the question or against the reference?). I wrote the rule down, so the numbers are repeatable and the LLM judge uses the same standard.

---

## Step 13: Noise floor, the same baseline run twice (Stage 2.4, 17 Dec 2026)

**What we did:** re-ran the `rrf` baseline on all 100 questions with the cache off (`tag=rerun1`): same retrieval, same prompt, same model, same temperature. Then `compare.py` compared it with the original run.

**Why:** Gemini is not fully deterministic. Before we call any later change an improvement, we need to know how much the score moves when *nothing* changes. That amount is the noise floor.

**Plan rule (2.4):** if more than 2 outcomes flip, test `temperature=0` as its own experiment.

**Result:**

| Check | Value |
|---|---|
| Fresh Gemini calls (not from cache) | 100 / 100 |
| Retrieved sections identical | 100 / 100 |
| Outcomes flipped (pile, cited, refused) | **1 / 100** (row 94) |
| Answer text changed at all | 95 / 100 |
| Cited sections changed | 10 / 100 (8 are refusals naming different "nearest sections"; 1 is an extra citation in row 22; 1 is row 8) |
| In pile / cited | 0.96 / 0.96 in both runs |
| Wrongly refused | 2 (8, 83) → 3 (8, 83, 94) |
| No-answer refused | 25 / 25 in both runs |

**Decision:** 1 flip is within the rule (≤ 2), so no `temperature=0` experiment. The baseline stays the original `rrf` run. **Noise floor: about 1 question in 100.** A later change that moves only one question is not evidence of an improvement.

**Problem: the one flip is not a real refusal.** In run B, row 94 gives the same misleading 2(m) answer and *then* adds the refusal sentence. `is_refusal` only checks whether the sentence appears anywhere, so this mixed answer counts as "refused". This is the only such answer in either run. Possible fix: a separate "mixed" outcome (content plus a refusal). That changes a metric's definition, so it waits for the Stage 2 checkpoint. It is the same kind of issue as the "nearest sections" note in Step 10.

**What it means for faithfulness:** the 25 hand labels describe run A. Row 94 behaves differently from run to run, so a faithfulness % from a single run also carries about ±1 question of noise.

**Latency and cost (first full fresh run, this Mac, free tier):**

| Part | p50 | p95 |
|---|---|---|
| Retrieval (search + reranker) | 3.04 s | 5.53 s |
| Gemini | 3.06 s | 9.10 s |
| Whole question | 6.16 s | 11.76 s |

- Average tokens: 3,159 input, 58 output + thinking.
- Cost per 1,000 questions: 3,159 × $0.25 / 1M + 58 × $1.50 / 1M = $0.000790 + $0.000087 = $0.000877 per question, so **$0.88**. This is higher than the $0.52 estimate in Step 11, because that smoke-test prompt had only 1,823 input tokens. Input tokens are 90% of the cost.
- Retrieval and Gemini each take about half the typical time. The slow tail (p95) comes mostly from Gemini.

**Interview version:**
I ran the same baseline twice with nothing changed: 1 of 100 outcomes flipped even though 95 of 100 answer texts differed, so I treat a one-question change as noise.
The one flip turned out to be a scoring artifact: a misleading answer that also contained the refusal sentence, which my refusal check counted as a refusal.

---

## Step 14: LLM-as-judge against the hand labels (Stage 2.7, 17 Dec 2026)

**What we did:** `src/judge.py` gave Gemini (`gemini-3.1-flash-lite`, temperature 0) the same 25 answers, the same information a human labeller sees, and the same rubric text. It labelled each answer, and `label_faithfulness.py agree ayush judge` compared those labels with the hand labels. The hand labels were fixed before the judge ran and were not changed after seeing its labels.

**Plan rule (2.7):** if agreement ≥ 22 / 25, use the judge on all future runs and hand-check 10 answers per stage. If not, improve the judge prompt once.

**Result:**

| Check | Value |
|---|---|
| Exact same label as the hand labels | **22 / 25** (exactly at the threshold) |
| Same harmful / not harmful call | 25 / 25 |
| Faithfulness under the judge | 9 / 18 (hand labels: 12 / 18) |
| Harmful under the judge | 1 / 25 (row 94), same as the hand labels |

| Row | Hand label | Judge | Judge's reason, checked against the section and the reference |
|---|---|---|---|
| 50 | Correct & supported | Partly correct | Says the reference includes the 141(5) exception (keep working = resignation cancelled). **False**: the reference only has 141(2)–(3). |
| 78 | Correct & supported | Partly correct | Penalises the extra, off-topic 131(4)(a) line. The rubric's Partly correct is about a *missing* part, so this misapplies the rubric. |
| 67 | Correct & supported | Partly correct | Says transport "from" the workplace is missing. The reference does say "to and from", so under the Step 12 rule this is defensible. |

**What the disagreements show:** all three go the same way. The judge is **stricter** than the human, not kinder. That is the opposite of the "Gemini judging Gemini is too kind" worry. It never disagreed on whether an answer is harmful.

**Problem: the test leaked into the judge prompt.** The rubric names three of the 25 test rows as examples: row 94 ("2(m) instead of 66", in the rubric since Step 12's script) and rows 3 and 37 (added with the missing-parts rule in Step 12). The judge prompt has no row ids, but these examples describe those answers' content closely enough to recognise. The judge matched the hand label on all three. On the 22 rows not named in the rubric, agreement is **19 / 22 = 86%**, just below the 88% that 22 / 25 means.

**Decision:** open, to be made with Ayush, because the result sits exactly at the threshold and the measurement is contaminated. See Plan changes.

**Fixing the test (17 Dec, Ayush chose option A).** This is a fix to the *test*, not the plan's one allowed judge-prompt improvement. That improvement is still unused.
- In the rubric, the three test-row examples were replaced by general descriptions. Nothing else in the wording changed. "Faithful but wrong" now reads "it quotes a rule correctly, but a different, more specific section decides the case". The missing-parts example now reads "the reference also gives a related penalty or an exception that the question does not name, or the general rule behind the exception that is answered". Checked: the judge prompt no longer contains "row", "2(m)", "intentional" or "overtime".
- The contaminated result is kept as the record: **22 / 25 overall, 19 / 22 on rows not named in the rubric**, in `eval/faithfulness_labels_judge.csv` (not overwritten).
- `judge.py` has a new option `tag=clean`. The re-run writes `eval/faithfulness_labels_judge_clean.csv` instead of resuming (and so skipping everything in) the old file.
- **Rate limit:** the first judge run had no pause between calls and hit the free tier's 15 requests per minute. `judge.py` now waits 5 s after every fresh call, the same as `eval_answers.py`. In `llm.py` (shared by both scripts), a 429 that is the per-minute limit now waits 60 s once and tries again. A per-day 429, or a second 429 in a row, still stops at once, so there is no retry loop. No real 429 message is saved, so if the message does not name its limit, it is treated as per-minute: the worst case is one wasted minute before stopping. Tests were added for all three cases. Later the same day, the real per-minute 429 from the first judge run (quotaId `GenerateRequestsPerMinutePerProjectPerModel-FreeTier`, `retryDelay` 59s) was added as a test, word for word: it is classified as per-minute and retried once after 60 s. The per-day wording (`...PerDay...`) is still an assumption, not checked against a real message.

**Hand labels stay fixed.** Rows 50, 78 and 67 keep their hand labels. The judge is scored against the labels as they were made before it ran.

**Clean run (`tag=clean`, no test rows in the rubric):**

| Check | Leaked rubric | Clean rubric |
|---|---|---|
| Exact same label | 22 / 25 | 22 / 25 |
| Harmful / not harmful | 25 / 25 | 24 / 25 |
| Harmful answers caught | 1 / 1 | **0 / 1** |
| Disagreements | 50, 78, 67 | 94, 67, 50 |

- **Row 94** fell from Faithful but wrong to **Partly correct**. Its own reason says the answer "failed to identify the specific rule in Section 66 … the core of the user's question". So it saw the problem but chose the label for a *missing part*, not for a *wrong conclusion*. With the leaked example it had been told the answer.
- **Row 50:** the same invented claim as before, that the reference includes 141(5).
- **Row 3** matches the hand label for the wrong reason: it says 31(2) is missing "from the reference", and the reference does not mention 31(2). So the honest agreement is closer to 21 / 25.

**Decision (17 Dec, Ayush's proposal, agreed):**
1. **A new adoption rule:** the judge also has to label every hand-labelled harmful answer as harmful. The clean run fails it (0 / 1), so it is not adopted even though it reaches 22 / 25. Agreement on labels is not the job. Catching the misleading answer is.
2. **The plan's one prompt improvement, now used.** These are instructions for the judge only; the human rubric is unchanged, so the hand labels stay valid.
   - (A) Read the gold sections and check whether the rule the answer relies on decides the user's situation. If following the answer leads to a different conclusion, the label is 5 (or 4), never 2.
   - (B) Only call something missing if it is in the reference answer (aimed at rows 50 and 3).

   Checked: the new text has no test-row content. Re-run with `tag=v2`. If it fails either part of the rule, the judge is not used, and hand checks continue.
3. **A review flag that does not depend on the judge.** `metrics.needs_review` flags any answer that gives content but does not cite every gold section, or that answers a no-answer question. "Gives content" includes a **mixed** answer, which answers first and then adds the refusal sentence (`metrics.is_mixed`, row 94 in the rerun). `compare.py` and `eval_answers.py` print the list.

| Saved file | Flagged for a human |
|---|---|
| top10 `rrf` (baseline) | 94 |
| top10 `rrf` rerun1 | 94 (mixed) |
| top10 `unique` | 75, 86 (multi, one gold section not cited) |
| other four files | none |

**Limits, stated honestly:**
- With 1 harmful answer in 25, "caught 1 of 1" is weak evidence either way.
- The v2 instructions were written after reading these 25 answers. So v2's score on them is not an unseen test, and the per-stage spot checks of 10 are the real test.
- The flag cannot catch a wrong answer that cites the gold section. Old row 37 in the pieces run was exactly that, and the flag shows nothing there.

**v2 run (`tag=v2`, the one allowed prompt improvement):**

| Check | Leaked rubric | Clean rubric | **v2** |
|---|---|---|---|
| Exact same label | 22 / 25 | 22 / 25 | **24 / 25** |
| Harmful / not harmful | 25 / 25 | 24 / 25 | **25 / 25** |
| Harmful answers caught | 1 / 1 | 0 / 1 | **1 / 1** |
| Faithfulness (Correct & supported among answered) | 9 / 18 | 10 / 18 | 11 / 18 (hand labels: 12 / 18) |
| Disagreements | 50, 78, 67 | 94, 67, 50 | 67 |

- **Row 94** is now Faithful but wrong, for the right reason: "fails to apply the specific rule in Section 66 … leading to an incorrect conclusion about who the employer is". Check A worked.
- **Row 50** is now Correct & supported: the invented 141(5) claim is gone. Check B worked there.
- **Row 67** (the only disagreement): the judge says transport "from" the workplace is missing. The reference does say "to and from", so under our own missing-parts rule the judge's reading is defensible. The hand label stays as it was, because hand labels are never changed after seeing the judge.
- **Check leak:** the only digits in the judge rules are 1–7 (the label numbers). The only words shared with the 25 questions and reference answers are generic ("section", "things", "actually", "before"). No section number, topic or wording from the test answers.

**Decision: v2 adopted** (both conditions of the 2.7 rule are met). *Reversed in Step 16: v2 failed the first unseen spot check and is now used for triage only.* The adoption said that from now on:
1. The judge labels every answer in future runs.
2. Each stage, 10 judged answers are hand-checked as a spot check.
3. `needs_review` answers (content given but a gold section not cited, or a mixed answer) always go to a human, whatever the judge says.

The v2 prompt is frozen. Editing it makes a new judge that must be checked against the 25 hand labels again.

**Caveats (why 24 / 25 is not the final word):**
- **Only one harmful example.** "Caught 1 / 1" rests on row 94 alone. We do not know how often v2 misses other kinds of harmful answer (Wrong, Unsupported claim), because the sample has none.
- **The fix was designed after seeing the failure, on the same 25 answers.** Check A was written because the clean run missed row 94, and check B because of rows 50 and 3. So 24 / 25 is a development score, like accuracy on data you tuned on, not an unseen test. The per-stage spot checks are the first unseen test of v2.
- **Right label, wrong reason, in 2 of the 24 matches.** Row 3 still says 31(2) is "in the reference answer", and row 78 says the extra Section 131 line is "found in the reference answer". Neither is true. Check B did not remove all invented claims about the reference. **Trust the judge's labels, not its reasons.**
- The judge is stricter than the hand labels on completeness (11 vs 12 / 18), so a faithfulness % from the judge may come out a little low.

**Next (Stage 2 exit):** a judge mode for whole runs, faithfulness % in the `compare.py` scoreboard, and the baseline's faithfulness %. The baseline run is about 75 Gemini calls, so Ayush starts it.

**Interview version (final):**
I validated a Gemini judge against 25 hand labels. The first version agreed on 22 but missed the only misleading answer, so I required it to catch every harmful answer and added one check: does the cited rule actually decide the user's situation?
The improved judge agreed on 24 of 25 and caught the harmful one. Because I tuned it on those same 25, I treat that as a development score, spot-check 10 answers each stage, and always send uncited answers to a human.

**Interview version (after the clean run):**
After I removed test examples that had leaked into the judge prompt, my Gemini judge still agreed on 22 of 25 labels but missed the only misleading answer, so I added a second adoption rule: it must catch every harmful answer.
Independently of the judge, I flag every answer that does not cite the gold section, including answers that give advice and then refuse, for a human to read.

**First interview version (before the clean run):**
My Gemini judge matched my hand labels on 22 of 25 and on every harmful call, but it erred in the strict direction and once invented a claim about the reference answer.
I then found my rubric used three of the test answers as examples, so the honest number on unseen answers was 19 of 22, and I did not adopt the judge on a contaminated test.

---

## Step 15: The judge on a whole run, and a failure on unseen answers (Stage 2 exit, 17 Dec 2026)

**What we did:** `judge.py <run> all` judges every answer in a results file and saves to `faithfulness_labels_judge_v2_<run>.csv`. `compare.py` reads that file and prints faithfulness and harmful answers. We ran it on the `rrf` baseline: 100 answers, 75 new Gemini calls, with the 25 validation answers reused from the cache.

**Problem: a failure the validation could not show.** Ayush read the results and found the judge had labelled **7 of the 27 clean refusals** as answers: rows 10, 29, 34, 35, 44 and 60 as Correct & supported, and row 64 as Partly correct. All 7 are proper refusals: the refusal sentence first, then a "nearest section" pointer. All 7 are no-answer questions, and **none is in the 25-answer validation sample**. The judge's own reasons show it saw they were refusals ("correctly identifies that the Act does not specify…") and still chose label 1. The 7 refusals in the validation sample all had short pointers. These 7 describe the nearest section at more length, and the judge treated that description as an answer.

**Lesson:** the validation passed (24 / 25), but its refusals were easy ones. A judge is validated only for the kinds of answer its sample contains. This is the first failure found on unseen answers, so it is a real test result, not tuning.

**Fix (Ayush's proposal):** label refusals **by code**, not by the judge. The judge prompt stays frozen.
- A clean refusal has the refusal sentence in its first line (`metrics.is_mixed` is False). It is labelled Correct refusal on a no-answer question, and Wrong refusal when the question has a gold section. (`label_faithfulness.label_by_code`)
- A mixed answer (answers, then refuses) goes to a human, never to the judge, and is left out of the faithfulness count until a human labels it.
- Only real answers go to the judge. `judge.py ... all` no longer sends refusals or mixed answers, so future runs also cost fewer calls.
- `label_faithfulness.final_labels` combines the code labels and the judge labels. `compare.py` uses it, so there is one rule in one place.
- The raw judge file is kept exactly as the judge wrote it, as the record of the failure. The code labels are applied when scoring.

**Known gap:** code checks that the refusal sentence comes first. It does not check that the "nearest section" line after it is accurate (for example, row 44 summarises 131(4)(h)). A wrong pointer inside a refusal would not be caught.

**Re-scored from the saved labels (no new Gemini calls; checked with a fake model that fails if any call is attempted):**

| Baseline `rrf`, 100 questions | Judge alone | Judge + refusals by code |
|---|---|---|
| Correct & supported | 61 | **55** |
| Partly correct | 18 | **17** |
| Faithful but wrong (harmful) | 1 (94) | **1 (94)** |
| Correct refusal | 18 | **25** |
| Wrong refusal | 2 (8, 83) | **2 (8, 83)** |
| Faithfulness (Correct & supported among answered) | 61 / 80 | **55 / 73 = 75%** |

The 25 validation rows keep exactly their validated v2 labels (25 / 25).

**Reading the 75%:** *(Correction, Step 16: this is the judge's number, and the judge missed a Wrong answer in the spot check, so it is **not a result**. The headline comes from hand labels.)*
- *The judge says* all 17 "Partly correct" answers are true and cited, but miss something the reference answer gives (rows 1, 3, 20, 21, 24, 32, 37, 38, 39, 48, 66, 67, 77, 81, 82, 85, 86). The rule judges missing parts against the reference, and the judge was a little stricter than the hand labels on the sample (11 vs 12 of 18). So 75% is a conservative number.
- ~~**Harmful: 1 in 100** (row 94)~~. **Corrected:** the judge found 1 harmful answer (row 94). The spot check found another, **row 16 (Wrong)**, which the judge called Correct & supported. So the run has **at least 2** harmful answers, and the judge's count of 0 Wrong answers is false.
- Hand labels on the 25-answer sample gave 12 / 18 = 67%. That sample over-represents past failures, so the full-run number is higher.

**Still open for the Stage 2 exit:** the first spot check of 10 judged answers. It should include some real answers, not refusals, since refusals are now labelled by code.

**Interview version:**
On the full run, my validated LLM judge labelled 7 of 27 refusals as answers, a case its 25-answer validation never contained, so I moved refusals to a deterministic rule in code and kept the judge frozen for real answers.
~~Re-scored from saved labels at no cost, the baseline is 75% fully correct and supported, with 1 harmful answer in 100.~~ *(Withdrawn in Step 16: the judge's numbers are not a result; see Step 16 for the corrected interview version.)*

---

## Step 16: First unseen spot check: the judge fails (Stage 2 exit, 17 Dec 2026)

**What we did:** Ayush hand-labelled 10 real answers from the baseline run. `label_faithfulness.py spot` picked them at random (seed 20261217): no refusals, no mixed answers, none of the 25 validation answers. This is the first test of judge v2 on answers it was never tuned on. Then the hand labels were compared with the judge's labels.

**Result:**

| Check | Value |
|---|---|
| Exact same label | 8 / 10 |
| Harmful / not harmful | 9 / 10 |
| Harmful answers caught by the judge | **0 / 1** |

| Row | Hand | Judge | Checked against the section text |
|---|---|---|---|
| 16 | **Wrong** | Correct & supported | The question is about a company that sells chemicals. The answer says it must give the employer "a written report" that the material is safe, citing 72(2). But 72(2) is about "a person or organization that manufactures or installs any equipment", not chemical suppliers. That is a **false obligation**. The manual claim also goes past 72(1)(e), which only says the supplier must *prepare* a manual. Only the 72(4) safety data sheet claim is right. The judge's reason: "accurately reflects the requirements of Section 72". |
| 23 | Partly correct | Correct & supported | It gives the hospital rule and full pay from 143(2), but leaves out "until one year from the date of commencement of his or her treatment at home", which is in the reference answer. The judge's reason claims it covers the reference. |

**What it means:**
- **The judge missed a harmful answer it had never seen.** In validation it "caught 1 / 1", but that one (row 94) was the answer check A was written for. On unseen answers it caught 0 / 1. That is the same pattern as the refusals in Step 15: it passes the cases it was tuned on and fails new kinds.
- **Row 16 is a new kind of harmful answer.** It cites the right section (72), but applies one of its sub-sections to the wrong person. Check A ("does the rule decide the situation?") looks at sections, not sub-sections, so it passes.
- **The review flag misses row 16 too**, because it cites the gold section. This is the gap noted in Step 14 ("a wrong answer that cites the gold section"). Now there is a real example of it.
- **Correction:** Step 15 said the run had 1 harmful answer and 0 Wrong answers. Both were the judge's numbers, and both are false. Row 16 is Wrong, so there are at least 2 harmful answers. Step 15 is marked up with this correction.

**Decision (Ayush, 17 Dec):**
1. **The judge's faithfulness is not a headline number.** It is kept only for **triage**: to point a human at likely problems in future runs. `compare.py` now labels its rows "Judge triage … (not a result)".
2. **The baseline is hand-labelled in full.** The 45 real answers that are not in the 25 sample or the spot check get hand labels (`label_faithfulness.py rest ayush_rest`). Clean refusals keep their code labels. `label_faithfulness.py hand` prints the faithfulness from hand labels only, and says how many answers are still unlabelled.

**Hand labels so far (55 of 100: the 25 sample, the 10 spot-check answers, 20 other refusals labelled by code):** 20 of 28 answered are Correct & supported; harmful rows 16 and 94. Not final until the remaining 45 are labelled.

**Interview version:**
My LLM judge agreed with me on 24 of 25 answers I had tuned it on, but on 10 new answers it called a wrong answer correct. It said a chemical supplier must give an equipment-safety report the law only requires from equipment makers.
So I report faithfulness from hand labels, and I use the judge only to point me at answers to read first.
