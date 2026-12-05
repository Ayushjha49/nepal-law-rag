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
