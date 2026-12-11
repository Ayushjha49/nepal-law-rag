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
