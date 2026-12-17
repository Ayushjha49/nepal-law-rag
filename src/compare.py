# Scoreboard: compare two saved answer files on the questions they both have.
# Prints one standard table and every question whose outcome flipped. Free (no Gemini).
#
# Usage:
#   python src/compare.py <file A> <file B>
#   A file can be a path or just a name, e.g. answers_gemini-3.1-flash-lite_top10_rrf
#
# Use it for every experiment (A = baseline, B = the change), and for the noise
# floor (A and B = the same settings run twice).

import json
import os
import sys

import config
import corpus
import judge
import label_faithfulness as labelling
import metrics


def find_file(name):
    candidates = [name, os.path.join(config.EVAL_DIR, name), os.path.join(config.EVAL_DIR, name + ".json")]
    for path in candidates:
        if os.path.exists(path):
            return path
    print("Cannot find results file:", name)
    sys.exit()


def outcome_text(score):
    if score["type"] == "not_in_act":
        if score["refused"]:
            return "refused (right)"
        return "ANSWERED (should refuse)"
    text = "pile " + str(round(score["pile"], 2)) + ", cited " + str(round(score["cited"], 2))
    if score["refused"]:
        text = text + ", REFUSED"
    return text


def number_text(value, digits=3):
    if value is None:
        return "-"
    if digits == 0:
        return str(round(value))
    return str(round(value, digits))


if len(sys.argv) < 3:
    print("Usage: python src/compare.py <file A> <file B>")
    sys.exit()

path_a = find_file(sys.argv[1])
path_b = find_file(sys.argv[2])
with open(path_a, "r", encoding="utf-8") as f:
    results_a = json.load(f)
with open(path_b, "r", encoding="utf-8") as f:
    results_b = json.load(f)

# Only questions both files have, in golden-set order, so the comparison is fair
common = []
for row in corpus.load_golden_set():
    if row["id"] in results_a and row["id"] in results_b:
        common.append(row["id"])

print("A:", os.path.basename(path_a), "(" + str(len(results_a)) + " answers)")
print("B:", os.path.basename(path_b), "(" + str(len(results_b)) + " answers)")
print("Compared on", len(common), "questions that both files have")
print("")

scores_a = []
scores_b = []
for qid in common:
    scores_a.append((qid, metrics.score_answer(results_a[qid])))
    scores_b.append((qid, metrics.score_answer(results_b[qid])))
summary_a = metrics.summarize_scores(scores_a)
summary_b = metrics.summarize_scores(scores_b)

# ---------- The standard table ----------
rows = []
rows.append(("Answerable questions", str(summary_a["answerable"]), str(summary_b["answerable"])))
rows.append(("Right section in pile", number_text(summary_a["in_pile"]), number_text(summary_b["in_pile"])))
rows.append(("Right section cited", number_text(summary_a["cited"]), number_text(summary_b["cited"])))
rows.append(("Wrongly refused", str(len(summary_a["wrong_refusals"])) + " " + str(summary_a["wrong_refusals"]),
             str(len(summary_b["wrong_refusals"])) + " " + str(summary_b["wrong_refusals"])))
rows.append(("No-answer refused", str(summary_a["no_answer_refused"]) + " of " + str(summary_a["no_answer_total"]),
             str(summary_b["no_answer_refused"]) + " of " + str(summary_b["no_answer_total"])))

words_a = []
words_b = []
for qid in common:
    if "prompt_words" in results_a[qid]:
        words_a.append(results_a[qid]["prompt_words"])
    if "prompt_words" in results_b[qid]:
        words_b.append(results_b[qid]["prompt_words"])
average_words_a = None
average_words_b = None
if len(words_a) > 0:
    average_words_a = metrics.average(words_a)
if len(words_b) > 0:
    average_words_b = metrics.average(words_b)
# Faithfulness from the adopted judge, if that run has been judged in full (judge.py <run> all)
faithfulness_text = {}
harmful_text = {}
judge_notes = []
for label, path in [("A", path_a), ("B", path_b)]:
    labeller = judge.whole_run_labeller(path)
    judged = labelling.load_labels(labeller)
    results = results_a
    if label == "B":
        results = results_b
    final, for_human, not_judged = labelling.final_labels(results, judged, common)
    if len(not_judged) == 0 and len(common) > 0:
        summary = labelling.label_summary(final)
        percent = 0.0
        if summary["answered"] > 0:
            percent = 100 * summary["correct"] / summary["answered"]
        faithfulness_text[label] = (str(summary["correct"]) + " of " + str(summary["answered"]) +
                                    " (" + str(round(percent)) + "%)")
        harmful_text[label] = str(len(summary["harmful_ids"])) + " " + str(summary["harmful_ids"])
        if len(for_human) > 0:
            judge_notes.append(label + ": " + str(len(for_human)) + " mixed answers left out, for a human: " + str(for_human))
    else:
        faithfulness_text[label] = "-"
        harmful_text[label] = "-"
        judge_notes.append(label + ": " + str(len(not_judged)) + " real answers not judged yet" +
                           "; run: python src/judge.py " + os.path.basename(path)[:-len(".json")] + " all")
# Triage only: the judge failed the Stage 2 spot check (missed a Wrong answer, row 16).
# The headline faithfulness comes from hand labels: python src/label_faithfulness.py hand
rows.append(("Judge triage: correct & supported (not a result)", faithfulness_text["A"], faithfulness_text["B"]))
rows.append(("Judge triage: harmful (misses some)", harmful_text["A"], harmful_text["B"]))

rows.append(("Average prompt words", number_text(average_words_a, 0), number_text(average_words_b, 0)))

# Latency, tokens and cost: only answers that really called Gemini
usage = {}
model_of = {}
for label, results in [("A", results_a), ("B", results_b)]:
    timed = []
    model_of[label] = None
    for qid in common:
        if results[qid].get("from_cache") is False:
            timed.append(results[qid])
            model_of[label] = results[qid]["run"]["model"]
    usage[label] = None
    if len(timed) > 0:
        usage[label] = metrics.latency_and_tokens(timed)


def usage_value(label, what):
    one = usage[label]
    if one is None:
        return "-"
    if what == "total p50":
        return number_text(one["seconds"]["total"]["p50"], 2)
    if what == "total p95":
        return number_text(one["seconds"]["total"]["p95"], 2)
    if what == "input tokens":
        return number_text(metrics.average(one["input_tokens"]), 0)
    if what == "output tokens":
        return number_text(metrics.average(one["output_tokens"]) + metrics.average(one["thinking_tokens"]), 0)
    if what == "cost":
        model = model_of[label]
        if model not in config.PRICE_PER_MILLION:
            return "-"
        cost = metrics.cost_per_thousand_queries(one["input_tokens"], one["output_tokens"],
                                                 one["thinking_tokens"], config.PRICE_PER_MILLION[model])
        return "$" + number_text(cost, 3)
    return "-"


rows.append(("Seconds per question, p50", usage_value("A", "total p50"), usage_value("B", "total p50")))
rows.append(("Seconds per question, p95", usage_value("A", "total p95"), usage_value("B", "total p95")))
rows.append(("Input tokens (average)", usage_value("A", "input tokens"), usage_value("B", "input tokens")))
rows.append(("Output + thinking tokens", usage_value("A", "output tokens"), usage_value("B", "output tokens")))
rows.append(("Cost per 1,000 questions", usage_value("A", "cost"), usage_value("B", "cost")))

print("| Metric | A | B |")
print("|---|---|---|")
for label, value_a, value_b in rows:
    print("| " + label + " | " + value_a + " | " + value_b + " |")

for note in judge_notes:
    print("Faithfulness note, " + note)

# ---------- Flipped questions ----------
print("")
flipped = []
text_changed = 0
for i in range(len(common)):
    qid = common[i]
    score_a = scores_a[i][1]
    score_b = scores_b[i][1]
    if results_a[qid]["answer"] != results_b[qid]["answer"]:
        text_changed = text_changed + 1
    if outcome_text(score_a) != outcome_text(score_b):
        flipped.append((qid, score_a, score_b))

print("Questions whose outcome flipped:", len(flipped), "of", len(common))
for qid, score_a, score_b in flipped:
    print("   " + qid.ljust(4), score_a["type"].ljust(10), "|", outcome_text(score_a), "->", outcome_text(score_b))
print("Answers whose text changed at all:", text_changed, "of", len(common))

# ---------- For a human to check ----------
# Answers that give content without citing every gold section (or answer a no-answer
# question). The scores cannot tell whether these are right; a person must read them.
for label, results in [("A", results_a), ("B", results_b)]:
    flagged = []
    for qid in common:
        if metrics.needs_review(results[qid]):
            note = qid
            if metrics.is_mixed(results[qid]["answer"]):
                note = qid + " (mixed: answers, then refuses)"
            flagged.append(note)
    print("Check by hand,", label + ":", len(flagged), flagged)
