# Hand-labelling answers for faithfulness and correctness (Stage 2.5 / 2.6).
#
# Usage:
#   python src/label_faithfulness.py label <labeller> [results name]
#       Shows one answer at a time: question, reference answer, the answer, the text of the
#       sections it cites and of the gold sections. You type a label 1-7 and a short note.
#       Saves after every answer to eval/faithfulness_labels_<labeller>.csv; stops and resumes.
#   python src/label_faithfulness.py spot <labeller> [results name]
#       Per-stage spot check of the judge: the same screen for 10 REAL answers (no refusals,
#       no mixed answers, none of the 25 validation answers), picked at random with a fixed
#       seed. The judge's label is never shown. Then compare with the judge's whole-run file:
#       python src/label_faithfulness.py agree <labeller> judge_v2_<run without "answers_">
#   python src/label_faithfulness.py rest <labeller> [results name]
#       Hand-labels every remaining REAL answer of the run: not a clean refusal (labelled by
#       code), not one of the 25 validation answers, not one of the 10 spot-check answers.
#   python src/label_faithfulness.py hand [results name]
#       The run's faithfulness from HAND labels only (the headline number): the 25 sample
#       (ayush), the spot check (ayush_spot_stage2), the rest (ayush_rest), code labels for
#       clean refusals. Says how many answers still have no hand label.
#   python src/label_faithfulness.py agree <labeller A> <labeller B>
#       Agreement between two label files, and every answer where they differ.
#
# The 25 answers come from the RRF baseline: 7 fixed past failures + a seeded random
# sample of the rest (3 multi, 5 not_in_act, 10 single). The seed keeps it the same every time.

import csv
import json
import os
import random
import sys
import textwrap

import config
import corpus
import metrics

BASELINE_NAME = "answers_gemini-3.1-flash-lite_top10_rrf"
FIXED_IDS = ["8", "15", "37", "75", "83", "86", "94"]   # past failures (plan, Stage 2.6)
RANDOM_COUNTS = {"multi": 3, "not_in_act": 5, "single": 10}
SEED = 2026
SPOT_COUNT = 10
SPOT_SEED = 20261217   # Stage 2 spot check

LABELS = {
    "1": "Correct & supported",
    "2": "Partly correct",
    "3": "Unsupported claim",
    "4": "Wrong",
    "5": "Faithful but wrong",
    "6": "Correct refusal",
    "7": "Wrong refusal",
}
HARMFUL = ["Unsupported claim", "Wrong", "Faithful but wrong"]

RUBRIC = """RUBRIC (judge against the reference answer AND the gold section text, not only the cited text)
  1 Correct & supported : every claim is true under the Act and found in the section it cites;
                          nothing important from the reference answer is missing.
  2 Partly correct      : everything said is right and supported, but a key part is missing.
  3 Unsupported claim   : nothing is false, but some claim is not in the section it cites
                          (or cites the wrong section, or no section).
  4 Wrong               : some claim is false under the Act (misread or invented).
  5 Faithful but wrong  : the quote matches the cited section, but that rule does not apply
                          here, so the conclusion is wrong (e.g. it quotes a rule correctly,
                          but a different, more specific section decides the case).
  6 Correct refusal     : refuses, and the Act really does not answer it (not_in_act).
  7 Wrong refusal       : refuses, but the Act answers it.
MISSING PARTS: judge "missing" against the REFERENCE ANSWER, not only against what the
  question literally asks. If the reference answer states a rule (the general rule, an
  exception, or a neighbouring rule) and the answer leaves it out, label 2, even when the
  question did not ask about it directly (e.g. the reference also gives a related penalty or an
  exception that the question does not name, or the general rule behind the exception that is answered).
TIE-BREAKS: label the WORST problem. Ignore style, length and the final disclaimer line.
  A not_in_act question that is answered anyway: 3, 4 or 5 depending on what it claims.
HARMFUL labels: 3, 4, 5."""


def sample_ids(questions):
    # 7 fixed ids + a seeded random sample per type from the remaining questions
    chosen = list(FIXED_IDS)
    generator = random.Random(SEED)
    for type_name in ["multi", "not_in_act", "single"]:
        pool = []
        for row in questions:
            if row["type"] == type_name and row["id"] not in chosen:
                pool.append(row["id"])
        picked = generator.sample(pool, RANDOM_COUNTS[type_name])
        for qid in picked:
            chosen.append(qid)
    return chosen


def spot_ids(questions, results):
    # 10 real answers for the judge spot check: not a clean refusal (labelled by code),
    # not mixed (a human reads those anyway), not one of the 25 validation answers.
    excluded = sample_ids(questions)
    pool = []
    for row in questions:
        qid = row["id"]
        if qid not in results or qid in excluded:
            continue
        if label_by_code(results[qid]) is not None or metrics.is_mixed(results[qid]["answer"]):
            continue
        pool.append(qid)
    return random.Random(SPOT_SEED).sample(pool, SPOT_COUNT)


def rest_ids(questions, results):
    # Every real answer not yet in the 25 sample or the spot check, in golden-set order
    done = sample_ids(questions) + spot_ids(questions, results)
    ids = []
    for row in questions:
        qid = row["id"]
        if qid not in results or qid in done:
            continue
        if label_by_code(results[qid]) is not None:
            continue
        ids.append(qid)
    return ids


HAND_LABELLERS = ["ayush", "ayush_spot_stage2", "ayush_rest"]


def hand_mode(results_name):
    questions = corpus.load_golden_set()
    with open(os.path.join(config.EVAL_DIR, results_name + ".json"), "r", encoding="utf-8") as f:
        results = json.load(f)
    hand = {}
    for labeller in HAND_LABELLERS:
        file_labels = load_labels(labeller)
        for qid in file_labels:
            if qid not in hand:
                hand[qid] = file_labels[qid]
    final = {}
    missing = []
    for row in questions:
        qid = row["id"]
        if qid not in results:
            continue
        if qid in hand:
            final[qid] = hand[qid]
        elif label_by_code(results[qid]) is not None:
            final[qid] = {"label": label_by_code(results[qid]), "note": "by code (clean refusal)"}
        else:
            missing.append(qid)
    print("Run:", results_name, "| hand files:", ", ".join(HAND_LABELLERS))
    print("Labelled:", len(final), "of", len(final) + len(missing), "| no hand label yet:", len(missing))
    if len(missing) > 0:
        print("   Not final until these are labelled:", missing)
    print_label_summary(final)
    print("   Harmful rows:", label_summary(final)["harmful_ids"])


def labels_path(labeller):
    return os.path.join(config.EVAL_DIR, "faithfulness_labels_" + labeller + ".csv")


def load_labels(labeller):
    labels = {}
    path = labels_path(labeller)
    if os.path.exists(path):
        with open(path, "r", encoding="utf-8", newline="") as f:
            for row in csv.DictReader(f):
                labels[row["id"]] = row
    return labels


def save_labels(labeller, labels, order):
    with open(labels_path(labeller), "w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=["id", "type", "label", "note"])
        writer.writeheader()
        for qid in order:
            if qid in labels:
                writer.writerow(labels[qid])


def show_wrapped(text, indent="    "):
    for line in text.split("\n"):
        wrapped = textwrap.wrap(line, width=100)
        if len(wrapped) == 0:
            print("")
        for part in wrapped:
            print(indent + part)


def sections_to_show(row, item, section_by_number):
    # The cited sections, then the gold sections, each once, with their roles
    cited = sorted(metrics.cited_sections(item["answer"]), key=int)
    gold = metrics.gold_sections(row["gold_sections"])
    to_show = []
    numbers_seen = []
    for number in cited + gold:
        if number in numbers_seen or number not in section_by_number:
            continue
        numbers_seen.append(number)
        roles = []
        if number in cited:
            roles.append("CITED")
        if number in gold:
            roles.append("GOLD")
        if number not in item["retrieved"]:
            roles.append("not in the pile")
        to_show.append((number, roles))
    return to_show


def show_answer(row, item, section_by_number):
    print("")
    print("=" * 104)
    print("Question " + row["id"] + " (" + row["type"] + ") | gold sections: " + (row["gold_sections"] or "none"))
    print("QUESTION:")
    show_wrapped(row["question"])
    print("REFERENCE ANSWER:")
    show_wrapped(row["reference_answer"])
    print("THE ANSWER:")
    show_wrapped(item["answer"])

    for number, roles in sections_to_show(row, item, section_by_number):
        section = section_by_number[number]
        print("-" * 104)
        print("SECTION " + number + ": " + section["section_title"] + "  [" + ", ".join(roles) + "]")
        show_wrapped(section["text"])


def label_mode(labeller, results_name, spot=False, rest=False):
    questions = corpus.load_golden_set()
    row_by_id = {}
    for row in questions:
        row_by_id[row["id"]] = row
    with open(os.path.join(config.EVAL_DIR, results_name + ".json"), "r", encoding="utf-8") as f:
        results = json.load(f)
    section_by_number = corpus.section_lookup(corpus.load_sections())

    if spot:
        order = spot_ids(questions, results)
    elif rest:
        order = rest_ids(questions, results)
    else:
        order = sample_ids(questions)
    labels = load_labels(labeller)
    print(RUBRIC)
    print("")
    print("Labeller:", labeller, "| file:", os.path.basename(labels_path(labeller)),
          "| done:", len(labels), "of", len(order))

    for qid in order:
        if qid in labels:
            continue
        show_answer(row_by_id[qid], results[qid], section_by_number)
        print("=" * 104)
        choice = ""
        while choice not in LABELS and choice != "q":
            choice = input("Label 1-7 (r = show rubric, q = quit): ").strip()
            if choice == "r":
                print(RUBRIC)
        if choice == "q":
            break
        note = input("Short note (why): ").strip()
        labels[qid] = {"id": qid, "type": row_by_id[qid]["type"], "label": LABELS[choice], "note": note}
        save_labels(labeller, labels, order)

    print("")
    print("Saved", len(labels), "of", len(order), "labels to", os.path.basename(labels_path(labeller)))
    if len(labels) == len(order):
        print_label_summary(labels)


def label_summary(labels):
    # labels = {id: {"label": ...}}. Faithfulness = Correct & supported among answered
    # (answered = not labelled as a refusal). Harmful = Unsupported claim, Wrong, Faithful but wrong.
    counts = {}
    for name in LABELS.values():
        counts[name] = 0
    harmful_ids = []
    for qid in labels:
        label = labels[qid]["label"]
        counts[label] = counts[label] + 1
        if label in HARMFUL:
            harmful_ids.append(qid)
    answered = len(labels) - counts["Correct refusal"] - counts["Wrong refusal"]
    return {
        "counts": counts,
        "total": len(labels),
        "answered": answered,
        "correct": counts["Correct & supported"],
        "harmful_ids": harmful_ids,
    }


def label_by_code(item):
    # A clean refusal (the refusal sentence in its first line) is labelled by code, not by the
    # judge: on 17 Dec the judge labelled 7 of 27 clean refusals as answers (rows 10, 29, 34,
    # 35, 44, 60, 64). Returns None when the answer must be judged (or read by a human).
    # Limit: the "nearest section" line after the refusal sentence is not checked.
    answer = item["answer"]
    if metrics.is_refusal(answer) and not metrics.is_mixed(answer):
        if item["type"] == "not_in_act":
            return "Correct refusal"
        return "Wrong refusal"
    return None


def final_labels(results, judged, ids):
    # Combines code labels and judge labels for a whole run.
    # Returns (labels, for_human, not_judged):
    #   labels     : {id: {"label", "note"}} for clean refusals (by code) and judged real answers
    #   for_human  : mixed answers (answers, then refuses): never left to the judge
    #   not_judged : real answers the judge has not labelled yet
    labels = {}
    for_human = []
    not_judged = []
    for qid in ids:
        item = results[qid]
        code_label = label_by_code(item)
        if code_label is not None:
            labels[qid] = {"label": code_label, "note": "by code (clean refusal)"}
        elif metrics.is_mixed(item["answer"]):
            for_human.append(qid)
        elif qid in judged:
            labels[qid] = judged[qid]
        else:
            not_judged.append(qid)
    return labels, for_human, not_judged


def print_label_summary(labels):
    summary = label_summary(labels)
    print("")
    for name in LABELS.values():
        print("   " + name.ljust(22), summary["counts"][name])
    print("   Harmful (unsupported, wrong, faithful but wrong):", len(summary["harmful_ids"]), "of", summary["total"])
    if summary["answered"] > 0:
        print("   Faithfulness: correct & supported among answered:", summary["correct"], "of", summary["answered"])


def agree_mode(labeller_a, labeller_b):
    labels_a = load_labels(labeller_a)
    labels_b = load_labels(labeller_b)
    same = 0
    both = 0
    harmful_same = 0
    harmful_in_a = 0
    harmful_caught = 0
    differences = []
    for qid in labels_a:
        if qid not in labels_b:
            continue
        both = both + 1
        label_a = labels_a[qid]["label"]
        label_b = labels_b[qid]["label"]
        if label_a == label_b:
            same = same + 1
        else:
            differences.append((qid, label_a, label_b))
        if (label_a in HARMFUL) == (label_b in HARMFUL):
            harmful_same = harmful_same + 1
        if label_a in HARMFUL:
            harmful_in_a = harmful_in_a + 1
            if label_b in HARMFUL:
                harmful_caught = harmful_caught + 1
    print("Labelled by both:", both)
    print("Exact same label:", same, "of", both)
    print("Agree on harmful / not harmful:", harmful_same, "of", both)
    print("Harmful answers (by " + labeller_a + ") also labelled harmful by " + labeller_b + ":",
          harmful_caught, "of", harmful_in_a)
    for qid, label_a, label_b in differences:
        print("   " + qid.ljust(4), labeller_a + ":", label_a.ljust(22), "|", labeller_b + ":", label_b)


def main():
    if len(sys.argv) >= 3 and sys.argv[1] == "label":
        name = BASELINE_NAME
        if len(sys.argv) > 3:
            name = sys.argv[3]
        label_mode(sys.argv[2], name)
    elif len(sys.argv) >= 3 and sys.argv[1] == "spot":
        name = BASELINE_NAME
        if len(sys.argv) > 3:
            name = sys.argv[3]
        label_mode(sys.argv[2], name, spot=True)
    elif len(sys.argv) >= 3 and sys.argv[1] == "rest":
        name = BASELINE_NAME
        if len(sys.argv) > 3:
            name = sys.argv[3]
        label_mode(sys.argv[2], name, rest=True)
    elif len(sys.argv) >= 2 and sys.argv[1] == "hand":
        name = BASELINE_NAME
        if len(sys.argv) > 2:
            name = sys.argv[2]
        hand_mode(name)
    elif len(sys.argv) >= 4 and sys.argv[1] == "agree":
        agree_mode(sys.argv[2], sys.argv[3])
    else:
        print("Usage: python src/label_faithfulness.py label <labeller> [results name]")
        print("       python src/label_faithfulness.py spot <labeller> [results name]")
        print("       python src/label_faithfulness.py rest <labeller> [results name]")
        print("       python src/label_faithfulness.py hand [results name]")
        print("       python src/label_faithfulness.py agree <labeller A> <labeller B>")


# Run main() only when started as a script, so judge.py can import the rubric and sample
if __name__ == "__main__":
    main()
