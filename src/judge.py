# LLM-as-judge (Stage 2.7): Gemini labels the same 25 answers with the same rubric
# and the same information a human labeller sees. Then compare with the hand labels:
#   python src/label_faithfulness.py agree ayush judge
#
# Usage:
#   python src/judge.py <results name> all
#       Whole-run mode: judges every REAL answer in that results file (one Gemini call each,
#       cached, resumes where it stopped). Clean refusals are labelled by code instead
#       (label_faithfulness.label_by_code) and mixed answers go to a human, so neither is sent.
#       Writes faithfulness_labels_judge_v2_<run>.csv; compare.py combines it with the code
#       labels (final_labels) to print faithfulness and harmful answers for that run.
#   python src/judge.py [results name] [tag=name]   the 25-answer sample (validation)
#       tag=clean  writes to faithfulness_labels_judge_clean.csv, so a new run does not
#                  "resume" (skip) the answers an older run already labelled.
#   Pauses between fresh calls so the free tier's 15 requests per minute is not reached.
#
# Writes eval/faithfulness_labels_judge.csv (or _judge_<tag>.csv). The judge runs at temperature 0, so it
# gives the same label for the same input as far as Gemini allows.
# Bias risk: Gemini judging Gemini's own answers may be too kind. That is why it
# is only trusted if it agrees with the hand labels (22 of 25 or more) AND labels every
# hand-labelled harmful answer as harmful (plan, Stage 2.7).
#
# ADOPTED 17 Dec 2026: these rules (version "v2" = rubric + checks A and B below) agreed with
# the hand labels on 24 / 25 and caught 1 / 1 harmful answers. Do not edit JUDGE_RULES or the
# rubric without re-checking against the 25 hand labels (a new tag) and logging it: an edited
# judge is a new, unvalidated judge.

import json
import os
import re
import sys
import time

import config
import corpus
import llm
import metrics
import label_faithfulness as labelling

JUDGE_TEMPERATURE = 0.0
JUDGE_VERSION = "v2"   # the adopted, validated rules (see the note above)

JUDGE_RULES = """You check answers from a legal question-answering system about the Labour Act of Nepal.
You get: the user's question, a reference answer written by a careful human, the system's answer,
and the full text of the sections the answer cites and of the correct (gold) sections.
Give exactly one label from this rubric.

""" + labelling.RUBRIC + """

BEFORE YOU CHOOSE A LABEL, CHECK THESE TWO THINGS:
A. Does the rule the answer relies on actually decide the user's situation? Read the GOLD sections.
   If a gold section has a rule that decides this situation, and the answer relies on a different
   rule instead, then a user who follows the answer reaches a different conclusion from the one
   the gold rule gives. That is label 5 (or 4 if the answer also misstates its own rule), never 2.
   Use label 2 only when everything the answer says still leads the user to the right conclusion.
B. Before you say something is missing, find it in the REFERENCE ANSWER text. A rule that is only
   in a section, and not in the reference answer, does not make the answer "Partly correct".

Reply in exactly this format, nothing else:
LABEL: <one number 1-7>
REASON: <one sentence>
"""


def judge_prompt(row, item, section_by_number):
    text = "QUESTION:\n" + row["question"] + "\n\n"
    text = text + "QUESTION TYPE: " + row["type"] + "\n\n"
    if row["reference_answer"].strip() != "":
        text = text + "REFERENCE ANSWER:\n" + row["reference_answer"] + "\n\n"
    text = text + "THE SYSTEM'S ANSWER:\n" + item["answer"] + "\n\n"
    text = text + "SECTIONS:\n\n"
    for number, roles in labelling.sections_to_show(row, item, section_by_number):
        section = section_by_number[number]
        text = text + "[Section " + number + ": " + section["section_title"] + " | " + ", ".join(roles) + "]\n"
        text = text + section["text"] + "\n\n"
    return text


def whole_run_labeller(results_name):
    # Labels file name for a whole run, e.g. answers_gemini-3.1-flash-lite_top10_rrf
    # -> faithfulness_labels_judge_v2_gemini-3.1-flash-lite_top10_rrf.csv
    short_name = os.path.basename(results_name)
    if short_name.endswith(".json"):
        short_name = short_name[:-len(".json")]
    if short_name.startswith("answers_"):
        short_name = short_name[len("answers_"):]
    return "judge_" + JUDGE_VERSION + "_" + short_name


def parse_label(reply_text):
    # Returns (label name or None, reason)
    match = re.search(r"LABEL:\s*([1-7])", reply_text)
    reason = ""
    reason_match = re.search(r"REASON:\s*(.+)", reply_text)
    if reason_match is not None:
        reason = reason_match.group(1).strip()
    if match is None:
        return None, reply_text.strip()
    return labelling.LABELS[match.group(1)], reason


def main():
    results_name = labelling.BASELINE_NAME
    labeller = "judge"
    whole_run = False
    for argument in sys.argv[1:]:
        if argument == "all":
            whole_run = True
        elif argument.startswith("tag="):
            labeller = "judge_" + argument[len("tag="):]
        else:
            results_name = argument
    if whole_run:
        labeller = whole_run_labeller(results_name)
    questions = corpus.load_golden_set()
    row_by_id = {}
    for row in questions:
        row_by_id[row["id"]] = row
    with open(os.path.join(config.EVAL_DIR, results_name + ".json"), "r", encoding="utf-8") as f:
        results = json.load(f)
    section_by_number = corpus.section_lookup(corpus.load_sections())
    judge_llm = llm.GeminiLLM(config.LLM_MODEL_NAME, temperature=JUDGE_TEMPERATURE)

    if whole_run:
        # every answer in the file, in golden-set order
        order = []
        for row in questions:
            if row["id"] in results:
                order.append(row["id"])
    else:
        order = labelling.sample_ids(questions)
    labels = labelling.load_labels(labeller)
    print("Judge:", config.LLM_MODEL_NAME, "| temperature", JUDGE_TEMPERATURE,
          "| file:", os.path.basename(labelling.labels_path(labeller)), "| done:", len(labels), "of", len(order))

    for qid in order:
        if qid in labels:
            continue
        if whole_run:
            if labelling.label_by_code(results[qid]) is not None:
                continue   # clean refusal: labelled by code when scoring
            if metrics.is_mixed(results[qid]["answer"]):
                print("   question", qid, ": answers and then refuses; for a human, not the judge")
                continue
        prompt = judge_prompt(row_by_id[qid], results[qid], section_by_number)
        try:
            reply = judge_llm.ask(prompt, JUDGE_RULES)
        except Exception as error:
            print("")
            print("Stopped at question", qid, "because the LLM call failed:")
            print(error)
            print("Run the same command again later, and it will continue from here.")
            break
        if not reply["from_cache"]:
            time.sleep(config.PAUSE_BETWEEN_QUESTIONS_SECONDS)   # stay under 15 requests per minute
        label, reason = parse_label(reply["text"])
        if label is None:
            print("   question", qid, ": could not read a label from the reply; not saved")
            print("   reply:", reason[:200])
            continue
        labels[qid] = {"id": qid, "type": row_by_id[qid]["type"], "label": label, "note": reason}
        labelling.save_labels(labeller, labels, order)
        print("judged question", qid, "->", label)

    print("")
    if whole_run:
        final, for_human, not_judged = labelling.final_labels(results, labels, order)
        by_code = 0
        for qid in order:
            if labelling.label_by_code(results[qid]) is not None:
                by_code = by_code + 1
        print("Refusals labelled by code:", by_code, "| for a human:", for_human,
              "| real answers judged:", len(order) - by_code - len(for_human) - len(not_judged),
              "| not judged yet:", len(not_judged))
        if len(not_judged) == 0:
            labelling.print_label_summary(final)
        return
    print("Saved", len(labels), "of", len(order), "judge labels")
    if len(labels) == len(order):
        labelling.print_label_summary(labels)



if __name__ == "__main__":
    main()
