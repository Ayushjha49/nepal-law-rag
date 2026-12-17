# End-to-end evaluation with Gemini.
#
# Usage:
#   python src/eval_answers.py <top_k> [model] [mode] [dry] [options]
#   mode: pieces (default) | whole | unique | rrf      (see pipeline.py)
#   dry : no Gemini calls. Rebuild every prompt, check that the retrieved
#         sections and prompt length equal the saved results file, then
#         score the saved answers.
#   options (any order, after the others):
#     cache=off       always call Gemini (needed to measure noise)
#     temperature=0   set Gemini's temperature (default: Gemini's own default)
#     tag=rerun1      save to a separate file: ..._<tag>.json
#
# Results go to eval/answers_<model>_top<k>[_mode][_tag].json. A stopped run
# continues where it stopped. On 503 it waits and retries (llm.py); on 429 it stops.

import datetime
import json
import os
import subprocess
import sys
import time

import config
import corpus
import metrics
import pipeline

# Split the command line into plain words and key=value options
words = []
options = {}
for argument in sys.argv[1:]:
    if "=" in argument:
        key, value = argument.split("=", 1)
        options[key] = value
    else:
        words.append(argument)

if len(words) < 1:
    print("Please give the number of sections, for example: python src/eval_answers.py 10 gemini-3.1-flash-lite rrf")
    sys.exit()

top_k = int(words[0])
llm_model_name = config.LLM_MODEL_NAME
if len(words) > 1:
    llm_model_name = words[1]
mode = "pieces"
if len(words) > 2 and words[2] in pipeline.ANSWER_MODES:
    mode = words[2]
dry_run = len(words) > 3 and words[3] == "dry"

use_cache = options.get("cache", "on") != "off"
temperature = None
if "temperature" in options:
    temperature = float(options["temperature"])
tag = options.get("tag", "")

results_name = "answers_" + llm_model_name + "_top" + str(top_k)
if mode != "pieces":
    results_name = results_name + "_" + mode
if tag != "":
    results_name = results_name + "_" + tag
results_path = os.path.join(config.EVAL_DIR, results_name + ".json")


def run_info():
    # Saved with every answer, so each result can be traced to the exact code and settings.
    # Saved per answer (not once per file) because a resumed run can be on a newer commit.
    commit = subprocess.run(["git", "rev-parse", "--short", "HEAD"], capture_output=True, text=True,
                            cwd=config.PROJECT_DIR).stdout.strip()
    # Uncommitted changes in code, data or the golden set mean the commit alone does not describe the run
    changes = subprocess.run(["git", "status", "--porcelain", "src", "data", config.GOLDEN_PATH],
                             capture_output=True, text=True, cwd=config.PROJECT_DIR).stdout.strip()
    temperature = None
    if system.llm is not None:
        temperature = system.llm.temperature
    reranker_name = None
    if system.retriever.reranker is not None:
        reranker_name = config.RERANKER_NAME
    return {
        "git_commit": commit,
        "uncommitted_changes": changes != "",
        "model": llm_model_name,
        "temperature": temperature,
        "mode": mode,
        "top_k": top_k,
        "embed_model": config.EMBED_MODEL_NAME,
        "reranker": reranker_name,
        "date": datetime.date.today().isoformat(),
    }


# ---------- Load everything ----------
system = pipeline.load_pipeline(mode, llm_model_name, dry_run=dry_run, use_cache=use_cache,
                                temperature=temperature)
questions = corpus.load_golden_set()

# Load answers saved by an earlier run, so we do not repeat them
results = {}
if os.path.exists(results_path):
    with open(results_path, "r", encoding="utf-8") as f:
        results = json.load(f)

# ---------- Dry run: check against the saved file, no Gemini ----------
if dry_run:
    print("DRY RUN | mode:", mode, "| top_k:", top_k, "| saved answers:", len(results), "in", results_name + ".json")
    same = 0
    checked = 0
    for row in questions:
        qid = row["id"]
        if qid not in results:
            continue
        checked = checked + 1
        output = system.answer_question(row["question"], mode, top_k, dry_run=True)
        saved = results[qid]
        problems = []
        if output["retrieved"] != saved["retrieved"]:
            problems.append("sections " + str(saved["retrieved"]) + " -> " + str(output["retrieved"]))
        if "prompt_words" in saved and output["prompt_words"] != saved["prompt_words"]:
            problems.append("prompt words " + str(saved["prompt_words"]) + " -> " + str(output["prompt_words"]))
        if saved["question"] != row["question"]:
            problems.append("question text changed in the golden set")
        if len(problems) == 0:
            same = same + 1
        else:
            print("DIFF", qid, "|", " | ".join(problems))
    print("Identical:", same, "of", checked)

# ---------- Run the questions ----------
this_run = run_info()
if not dry_run:
    print("Using top_k =", top_k, "| model:", llm_model_name, "| mode:", mode, "| already done:", len(results), "of", len(questions))
    print("Code:", this_run["git_commit"], "| uncommitted changes:", this_run["uncommitted_changes"],
          "| cache:", use_cache, "| temperature:", temperature, "| file:", results_name + ".json")
    # Warm-up: the first search is slow while the models load into memory. Not timed.
    system.answer_question("warm-up question", mode, top_k, dry_run=True)

for row in questions:
    qid = row["id"]
    if dry_run or qid in results:
        continue

    try:
        output = system.answer_question(row["question"], mode, top_k)
    except Exception as error:
        print("")
        print("Stopped at question", qid, "because the LLM call failed:")
        print(error)
        print("Run the same command again later, and it will continue from here.")
        break

    results[qid] = {
        "question": row["question"],
        "type": row["type"],
        "gold": row["gold_sections"],
        "retrieved": output["retrieved"],
        "answer": output["answer"],
        "prompt_words": output["prompt_words"],
        "input_tokens": output["input_tokens"],
        "output_tokens": output["output_tokens"],
        "thinking_tokens": output["thinking_tokens"],
        "search_seconds": round(output["search_seconds"], 3),
        "rerank_seconds": round(output["rerank_seconds"], 3),
        "retrieve_seconds": round(output["retrieve_seconds"], 3),
        "llm_seconds": round(output["llm_seconds"], 3),
        "from_cache": output["from_cache"],
        "use_cache": use_cache,
        "run": this_run,
    }
    with open(results_path, "w", encoding="utf-8") as f:
        json.dump(results, f, ensure_ascii=False, indent=2)

    print("done question", qid)
    if not output["from_cache"]:
        time.sleep(config.PAUSE_BETWEEN_QUESTIONS_SECONDS)


# ---------- Mark the answers ----------
print("")
print("id | type       | gold in pile | gold cited | refused")
print("-" * 60)

scores = []
for row in questions:
    qid = row["id"]
    if qid not in results:
        continue
    score = metrics.score_answer(results[qid])
    scores.append((qid, score))
    if score["type"] == "not_in_act":
        print(qid.ljust(2), "|", score["type"].ljust(10), "|      -       |     -      |", score["refused"])
    else:
        print(
            qid.ljust(2), "|", score["type"].ljust(10), "|",
            str(round(score["pile"], 2)).ljust(12), "|",
            str(round(score["cited"], 2)).ljust(10), "|", score["refused"]
        )

summary = metrics.summarize_scores(scores)
print("")
print("=" * 60)
print("SUMMARY with top_k =", top_k)
print("Questions that have an answer in the Act:", summary["answerable"])
print("   Right section was in the pile :", round(summary["in_pile"], 3))
print("   Right section was cited       :", round(summary["cited"], 3))
print("   Wrongly refused               :", len(summary["wrong_refusals"]), summary["wrong_refusals"])
print("Questions with NO answer in the Act:", summary["no_answer_total"])
print("   Refused correctly             :", summary["no_answer_refused"], "of", summary["no_answer_total"])
print("   Answered anyway (check these) :", summary["no_answer_answered"])
flagged = []
for row in questions:
    if row["id"] in results and metrics.needs_review(results[row["id"]]):
        flagged.append(row["id"])
print("Gold section not cited, or mixed answer (check by hand):", flagged)

prompt_word_counts = []
for row in questions:
    qid = row["id"]
    if qid in results and "prompt_words" in results[qid]:
        prompt_word_counts.append(results[qid]["prompt_words"])
if len(prompt_word_counts) > 0:
    print("Average prompt length (words)    :", round(metrics.average(prompt_word_counts)))

# ---------- Latency, tokens and cost (only answers that really called Gemini) ----------
timed = []
for row in questions:
    qid = row["id"]
    if qid in results and results[qid].get("from_cache") is False:
        timed.append(results[qid])

if len(timed) > 0:
    usage = metrics.latency_and_tokens(timed)
    print("")
    print("LATENCY (seconds, " + str(usage["count"]) + " answers that called Gemini)")
    print("   part              p50      p95")
    for name in usage["seconds"]:
        p50 = usage["seconds"][name]["p50"]
        p95 = usage["seconds"][name]["p95"]
        print("   " + name.ljust(14), str(round(p50, 3)).rjust(8), str(round(p95, 3)).rjust(8))
    print("   (Gemini times include any waiting after a 503 error)")

    if len(usage["input_tokens"]) > 0:
        print("TOKENS per question (average): input", round(metrics.average(usage["input_tokens"])),
              "| output", round(metrics.average(usage["output_tokens"])),
              "| thinking", round(metrics.average(usage["thinking_tokens"])))
        if llm_model_name in config.PRICE_PER_MILLION:
            cost = metrics.cost_per_thousand_queries(usage["input_tokens"], usage["output_tokens"],
                                                     usage["thinking_tokens"],
                                                     config.PRICE_PER_MILLION[llm_model_name])
            print("COST per 1,000 questions at the paid price: $" + str(round(cost, 3)),
                  "(free tier today: $0)")
