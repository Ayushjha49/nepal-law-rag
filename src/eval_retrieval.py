# Retrieval-only evaluation: Recall@10, MRR and a recall curve. Free (no Gemini).
#
# Usage:
#   python src/eval_retrieval.py                  fast search only
#   python src/eval_retrieval.py rerank [model]   fast search top 50, re-sorted by the reranker
#   python src/eval_retrieval.py rrf [model]      RRF of fast search + reranker
# The reranker is config.RERANKER_NAME unless a model name is given.

import sys

import config
import corpus
import metrics
import retrieval

recall_k = 10
curve_ks = [10, 15, 20, 30]   # extra Recall@k values, counted over the full ranking

mode = "dense"
if len(sys.argv) > 1 and sys.argv[1] == "rerank":
    mode = "rerank"
if len(sys.argv) > 1 and sys.argv[1] == "rrf":
    mode = "rrf"
reranker_name = config.RERANKER_NAME
if len(sys.argv) > 2:
    reranker_name = sys.argv[2]

# ---------- Load everything ----------
use_reranker = mode in ["rerank", "rrf"]
retriever = retrieval.load_retriever(use_reranker, reranker_name)
questions = corpus.load_golden_set()

if mode == "rrf":
    print("Loaded", len(questions), "questions | RRF of fast search + reranker:", reranker_name)
elif mode == "rerank":
    print("Loaded", len(questions), "questions | reranker:", reranker_name)
else:
    print("Loaded", len(questions), "questions | reranker: none")
print("")

# Warm-up: the first search is slow while the models load into memory. Not timed.
retriever.search("warm-up question", mode, top_k=recall_k)

# ---------- Mark every question ----------
answerable = []        # questions that have gold sections
no_answer_scores = []  # best scores of the not_in_act questions
search_times = []      # seconds per question: embedding + dot product
rerank_times = []      # seconds per question: reranker (0 without one)

print("id | type       | recall@" + str(recall_k) + " | 1/rank | where the gold sections were | best score")
print("-" * 80)

for row in questions:
    result = retriever.search(row["question"], mode, top_k=recall_k)
    search_times.append(result["timings"]["search_seconds"])
    rerank_times.append(result["timings"]["rerank_seconds"])
    retrieved = []
    for hit in result["hits"]:
        retrieved.append(hit["section_no"])
    all_sections_ranked = result["all_sections"]
    best_score = result["best_dense_score"]

    # Questions whose answer is not in the Act: we only note the best score
    if row["type"] == "not_in_act":
        no_answer_scores.append(best_score)
        print(row["id"].ljust(2), "|", row["type"].ljust(10), "|    -     |   -    | (no gold section) |", round(best_score, 3))
        continue

    gold_list = metrics.gold_sections(row["gold_sections"])

    where_text = ""
    for gold in gold_list:
        if gold in retrieved:
            where_text = where_text + gold + "@rank" + str(retrieved.index(gold) + 1) + " "
        else:
            where_text = where_text + gold + "@miss "

    recall = metrics.recall_at_k(gold_list, retrieved, recall_k)
    reciprocal_rank = metrics.reciprocal_rank(gold_list, retrieved)

    recall_at = {}
    for k in curve_ks:
        recall_at[k] = metrics.recall_at_k(gold_list, all_sections_ranked, k)

    answerable.append({
        "type": row["type"],
        "recall": recall,
        "rr": reciprocal_rank,
        "best_score": best_score,
        "recall_at": recall_at,
    })

    print(
        row["id"].ljust(2), "|", row["type"].ljust(10), "|",
        str(round(recall, 2)).ljust(8), "|",
        str(round(reciprocal_rank, 2)).ljust(6), "|",
        where_text.strip(), "|", round(best_score, 3)
    )

# ---------- Summary ----------
print("")
print("=" * 80)
print("SUMMARY (only questions that have gold sections)")

all_recalls = []
all_rrs = []
for a in answerable:
    all_recalls.append(a["recall"])
    all_rrs.append(a["rr"])

print("All answerable questions:", len(answerable))
print("   Recall@" + str(recall_k) + " :", round(metrics.average(all_recalls), 3))
print("   MRR      :", round(metrics.average(all_rrs), 3))

for type_name in ["single", "multi"]:
    recalls = []
    rrs = []
    for a in answerable:
        if a["type"] == type_name:
            recalls.append(a["recall"])
            rrs.append(a["rr"])
    if len(recalls) > 0:
        print("Type", type_name + ":", len(recalls), "questions")
        print("   Recall@" + str(recall_k) + " :", round(metrics.average(recalls), 3))
        print("   MRR      :", round(metrics.average(rrs), 3))

print("")
print("Recall curve (all answerable questions, each section counted once):")
for k in curve_ks:
    values = []
    for a in answerable:
        values.append(a["recall_at"][k])
    print("   Recall@" + str(k).ljust(3), ":", round(metrics.average(values), 3))

best_answerable = []
for a in answerable:
    best_answerable.append(a["best_score"])
print("")
print("Best similarity score, answerable questions :", round(metrics.average(best_answerable), 3), "(average)")
if len(no_answer_scores) > 0:
    print("Best similarity score, not_in_act questions :", round(metrics.average(no_answer_scores), 3), "(average)")

print("")
print("Latency per question (seconds, " + str(len(search_times)) + " questions, this machine):")
print("   fast search p50:", round(metrics.percentile(search_times, 50), 4), "| p95:", round(metrics.percentile(search_times, 95), 4))
if mode in ["rerank", "rrf"]:
    print("   reranker    p50:", round(metrics.percentile(rerank_times, 50), 4), "| p95:", round(metrics.percentile(rerank_times, 95), 4))
