import csv
import json
import sys
import numpy as np
from sentence_transformers import SentenceTransformer, CrossEncoder

# ---------- Settings ----------
golden_path = "eval/golden_set_draft.csv"
chunks_path = "data/clean/labour_act_2074_pieces.json"
vectors_path = "data/index/labour_act_pieces_embeddings.npy"
embed_model_name = "BAAI/bge-small-en-v1.5"
query_instruction = "Represent this sentence for searching relevant passages: "
search_depth = 30
recall_k = 10
curve_ks = [10, 15, 20, 30]   # extra Recall@k values, counted over the full ranking

# Optional reranker: python src/eval_retrieval.py rerank
# Optional fusion:   python src/eval_retrieval.py rrf <reranker name>
use_reranker = False
use_rrf = False
if len(sys.argv) > 1 and sys.argv[1] == "rerank":
    use_reranker = True
if len(sys.argv) > 1 and sys.argv[1] == "rrf":
    use_reranker = True   # RRF needs the reranker's list too
    use_rrf = True
rrf_constant = 60
reranker_name = "cross-encoder/ms-marco-MiniLM-L-6-v2"
if len(sys.argv) > 2:
    reranker_name = sys.argv[2]
rerank_candidates = 50   # pieces from the fast search that the reranker re-sorts

# ---------- Load everything ----------
with open(chunks_path, "r", encoding="utf-8") as f:
    chunks = json.load(f)

vectors = np.load(vectors_path)
model = SentenceTransformer(embed_model_name)
if use_reranker:
    reranker = CrossEncoder(reranker_name)

section_numbers = []
for c in chunks:
    section_numbers.append(c["section_no"])

questions = []
with open(golden_path, "r", encoding="utf-8", newline="") as f:
    reader = csv.DictReader(f)
    for row in reader:
        questions.append(row)

if use_rrf:
    print("Loaded", len(questions), "questions | RRF of fast search + reranker:", reranker_name)
elif use_reranker:
    print("Loaded", len(questions), "questions | reranker:", reranker_name)
else:
    print("Loaded", len(questions), "questions | reranker: none")
print("")


def average(numbers):
    if len(numbers) == 0:
        return 0.0
    return sum(numbers) / len(numbers)


# ---------- Mark every question ----------
answerable = []      # questions that have gold sections
no_answer_scores = []  # best scores of the not_in_act questions

print("id | type       | recall@" + str(recall_k) + " | 1/rank | where the gold sections were | best score")
print("-" * 80)

for row in questions:
    question_vector = model.encode(query_instruction + row["question"], normalize_embeddings=True)
    scores = vectors @ question_vector
    best_positions = np.argsort(scores)[::-1][:search_depth]
    best_score = float(scores[best_positions[0]])

    if use_reranker:
        # The reranker reads the question and each of the top 50 pieces together,
        # then we sort those 50 pieces by its score, best first
        fast_positions = np.argsort(scores)[::-1][:rerank_candidates]
        pairs = []
        for position in fast_positions:
            pairs.append([row["question"], chunks[position]["text_for_embedding"]])
        rerank_scores = reranker.predict(pairs)
        order = np.argsort(rerank_scores)[::-1]
        ranked_positions = []
        for index in order:
            ranked_positions.append(fast_positions[index])
    else:
        ranked_positions = best_positions

    retrieved = []
    for position in ranked_positions:
        section = section_numbers[position]
        if section not in retrieved:
            retrieved.append(section)
    retrieved = retrieved[:10]

    # For the curve: keep each section once, in order.
    # Without the reranker: over ALL pieces. With it: over the 50 reranked pieces only.
    if use_reranker:
        curve_positions = ranked_positions
    else:
        curve_positions = np.argsort(scores)[::-1]
    all_sections_ranked = []
    for position in curve_positions:
        section = section_numbers[position]
        if section not in all_sections_ranked:
            all_sections_ranked.append(section)

    if use_rrf:
        # List 1: fast search, each section once, over ALL pieces
        fast_sections = []
        for position in np.argsort(scores)[::-1]:
            section = section_numbers[position]
            if section not in fast_sections:
                fast_sections.append(section)
        # List 2: reranker order, each section once (all_sections_ranked from above)
        rerank_sections = all_sections_ranked

        # Each section gets 1/(60 + rank) from every list it appears in
        fused_score = {}
        for rank_index in range(len(fast_sections)):
            section = fast_sections[rank_index]
            fused_score[section] = 1.0 / (rrf_constant + rank_index + 1)
        for rank_index in range(len(rerank_sections)):
            section = rerank_sections[rank_index]
            fused_score[section] = fused_score[section] + 1.0 / (rrf_constant + rank_index + 1)

        # Sort sections by fused score, highest first
        fused_sections = sorted(fused_score, key=fused_score.get, reverse=True)
        retrieved = fused_sections[:10]
        all_sections_ranked = fused_sections

    # Questions whose answer is not in the Act: we only note the best score
    if row["type"] == "not_in_act":
        no_answer_scores.append(best_score)
        print(row["id"].ljust(2), "|", row["type"].ljust(10), "|    -     |   -    | (no gold section) |", round(best_score, 3))
        continue

    gold_list = row["gold_sections"].split(";")

    found_in_top = 0
    first_rank = 0
    where_text = ""

    for gold in gold_list:
        gold = gold.strip()
        if gold in retrieved:
            rank = retrieved.index(gold) + 1
            where_text = where_text + gold + "@rank" + str(rank) + " "
            if rank <= recall_k:
                found_in_top = found_in_top + 1
            if first_rank == 0 or rank < first_rank:
                first_rank = rank
        else:
            where_text = where_text + gold + "@miss "

    recall = found_in_top / len(gold_list)

    recall_at = {}
    for k in curve_ks:
        found = 0
        for gold in gold_list:
            gold = gold.strip()
            if gold in all_sections_ranked[:k]:
                found = found + 1
        recall_at[k] = found / len(gold_list)

    if first_rank == 0:
        reciprocal_rank = 0.0
    else:
        reciprocal_rank = 1.0 / first_rank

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
print("   Recall@" + str(recall_k) + " :", round(average(all_recalls), 3))
print("   MRR      :", round(average(all_rrs), 3))

for type_name in ["single", "multi"]:
    recalls = []
    rrs = []
    for a in answerable:
        if a["type"] == type_name:
            recalls.append(a["recall"])
            rrs.append(a["rr"])
    if len(recalls) > 0:
        print("Type", type_name + ":", len(recalls), "questions")
        print("   Recall@" + str(recall_k) + " :", round(average(recalls), 3))
        print("   MRR      :", round(average(rrs), 3))

print("")
print("Recall curve (all answerable questions, each section counted once):")
for k in curve_ks:
    values = []
    for a in answerable:
        values.append(a["recall_at"][k])
    print("   Recall@" + str(k).ljust(3), ":", round(average(values), 3))

print("")
print("Best similarity score, answerable questions :", round(average([a["best_score"] for a in answerable]), 3), "(average)")
if len(no_answer_scores) > 0:
    print("Best similarity score, not_in_act questions :", round(average(no_answer_scores), 3), "(average)")