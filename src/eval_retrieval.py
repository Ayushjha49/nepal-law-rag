import csv
import json
import numpy as np
from sentence_transformers import SentenceTransformer

# ---------- Settings ----------
golden_path = "eval/golden_set_draft.csv"
chunks_path = "data/clean/labour_act_2074_pieces.json"
vectors_path = "data/index/labour_act_pieces_embeddings.npy"
embed_model_name = "BAAI/bge-small-en-v1.5"
query_instruction = "Represent this sentence for searching relevant passages: "
search_depth = 30
recall_k = 10

# ---------- Load everything ----------
with open(chunks_path, "r", encoding="utf-8") as f:
    chunks = json.load(f)

vectors = np.load(vectors_path)
model = SentenceTransformer(embed_model_name)

section_numbers = []
for c in chunks:
    section_numbers.append(c["section_no"])

questions = []
with open(golden_path, "r", encoding="utf-8", newline="") as f:
    reader = csv.DictReader(f)
    for row in reader:
        questions.append(row)

print("Loaded", len(questions), "questions")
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

    retrieved = []
    for position in best_positions:
        section = section_numbers[position]
        if section not in retrieved:
            retrieved.append(section)
    retrieved = retrieved[:10]

    best_score = float(scores[best_positions[0]])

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

    if first_rank == 0:
        reciprocal_rank = 0.0
    else:
        reciprocal_rank = 1.0 / first_rank

    answerable.append({
        "type": row["type"],
        "recall": recall,
        "rr": reciprocal_rank,
        "best_score": best_score,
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
print("Best similarity score, answerable questions :", round(average([a["best_score"] for a in answerable]), 3), "(average)")
if len(no_answer_scores) > 0:
    print("Best similarity score, not_in_act questions :", round(average(no_answer_scores), 3), "(average)")