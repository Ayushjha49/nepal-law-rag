import csv
import json
import sys
import numpy as np
from sentence_transformers import SentenceTransformer

# Shows how deep in the search results the right section is, for chosen questions.
# Usage: python src/where_is_gold.py 15 83 94 86 75

golden_path = "eval/golden_set_draft.csv"
pieces_path = "data/clean/labour_act_2074_pieces.json"
vectors_path = "data/index/labour_act_pieces_embeddings.npy"
embed_model_name = "BAAI/bge-small-en-v1.5"
query_instruction = "Represent this sentence for searching relevant passages: "

if len(sys.argv) < 2:
    print("Give question ids, for example: python src/where_is_gold.py 15 83 94")
    sys.exit()

wanted_ids = sys.argv[1:]

with open(pieces_path, "r", encoding="utf-8") as f:
    pieces = json.load(f)
vectors = np.load(vectors_path)
model = SentenceTransformer(embed_model_name)

questions = {}
with open(golden_path, "r", encoding="utf-8", newline="") as f:
    reader = csv.DictReader(f)
    for row in reader:
        questions[row["id"]] = row

for qid in wanted_ids:
    row = questions[qid]
    question_vector = model.encode(query_instruction + row["question"], normalize_embeddings=True)
    scores = vectors @ question_vector
    order = np.argsort(scores)[::-1]

    # Walk down ALL 547 pieces, best first.
    # piece_rank   = position among pieces (1 = best piece)
    # section_rank = position among different sections (each section counted once)
    sections_seen = []
    first_piece_rank = {}
    first_section_rank = {}
    piece_rank = 0
    for position in order:
        piece_rank = piece_rank + 1
        section_no = pieces[position]["section_no"]
        if section_no not in sections_seen:
            sections_seen.append(section_no)
            first_piece_rank[section_no] = piece_rank
            first_section_rank[section_no] = len(sections_seen)

    print("=" * 70)
    print("Question", qid, ":", row["question"])
    gold_list = row["gold_sections"].split(";")
    for gold in gold_list:
        gold = gold.strip()
        print("   Section", gold.ljust(4),
              "| best piece is number", first_piece_rank[gold], "of", len(pieces),
              "| as a different section it is number", first_section_rank[gold])
