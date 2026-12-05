import sys
import json
import numpy as np
from sentence_transformers import SentenceTransformer

pieces_path = "data/clean/labour_act_2074_pieces.json"
vectors_path = "data/index/labour_act_pieces_embeddings.npy"
model_name = "BAAI/bge-small-en-v1.5"
query_instruction = "Represent this sentence for searching relevant passages: "

if len(sys.argv) < 2:
    print('Give a question in quotes, for example: python src/show_top_pieces.py "your question"')
    sys.exit()

question = sys.argv[1]

with open(pieces_path, "r", encoding="utf-8") as f:
    pieces = json.load(f)
vectors = np.load(vectors_path)
model = SentenceTransformer(model_name)

question_vector = model.encode(query_instruction + question, normalize_embeddings=True)
scores = vectors @ question_vector
best_positions = np.argsort(scores)[::-1][:10]

print("Question:", question)
print("")
rank = 1
for position in best_positions:
    p = pieces[position]
    print(
        str(rank).rjust(2), "| Section", p["section_no"], "part", p["piece_no"],
        "| score", round(float(scores[position]), 3), "|", p["section_title"]
    )
    rank = rank + 1