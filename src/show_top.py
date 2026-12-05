import sys
import json
import numpy as np
from sentence_transformers import SentenceTransformer

chunks_path = "data/clean/labour_act_2074_ready.json"
vectors_path = "data/index/labour_act_embeddings.npy"
embed_model_name = "BAAI/bge-small-en-v1.5"
query_instruction = "Represent this sentence for searching relevant passages: "

if len(sys.argv) < 2:
    print('Please give a question in quotes, for example: python src/show_top.py "your question"')
    sys.exit()

question = sys.argv[1]

with open(chunks_path, "r", encoding="utf-8") as f:
    chunks = json.load(f)
vectors = np.load(vectors_path)
model = SentenceTransformer(embed_model_name)

question_vector = model.encode(query_instruction + question, normalize_embeddings=True)
scores = vectors @ question_vector
best_positions = np.argsort(scores)[::-1][:10]

print("Question:", question)
print("")
rank = 1
for position in best_positions:
    c = chunks[position]
    print(
        str(rank).rjust(2), "| Section", c["section_no"].ljust(3), "|",
        round(float(scores[position]), 3), "|", c["section_title"], "|", c["chapter"]
    )
    rank = rank + 1