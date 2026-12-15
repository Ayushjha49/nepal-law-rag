import json
import numpy as np
from sentence_transformers import SentenceTransformer

chunks_path = "data/clean/labour_act_2074_ready.json"
vectors_path = "data/index/labour_act_embeddings.npy"
model_name = "BAAI/bge-small-en-v1.5"
query_instruction = "Represent this sentence for searching relevant passages: "

# Load the sections, the saved vectors, and the model
with open(chunks_path, "r", encoding="utf-8") as f:
    chunks = json.load(f)

vectors = np.load(vectors_path)
model = SentenceTransformer(model_name)

print("Loaded", len(chunks), "sections")
print("Type a question and press Enter. Type q to quit.")

while True:
    question = input("\nQuestion: ")
    if question.strip() == "q":
        break
    if question.strip() == "":
        continue

    # Turn the question into numbers
    question_vector = model.encode(query_instruction + question, normalize_embeddings=True)

    # One score for each of the 183 sections
    scores = vectors @ question_vector

    # Find the 5 highest scores
    best_positions = np.argsort(scores)[::-1][:5]

    print("")
    rank = 1
    for position in best_positions:
        c = chunks[position]
        score = float(scores[position])
        print(
            str(rank) + ".", "Section", c["section_no"] + ":", c["section_title"],
            "| score", round(score, 3), "| page", c["page_start"]
        )
        print("      ", c["chapter"])
        rank = rank + 1