import json
import numpy as np
from sentence_transformers import SentenceTransformer

pieces_path = "data/clean/labour_act_2074_pieces.json"
out_path = "data/index/labour_act_pieces_embeddings.npy"
model_name = "BAAI/bge-small-en-v1.5"

with open(pieces_path, "r", encoding="utf-8") as f:
    pieces = json.load(f)

texts = []
for p in pieces:
    texts.append(p["text_for_embedding"])

model = SentenceTransformer(model_name)
max_tokens = model.max_seq_length

# Count the pieces that are still too long for the model
too_long = 0
for text in texts:
    if len(model.tokenizer.encode(text)) > max_tokens:
        too_long = too_long + 1
print("Pieces longer than the limit:", too_long)

vectors = model.encode(texts, batch_size=16, normalize_embeddings=True, show_progress_bar=True)
print("Shape:", vectors.shape)

np.save(out_path, vectors)
print("Saved", out_path)