import json
import time
import numpy as np
from sentence_transformers import SentenceTransformer

chunks_path = "data/clean/labour_act_2074_ready.json"
out_path = "data/index/labour_act_embeddings.npy"
model_name = "BAAI/bge-small-en-v1.5"

# Read the 183 sections
with open(chunks_path, "r", encoding="utf-8") as f:
    chunks = json.load(f)

# Take the text that was prepared for the search
texts = []
for c in chunks:
    texts.append(c["text_for_embedding"])

# Load the model (the first time, it downloads it)
print("Loading model:", model_name)
model = SentenceTransformer(model_name)
max_tokens = model.max_seq_length
print("The model can read at most", max_tokens, "tokens at once")

# Check which sections are too long for the model
print("")
print("Sections longer than the limit:")
too_long = 0
for index in range(len(texts)):
    token_count = len(model.tokenizer.encode(texts[index]))
    if token_count > max_tokens:
        too_long = too_long + 1
        print("  Section", chunks[index]["section_no"], "has", token_count, "tokens")
print("Total sections that are too long:", too_long)

# Turn every section into a vector
print("")
start_time = time.time()
vectors = model.encode(texts, batch_size=16, normalize_embeddings=True, show_progress_bar=True)
seconds = time.time() - start_time

print("")
print("Shape of the result:", vectors.shape)
print("Time taken:", round(seconds, 1), "seconds")
print("Length of the first vector (should be about 1.0):", round(float(np.linalg.norm(vectors[0])), 3))
print("First 5 numbers of Section 1:", np.round(vectors[0][:5], 4))

# Save the vectors
np.save(out_path, vectors)
print("Saved", out_path)