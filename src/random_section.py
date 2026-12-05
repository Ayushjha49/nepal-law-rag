import json
import random
import sys

chunks_path = "data/clean/labour_act_2074_chunks.json"

# Sections we have already used or rejected
used = ["2", "5", "12", "19", "26", "29", "31", "72", "89", "91",
        "115", "121", "144", "163", "165", "183"]

how_many = 3
if len(sys.argv) > 1:
    how_many = int(sys.argv[1])

with open(chunks_path, "r", encoding="utf-8") as f:
    chunks = json.load(f)

# Keep only sections that are new and have at least 40 words
candidates = []
for c in chunks:
    if c["section_no"] in used:
        continue
    if len(c["text"].split()) < 40:
        continue
    candidates.append(c)

chosen = random.sample(candidates, how_many)

for c in chosen:
    print("=" * 70)
    print("Section", c["section_no"], "|", c["section_title"])
    print(c["chapter"])
    print("")
    print(c["text"])
    print("")