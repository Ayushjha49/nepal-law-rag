import csv
import json
import random
import sys

chunks_path = "data/clean/labour_act_2074_chunks.json"
golden_path = "eval/golden_set_draft.csv"

# Sections we looked at earlier but did not use (from the old hand-typed list)
rejected = ["5", "91"]

# Sections already used: read them from the golden set, so this list is never out of date
used = []
with open(golden_path, "r", encoding="utf-8", newline="") as f:
    reader = csv.DictReader(f)
    for row in reader:
        for gold in row["gold_sections"].split(";"):
            gold = gold.strip()
            if gold != "" and gold not in used:
                used.append(gold)
for section_no in rejected:
    if section_no not in used:
        used.append(section_no)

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

print("Sections used or rejected so far:", len(used), "| sections left to choose from:", len(candidates))
print("")

chosen = random.sample(candidates, how_many)

for c in chosen:
    print("=" * 70)
    print("Section", c["section_no"], "|", c["section_title"])
    print(c["chapter"])
    print("")
    print(c["text"])
    print("")