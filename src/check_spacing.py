import json
import re

path = "data/clean/labour_act_2074_ready.json"

with open(path, "r", encoding="utf-8") as f:
    records = json.load(f)

# Part 1: find places where ")" is followed directly by a letter
pattern = re.compile(r"\)[A-Za-z]")

count_ready = 0
count_original = 0
examples = []

for r in records:
    found_ready = list(pattern.finditer(r["text_for_embedding"]))
    found_original = list(pattern.finditer(r["text"]))
    count_ready = count_ready + len(found_ready)
    count_original = count_original + len(found_original)

    for match in found_ready:
        if len(examples) < 8:
            start = match.start()
            snippet = r["text_for_embedding"][start - 25:start + 35]
            examples.append("Section " + r["section_no"] + ": " + snippet)

print("Places with ')' directly followed by a letter:")
print("   in the original text        :", count_original)
print("   in the text for the search  :", count_ready)
print("")
print("First examples from the search text:")
for e in examples:
    print("  ", e)

# Part 2: look at the exact characters around (c) in the original Section 183
print("")
print("Exact characters around (c) in the ORIGINAL Section 183:")
for r in records:
    if r["section_no"] == "183":
        position = r["text"].find("(c)")
        print(repr(r["text"][position:position + 30]))

# Part 3: look at definition (v) in Section 2
print("")
print("Definition (v) in Section 2, as the search will see it:")
for r in records:
    if r["section_no"] == "2":
        position = r["text_for_embedding"].find("(v)")
        print(r["text_for_embedding"][position:position + 260])