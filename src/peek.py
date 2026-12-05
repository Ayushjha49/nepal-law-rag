import json
import sys

chunks_path = "data/clean/labour_act_2074_chunks.json"

if len(sys.argv) < 2:
    print("Please give a section number, for example: python src/peek.py 5")
    sys.exit()

section_to_show = sys.argv[1]

with open(chunks_path, "r", encoding="utf-8") as f:
    chunks = json.load(f)

for c in chunks:
    if c["section_no"] == section_to_show:
        print("chunk_id     :", c["chunk_id"])
        print("chapter      :", c["chapter"])
        print("section_no   :", c["section_no"])
        print("section_title:", c["section_title"])
        print("pages        :", c["page_start"], "to", c["page_end"])
        print("")
        print(c["text"])