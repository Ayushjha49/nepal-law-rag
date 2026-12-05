import json
import re

in_path = "data/clean/labour_act_2074_chunks.json"
out_path = "data/clean/labour_act_2074_ready.json"

with open(in_path, "r", encoding="utf-8") as f:
    chunks = json.load(f)


def make_one_paragraph(text):
    lines = text.split("\n")
    result = ""

    for line in lines:
        line = line.strip()
        if line == "":
            continue

        if result == "":
            result = line
        elif result.endswith("-"):
            # a word split with a hyphen: glue the two parts with no space
            result = result + line
        else:
            result = result + " " + line

    # make sure there is never more than one space in a row
    result = re.sub(r"\s+", " ", result)
    return result


ready = []
for c in chunks:
    one_paragraph = make_one_paragraph(c["text"])

    label = (
        c["act"] + " " + str(c["year_bs"]) + " | "
        + c["chapter"] + " | "
        + "Section " + c["section_no"] + ": " + c["section_title"] + " | "
    )

    new_record = dict(c)
    new_record["text_for_embedding"] = label + one_paragraph
    ready.append(new_record)

with open(out_path, "w", encoding="utf-8") as f:
    json.dump(ready, f, ensure_ascii=False, indent=2)

# ---------- Checks ----------
print("Records saved:", len(ready))

lines_left = 0
for r in ready:
    if "\n" in r["text_for_embedding"]:
        lines_left = lines_left + 1
print("Records that still contain a line break (should be 0):", lines_left)

print("")
print("Section 183 as the search will see it:")
for r in ready:
    if r["section_no"] == "183":
        print(r["text_for_embedding"])

print("")
print("Section 2, characters 2000 to 2600 (should include definition (v)):")
for r in ready:
    if r["section_no"] == "2":
        print(r["text_for_embedding"][2000:2600])