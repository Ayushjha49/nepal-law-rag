import json
import re

in_path = "data/clean/labour_act_2074_raw.json"
out_json = "data/clean/labour_act_2074_lines.json"
out_txt = "data/clean/labour_act_2074_lines.txt"

# A marker is a line that holds only a number or letter label
# Examples: "1."   "5A."   "(1)"   "(2a)"   "(a)"   "(ii)"
marker_pattern = re.compile(r"^(\d+[A-Za-z]?\.|\(\d+[A-Za-z]?\)|\([a-z]{1,3}\))$")


def is_marker(line):
    return marker_pattern.match(line) is not None


reference_words = [
    "section", "sections", "sub-section", "sub-sections",
    "article", "articles", "chapter", "chapters",
    "schedule", "clause", "clauses",
]


def ends_with_reference_word(text):
    words = text.split()
    if len(words) == 0:
        return False
    last_word = words[-1].lower().strip(",;:")
    return last_word in reference_words


with open(in_path, "r", encoding="utf-8") as f:
    pages = json.load(f)

all_lines = []
headers_removed = 0
page_numbers_removed = 0

for p in pages:
    page_number = p["page"]
    raw_lines = p["text"].split("\n")

    # Step 1: strip spaces and throw away empty lines
    lines = []
    for raw in raw_lines:
        line = raw.strip()
        if line != "":
            lines.append(line)

    # Step 2: remove the website link line and the lone page number
    kept = []
    for index in range(len(lines)):
        line = lines[index]

        if "lawcommission.gov.np" in line:
            headers_removed = headers_removed + 1
            continue

        if index < 4 and line == str(page_number):
            page_numbers_removed = page_numbers_removed + 1
            continue

        kept.append(line)

    for line in kept:
        all_lines.append({"page": page_number, "text": line})

print("Lines before joining:", len(all_lines))
print("Website lines removed:", headers_removed)
print("Page numbers removed:", page_numbers_removed)

# Step 3: join marker lines with the line that follows them
joined = []
pending_text = ""
pending_page = None
previous_line = ""

for item in all_lines:
    line = item["text"]
    page = item["page"]

    # A number right after "Section" is part of a cross-reference,
    # like "pursuant to Section 151." so attach it to the line before it
    if is_marker(line) and pending_text == "" and len(joined) > 0 and ends_with_reference_word(previous_line):
        joined[-1]["text"] = joined[-1]["text"] + " " + line
        previous_line = joined[-1]["text"]
        continue

    if is_marker(line):
        if pending_text == "":
            pending_page = page
        pending_text = pending_text + line + " "
        previous_line = line
    else:
        if pending_text != "":
            joined.append({"page": pending_page, "text": pending_text + line})
            pending_text = ""
            pending_page = None
        else:
            joined.append({"page": page, "text": line})
        previous_line = line

if pending_text != "":
    joined.append({"page": pending_page, "text": pending_text.strip()})

print("Lines after joining:", len(joined))

# Step 4: look for markdown leftovers
bold_count = 0
link_count = 0
for item in joined:
    if "**" in item["text"]:
        bold_count = bold_count + 1
    if "](" in item["text"]:
        link_count = link_count + 1
print("Lines with ** :", bold_count)
print("Lines with link syntax:", link_count)

# Save
with open(out_json, "w", encoding="utf-8") as f:
    json.dump(joined, f, ensure_ascii=False, indent=2)

with open(out_txt, "w", encoding="utf-8") as f:
    for item in joined:
        f.write("p" + str(item["page"]) + " | " + item["text"] + "\n")

print("Saved", out_txt)