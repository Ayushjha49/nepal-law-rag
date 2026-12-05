import json
import re

in_path = "data/clean/labour_act_2074_lines.json"
out_path = "data/clean/labour_act_2074_chunks.json"

act_name = "Labour Act"
year_bs = 2074
id_prefix = "labour_act_2074_s"

# A section start looks like:  12. Title...
section_pattern = re.compile(r"^(\d+)\.\s+(.*)$")

# A chapter heading looks like:  Chapter-22
chapter_pattern = re.compile(r"^Chapter\s*[-–]\s*(\d+)$")

with open(in_path, "r", encoding="utf-8") as f:
    lines = json.load(f)

chunks = []
current = None
current_chapter = ""
expected = 1

chapters_found = []
skipped_candidates = []
schedule_lines = []
lines_before_first_section = 0

i = 0
while i < len(lines):
    page = lines[i]["page"]
    text = lines[i]["text"]

    # Rule 3: chapter heading. Remember it, and skip the title line after it.
    chapter_match = chapter_pattern.match(text)
    if chapter_match:
        chapter_number = chapter_match.group(1)
        chapter_title = ""
        if i + 1 < len(lines):
            chapter_title = lines[i + 1]["text"]
        current_chapter = "Chapter-" + chapter_number + ": " + chapter_title
        chapters_found.append(current_chapter)
        i = i + 2
        continue

    # Rule 1: is this the section number we are waiting for?
    section_match = section_pattern.match(text)
    if section_match and int(section_match.group(1)) == expected:
        if current is not None:
            chunks.append(current)
        current = {
            "section_no": str(expected),
            "chapter": current_chapter,
            "page_start": page,
            "page_end": page,
            "lines": [text],
        }
        expected = expected + 1
        i = i + 1
        continue

    # A number-like line that was NOT the expected one: write it down to check later
    if section_match:
        skipped_candidates.append((page, expected, text[:70]))

    # Note any line that begins with the word Schedule
    if text.startswith("Schedule"):
        schedule_lines.append((page, text[:70]))

    # Rule 2: every other line belongs to the section we are in
    if current is None:
        lines_before_first_section = lines_before_first_section + 1
    else:
        current["lines"].append(text)
        current["page_end"] = page

    i = i + 1

# Do not forget the last section
if current is not None:
    chunks.append(current)

# Build the final records
records = []
no_title_count = 0

for c in chunks:
    full_text = "\n".join(c["lines"])
    one_line = " ".join(c["lines"])

    # The title is the text between the number and the first colon
    after_number = re.sub(r"^\d+\.\s+", "", one_line)
    colon_position = after_number.find(":")
    if colon_position != -1 and colon_position < 250:
        title = after_number[:colon_position].strip()
    else:
        title = ""
        no_title_count = no_title_count + 1

    record = {
        "chunk_id": id_prefix + c["section_no"],
        "act": act_name,
        "year_bs": year_bs,
        "chapter": c["chapter"],
        "section_no": c["section_no"],
        "section_title": title,
        "page_start": c["page_start"],
        "page_end": c["page_end"],
        "text": full_text,
    }
    records.append(record)

with open(out_path, "w", encoding="utf-8") as f:
    json.dump(records, f, ensure_ascii=False, indent=2)

# ---------- Report ----------
print("Sections found:", len(records))
print("Last section number found:", expected - 1)
print("Lines before section 1 (preamble, ignored):", lines_before_first_section)
print("Sections with no title found:", no_title_count)

print("")
print("Chapters found:", len(chapters_found))
for ch in chapters_found:
    print("  ", ch)

print("")
print("Number-like lines that were NOT the expected number (first 25):")
for item in skipped_candidates[:25]:
    print("   page", item[0], "| expecting", item[1], "| line:", item[2])

print("")
print("Lines starting with Schedule:")
for item in schedule_lines:
    print("   page", item[0], "|", item[1])

print("")
print("5 longest sections (by words):")
sizes = []
for r in records:
    sizes.append((len(r["text"].split()), r["section_no"], r["section_title"]))
sizes.sort(reverse=True)
for s in sizes[:5]:
    print("  ", s[0], "words | Section", s[1], "|", s[2])

print("")
print("Saved", out_path)