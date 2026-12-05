import json
import re

in_path = "data/clean/labour_act_2074_chunks.json"
out_path = "data/clean/labour_act_2074_pieces.json"

with open(in_path, "r", encoding="utf-8") as f:
    sections = json.load(f)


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
            result = result + line
        else:
            result = result + " " + line
    result = re.sub(r"\s+", " ", result)
    return result


def split_into_pieces(lines):
    # Look for the line where sub-section (1) starts. Only check the first 3 lines.
    start_index = -1
    for i in range(min(3, len(lines))):
        line = lines[i]
        if ": (1)" in line or line.startswith("(1)"):
            start_index = i
            break

    # No (1) near the top: keep the whole section as one piece
    if start_index == -1:
        return [lines]

    pieces = []
    current = list(lines[:start_index + 1])
    expected = 2

    for line in lines[start_index + 1:]:
        marker = "(" + str(expected) + ")"
        if line.startswith(marker):
            pieces.append(current)
            current = [line]
            expected = expected + 1
        else:
            current.append(line)

    pieces.append(current)
    return pieces


all_pieces = []
sections_split = 0

for s in sections:
    lines = s["text"].split("\n")
    pieces = split_into_pieces(lines)

    if len(pieces) > 1:
        sections_split = sections_split + 1

    piece_number = 1
    for piece_lines in pieces:
        piece_text = "\n".join(piece_lines)
        one_paragraph = make_one_paragraph(piece_text)

        label = (
            s["act"] + " " + str(s["year_bs"]) + " | "
            + s["chapter"] + " | "
            + "Section " + s["section_no"] + ": " + s["section_title"] + " | "
        )
        if len(pieces) > 1:
            label = label + "Part " + str(piece_number) + " of " + str(len(pieces)) + " | "

        record = {
            "chunk_id": s["chunk_id"] + "_p" + str(piece_number),
            "act": s["act"],
            "year_bs": s["year_bs"],
            "chapter": s["chapter"],
            "section_no": s["section_no"],
            "section_title": s["section_title"],
            "piece_no": piece_number,
            "pieces_in_section": len(pieces),
            "page_start": s["page_start"],
            "page_end": s["page_end"],
            "text": piece_text,
            "text_for_embedding": label + one_paragraph,
        }
        all_pieces.append(record)
        piece_number = piece_number + 1

with open(out_path, "w", encoding="utf-8") as f:
    json.dump(all_pieces, f, ensure_ascii=False, indent=2)

# ---------- Report ----------
print("Sections:", len(sections))
print("Sections that were cut into pieces:", sections_split)
print("Total pieces:", len(all_pieces))

print("")
print("Long sections (over 400 words) that were NOT cut:")
for s in sections:
    word_count = len(s["text"].split())
    pieces = split_into_pieces(s["text"].split("\n"))
    if word_count > 400 and len(pieces) == 1:
        print("   Section", s["section_no"], "|", s["section_title"], "|", word_count, "words")

for wanted in ["12", "163"]:
    print("")
    print("Pieces of Section", wanted)
    for p in all_pieces:
        if p["section_no"] == wanted:
            print("  ", p["piece_no"], "|", p["text_for_embedding"][:150])

print("")
print("Saved", out_path)