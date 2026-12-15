# Small scoring functions shared by both evaluation scripts.
# None of them load models or call the LLM, so they are easy to test.

import re


def average(numbers):
    if len(numbers) == 0:
        return 0.0
    return sum(numbers) / len(numbers)


def gold_sections(gold_text):
    # "29; 31" -> ["29", "31"]. An empty cell (not_in_act) -> []
    result = []
    for gold in gold_text.split(";"):
        gold = gold.strip()
        if gold != "":
            result.append(gold)
    return result


def recall_at_k(gold_list, ranked_sections, k):
    # Share of the gold sections found in the first k ranked sections
    top = ranked_sections[:k]
    found = 0
    for gold in gold_list:
        if gold in top:
            found = found + 1
    return found / len(gold_list)


def reciprocal_rank(gold_list, ranked_sections):
    # 1 / rank of the FIRST gold section found. 0 if none is found.
    first_rank = 0
    for gold in gold_list:
        if gold in ranked_sections:
            rank = ranked_sections.index(gold) + 1
            if first_rank == 0 or rank < first_rank:
                first_rank = rank
    if first_rank == 0:
        return 0.0
    return 1.0 / first_rank


def is_refusal(answer):
    return "do not answer this question" in answer.lower()


# Pieces of a citation, used by cited_sections
SECTION_WORD = re.compile(r"Sections?\s+")
SECTION_NUMBER = re.compile(r"(\d+)(\s*\([0-9a-zA-Z]+\))*")   # 163, 163(2)(d), 128 (1)
LIST_JOINER = re.compile(r"\s*(,\s*and|,|and|&)\s+(Section\s+)?")


def cited_sections(answer):
    # Finds every section number after "Section" / "Sections", including lists:
    #   "[Section 163(2)(d)]"              -> 163
    #   "Sections 40, 41, and 45"          -> 40, 41, 45
    #   "[Section 52(6), Section 53(6)]"   -> 52, 53
    #   "[Section 141 (2) and (3)]"        -> 141 only: (2) and (3) are sub-sections
    found = set()
    for word in SECTION_WORD.finditer(answer):
        position = word.end()
        while True:
            number = SECTION_NUMBER.match(answer, position)
            if number is None:
                break
            found.add(number.group(1))
            position = number.end()
            # Continue only if a joiner (", " / " and ") is followed by another number
            joiner = LIST_JOINER.match(answer, position)
            if joiner is None:
                break
            position = joiner.end()
    return found
