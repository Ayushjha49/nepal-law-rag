# Tests for metrics.py. The recall and MRR numbers are worked out by hand in the comments.

from metrics import average, gold_sections, recall_at_k, reciprocal_rank, is_refusal, cited_sections


def test_average():
    assert average([1.0, 0.5, 0.0]) == 0.5
    assert average([]) == 0.0


def test_gold_sections_single_multi_and_empty():
    assert gold_sections("163") == ["163"]
    assert gold_sections("113;114") == ["113", "114"]
    assert gold_sections("113; 114") == ["113", "114"]
    assert gold_sections("") == []


def test_recall_single_found():
    # Gold 163 is 5th in the list, inside the top 10 -> 1 of 1 found = 1.0
    ranked = ["53", "52", "57", "56", "163", "1", "2", "3", "4", "5"]
    assert recall_at_k(["163"], ranked, 10) == 1.0


def test_recall_single_outside_k():
    # Gold is 3rd, but we only look at the top 2 -> 0 of 1 found = 0.0
    assert recall_at_k(["9"], ["1", "2", "9"], 2) == 0.0


def test_recall_multi_half():
    # Row 86 style: gold 113 and 114, only 114 is in the top 10 -> 1 of 2 = 0.5
    ranked = ["165", "114", "38", "148", "1", "2", "3", "4", "5", "6", "113"]
    assert recall_at_k(["113", "114"], ranked, 10) == 0.5


def test_reciprocal_rank_first_gold_counts():
    # Gold 114 at rank 2, gold 113 at rank 11 -> the best rank is 2 -> 1/2 = 0.5
    ranked = ["165", "114", "38", "148", "1", "2", "3", "4", "5", "6", "113"]
    assert reciprocal_rank(["113", "114"], ranked) == 0.5


def test_reciprocal_rank_rank_one_and_missing():
    assert reciprocal_rank(["7"], ["7", "8"]) == 1.0
    assert reciprocal_rank(["7"], ["8", "9"]) == 0.0


def test_mrr_by_hand():
    # Three questions with gold at rank 1, rank 4 and missing:
    # MRR = (1/1 + 1/4 + 0) / 3 = 1.25 / 3 = 0.4167
    rrs = [
        reciprocal_rank(["1"], ["1", "2", "3", "4"]),
        reciprocal_rank(["4"], ["1", "2", "3", "4"]),
        reciprocal_rank(["9"], ["1", "2", "3", "4"]),
    ]
    assert round(average(rrs), 4) == 0.4167


def test_refusal_real_answer():
    # Row 8 under rrf (a wrong refusal)
    answer = (
        "The provided sections of the Labour Act do not answer this question.\n\n"
        "The nearest sections discuss who is deemed to be a labour in specific contexts, "
        "such as trainees [Section 16] or those in construction work [Section 85].\n\n"
        "This is information, not legal advice."
    )
    assert is_refusal(answer) is True


def test_not_refusal_real_answer():
    # Row 15 under rrf (a correct answer)
    answer = (
        "You can make a complaint to the Office. The Office may order the employer to pay "
        "the compensation and damages [Section 163(2)(d)].\n\nThis is information, not legal advice."
    )
    assert is_refusal(answer) is False


def test_cited_sections_real_answers():
    assert cited_sections("... deposited [Section 163(2)(d)].") == {"163"}
    # Row 86: two citations in two sentences
    answer = "... fifteen days [Section 113].\n\nIf the employer ... mediation [Section 114]."
    assert cited_sections(answer) == {"113", "114"}
    # Row 30: the same section twice is counted once
    assert cited_sections("[Section 127(1)] ... [Section 127(3)]") == {"127"}


# ---------- Step 2.1: citation forms (all real strings from saved answers, except where noted) ----------

def test_cited_plural_list_row_93():
    answer = "The nearest sections are those regarding leave entitlements for employees (Sections 40, 41, 43, 44, and 45)."
    assert cited_sections(answer) == {"40", "41", "43", "44", "45"}


def test_cited_plural_and():
    # Form named in the plan (not yet seen in saved answers)
    assert cited_sections("[Sections 29 and 31]") == {"29", "31"}
    assert cited_sections("[Sections 29, 30 and 31]") == {"29", "30", "31"}


def test_cited_two_sections_in_one_bracket():
    assert cited_sections("[Section 52(6), Section 53(6)]") == {"52", "53"}
    assert cited_sections("Section 106 and Section 107 provide information") == {"106", "107"}


def test_cited_subsections_are_not_sections():
    assert cited_sections("[Section 141 (2) and (3)]") == {"141"}
    assert cited_sections("[Section 131(4)(h)]") == {"131"}
    assert cited_sections("[Section 77(5)]") == {"77"}
    assert cited_sections("[Section 128 (1)]") == {"128"}


def test_cited_piece_labels():
    assert cited_sections("[Section 59, part 1]") == {"59"}
    assert cited_sections("[Section 45: Maternity leave, part 7 of 7]") == {"45"}


def test_cited_number_followed_by_words_is_not_a_list():
    assert cited_sections("the nearest section is Section 5, which prohibits child labour") == {"5"}
    assert cited_sections("Section 28 covers working hours, while Section 31 covers overtime") == {"28", "31"}
