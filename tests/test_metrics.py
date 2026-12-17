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


# ---------- Step 2.2: latency and cost ----------
from metrics import percentile, cost_per_thousand_queries


def test_percentile_by_hand():
    assert percentile([4, 1, 3, 2], 50) == 2          # ceil(0.5 * 4) = 2nd smallest
    assert percentile(list(range(1, 101)), 95) == 95  # 95th smallest of 1..100
    assert percentile(list(range(1, 101)), 50) == 50
    assert percentile([7], 95) == 7
    assert percentile([], 50) is None


def test_cost_smoke_test_numbers():
    # Smoke test: 1,823 input and 44 output tokens, no thinking.
    # One query: 1823 * 0.25 / 1M + 44 * 1.50 / 1M = 0.00045575 + 0.000066 = 0.00052175 dollars
    # 1,000 queries: 0.52175 dollars
    price = {"input": 0.25, "output": 1.50}
    assert round(cost_per_thousand_queries([1823], [44], [0], price), 5) == 0.52175


def test_cost_counts_thinking_as_output():
    price = {"input": 0.0, "output": 1.0}
    # 100 output + 900 thinking = 1,000 tokens at $1 per 1M = $0.001 per query -> $1 per 1,000
    assert cost_per_thousand_queries([0], [100], [900], price) == 1.0


# ---------- Scoring saved answers ----------
from metrics import score_answer, summarize_scores, latency_and_tokens, is_mixed, needs_review


def make_item(type_name, gold, retrieved, answer):
    return {"type": type_name, "gold": gold, "retrieved": retrieved, "answer": answer}


def test_score_answer_multi_half_cited():
    # Gold 113 and 114 both in the pile; only 114 cited -> pile 1.0, cited 0.5
    item = make_item("multi", "113;114", ["165", "114", "113"], "Go to the Office [Section 114].")
    assert score_answer(item) == {"type": "multi", "refused": False, "pile": 1.0, "cited": 0.5}


def test_summary_counts_wrong_and_right_refusals():
    refusal = "The provided sections of the Labour Act do not answer this question."
    scores = [
        ("1", score_answer(make_item("single", "31", ["31"], "1.5 times [Section 31]."))),
        ("2", score_answer(make_item("single", "4", ["9"], refusal))),          # wrongly refused
        ("3", score_answer(make_item("not_in_act", "", ["9"], refusal))),       # right refusal
        ("4", score_answer(make_item("not_in_act", "", ["9"], "Yes [Section 9]."))),  # answered anyway
    ]
    summary = summarize_scores(scores)
    assert summary["answerable"] == 2
    assert summary["in_pile"] == 0.5      # (1 + 0) / 2
    assert summary["cited"] == 0.5        # (1 + 0) / 2
    assert summary["wrong_refusals"] == ["2"]
    assert summary["no_answer_refused"] == 1
    assert summary["no_answer_answered"] == ["4"]


def test_latency_and_tokens_missing_thinking_counts_as_zero():
    items = [
        {"search_seconds": 0.01, "rerank_seconds": 0.5, "llm_seconds": 2.0, "retrieve_seconds": 0.6,
         "input_tokens": 100, "output_tokens": 10, "thinking_tokens": None},
        {"search_seconds": 0.02, "rerank_seconds": 0.7, "llm_seconds": 4.0, "retrieve_seconds": 0.8,
         "input_tokens": 300, "output_tokens": 30},
    ]
    usage = latency_and_tokens(items)
    assert usage["thinking_tokens"] == [0, 0]
    assert usage["seconds"]["total"]["p50"] == 2.6   # smaller of 2.6 and 4.8
    assert usage["seconds"]["Gemini"]["p95"] == 4.0


# ---------- needs_review: answers a human must read ----------

ROW_94_RRF = ("For the purpose of this Act, the employer is any person or enterprise that employs labours, "
              "and this includes a labour provider in the case of a labour supplied pursuant to this Act "
              "[Section 2(m)].\n\nThis is information, not legal advice.")
ROW_94_RERUN = ("Under the Labour Act, an \"employer\" is defined as any person or enterprise that employs labours, "
                "and this term includes a labour provider in the case of a labour supplied pursuant to the Act "
                "[Section 2(m)].\n\nThe provided sections of the Labour Act do not answer this question. The nearest "
                "sections relate to the definition of an employer and the requirement for labour suppliers to obtain "
                "a license.\n\nThis is information, not legal advice.")
ROW_8_REFUSAL = ("The provided sections of the Labour Act do not answer this question.\n\n"
                 "The nearest sections discuss who is deemed to be a labour in specific contexts, "
                 "such as trainees [Section 16] or those in construction work [Section 85].\n\n"
                 "This is information, not legal advice.")


def test_row_94_answer_without_gold_is_flagged():
    assert needs_review(make_item("single", "66", ["2"], ROW_94_RRF)) is True


def test_row_94_mixed_answer_is_flagged():
    # Counted as a refusal by is_refusal, but it gives an answer first
    assert is_mixed(ROW_94_RERUN) is True
    assert needs_review(make_item("single", "66", ["2"], ROW_94_RERUN)) is True


def test_clean_refusal_is_not_flagged():
    # A wrong refusal is already counted in "wrongly refused"; its nearest-sections line is not an answer
    assert is_mixed(ROW_8_REFUSAL) is False
    assert needs_review(make_item("single", "2", ["16"], ROW_8_REFUSAL)) is False


def test_answer_citing_gold_is_not_flagged():
    assert needs_review(make_item("single", "31", ["31"], "1.5 times [Section 31].")) is False


def test_multi_with_one_gold_missing_is_flagged():
    assert needs_review(make_item("multi", "113;114", ["113", "114"], "Go to the Office [Section 114].")) is True


def test_no_answer_question_answered_is_flagged():
    assert needs_review(make_item("not_in_act", "", ["9"], "Yes [Section 9].")) is True
