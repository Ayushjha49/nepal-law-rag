# The prompt for a fixed input must match this expected text exactly.
# If a change to prompting.py breaks these, it changes what Gemini sees.

from metrics import is_refusal
from prompting import RULES, build_prompt_pieces, build_prompt_whole

SECTION_31 = {"section_no": "31", "section_title": "Overtime", "text": "31. Overtime: (1) Pay is 1.5 times."}
SECTION_32 = {"section_no": "32", "section_title": "Leave", "text": "32. Leave: (1) Rest."}
SECTION_BY_NUMBER = {"31": SECTION_31, "32": SECTION_32}

PIECE_31_PART_2 = {"section_no": "31", "section_title": "Overtime", "piece_no": 2,
                   "pieces_in_section": 3, "text": "(2) Managers may get other benefits."}


def test_whole_prompt_exact_text_and_each_section_once():
    hits = [
        {"section_no": "31", "piece": PIECE_31_PART_2, "score": 0.9},
        {"section_no": "31", "piece": PIECE_31_PART_2, "score": 0.8},
        {"section_no": "32", "piece": None, "score": 0.7},
    ]
    expected = (
        "SECTIONS:\n\n"
        "[Section 31: Overtime]\n31. Overtime: (1) Pay is 1.5 times.\n\n"
        "[Section 32: Leave]\n32. Leave: (1) Rest.\n\n"
        "QUESTION: How much overtime pay?\n"
    )
    assert build_prompt_whole("How much overtime pay?", hits, SECTION_BY_NUMBER) == expected


def test_pieces_prompt_exact_text():
    hits = [{"section_no": "31", "piece": PIECE_31_PART_2, "score": 0.9}]
    expected = (
        "SECTIONS:\n\n"
        "[Section 31: Overtime, part 2 of 3]\n(2) Managers may get other benefits.\n\n"
        "QUESTION: Do managers get overtime?\n"
    )
    assert build_prompt_pieces("Do managers get overtime?", hits) == expected


def test_rules_refusal_sentence_is_detected_by_metrics():
    # The exact refusal sentence in the rules must be what is_refusal looks for
    sentence = "The provided sections of the Labour Act do not answer this question."
    assert sentence in RULES
    assert is_refusal(sentence)
    assert "This is information, not legal advice." in RULES
