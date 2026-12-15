# Reading the judge's reply, and the fixed labelling sample. No Gemini calls.

import corpus
from judge import parse_label
from label_faithfulness import sample_ids, FIXED_IDS


def test_parse_label_normal_reply():
    label, reason = parse_label("LABEL: 5\nREASON: Quotes 2(m) but Section 66 applies.")
    assert label == "Faithful but wrong"
    assert reason == "Quotes 2(m) but Section 66 applies."


def test_parse_label_unreadable_reply():
    label, reason = parse_label("I think this answer is mostly fine.")
    assert label is None


def test_sample_is_fixed_and_balanced():
    questions = corpus.load_golden_set()
    ids = sample_ids(questions)
    assert ids == sample_ids(questions)        # same every time (seeded)
    assert len(ids) == 25 and len(set(ids)) == 25
    assert ids[:7] == FIXED_IDS
    types = {}
    for row in questions:
        types[row["id"]] = row["type"]
    counts = {"single": 0, "multi": 0, "not_in_act": 0}
    for qid in ids:
        counts[types[qid]] = counts[types[qid]] + 1
    assert counts == {"single": 15, "multi": 5, "not_in_act": 5}
