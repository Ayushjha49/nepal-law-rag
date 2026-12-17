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


def test_whole_run_labels_file_name():
    from judge import whole_run_labeller
    assert whole_run_labeller("answers_gemini-3.1-flash-lite_top10_rrf") == "judge_v2_gemini-3.1-flash-lite_top10_rrf"
    assert whole_run_labeller("eval/answers_gemini-3.1-flash-lite_top10_rrf.json") == "judge_v2_gemini-3.1-flash-lite_top10_rrf"


def test_label_summary_counts_faithfulness_and_harmful():
    from label_faithfulness import label_summary
    labels = {
        "1": {"label": "Correct & supported"},
        "2": {"label": "Partly correct"},
        "3": {"label": "Faithful but wrong"},
        "4": {"label": "Correct refusal"},
        "5": {"label": "Wrong refusal"},
    }
    summary = label_summary(labels)
    assert summary["answered"] == 3          # 5 minus the two refusals
    assert summary["correct"] == 1           # faithfulness 1 of 3
    assert summary["harmful_ids"] == ["3"]
