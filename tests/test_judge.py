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


# ---------- Refusals labelled by code (17 Dec: the judge mislabelled 7 of 27 clean refusals) ----------

ROW_10_REFUSAL = ("The provided sections of the Labour Act do not answer this question. The nearest section is "
                  "Section 5, which prohibits the employment of children in any manner contrary to the law.\n\n"
                  "This is information, not legal advice.")
MIXED = ("An employer includes a labour provider [Section 2(m)].\n\n"
         "The provided sections of the Labour Act do not answer this question.")


def test_clean_refusal_labelled_by_code():
    from label_faithfulness import label_by_code
    assert label_by_code({"type": "not_in_act", "answer": ROW_10_REFUSAL}) == "Correct refusal"
    assert label_by_code({"type": "single", "answer": ROW_10_REFUSAL}) == "Wrong refusal"


def test_real_and_mixed_answers_not_labelled_by_code():
    from label_faithfulness import label_by_code
    assert label_by_code({"type": "single", "answer": "1.5 times [Section 31]."}) is None
    assert label_by_code({"type": "single", "answer": MIXED}) is None


def test_final_labels_code_beats_judge_and_mixed_goes_to_human():
    from label_faithfulness import final_labels
    results = {
        "10": {"type": "not_in_act", "answer": ROW_10_REFUSAL},
        "31": {"type": "single", "answer": "1.5 times [Section 31]."},
        "94": {"type": "single", "answer": MIXED},
        "50": {"type": "single", "answer": "Deemed accepted [Section 141]."},
    }
    judged = {
        "10": {"label": "Correct & supported", "note": "judge"},   # the 17 Dec mistake
        "31": {"label": "Correct & supported", "note": "judge"},
        "94": {"label": "Partly correct", "note": "judge"},
    }
    labels, for_human, not_judged = final_labels(results, judged, ["10", "31", "94", "50"])
    assert labels["10"]["label"] == "Correct refusal"
    assert labels["31"]["label"] == "Correct & supported"
    assert "94" not in labels and for_human == ["94"]
    assert not_judged == ["50"]


def test_spot_check_sample_is_real_answers_outside_the_25():
    import json, os
    import config, metrics
    from label_faithfulness import spot_ids, label_by_code, BASELINE_NAME
    questions = corpus.load_golden_set()
    with open(os.path.join(config.EVAL_DIR, BASELINE_NAME + ".json"), "r", encoding="utf-8") as f:
        results = json.load(f)
    ids = spot_ids(questions, results)
    assert ids == spot_ids(questions, results)      # same every time (seeded)
    assert len(ids) == 10 and len(set(ids)) == 10
    for qid in ids:
        assert qid not in sample_ids(questions)
        assert label_by_code(results[qid]) is None
        assert not metrics.is_mixed(results[qid]["answer"])


def test_rest_covers_every_real_answer_once():
    import json, os
    import config
    from label_faithfulness import rest_ids, spot_ids, label_by_code, BASELINE_NAME
    questions = corpus.load_golden_set()
    with open(os.path.join(config.EVAL_DIR, BASELINE_NAME + ".json"), "r", encoding="utf-8") as f:
        results = json.load(f)
    rest = rest_ids(questions, results)
    spot = spot_ids(questions, results)
    sample = sample_ids(questions)
    assert len(set(rest) & set(spot)) == 0 and len(set(rest) & set(sample)) == 0
    # every real answer is hand-labelled in exactly one of the three sets
    for qid in results:
        if label_by_code(results[qid]) is None:
            assert (qid in rest) + (qid in spot) + (qid in sample) == 1
