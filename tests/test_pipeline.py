# pipeline.answer_question with toy data, a fake retriever and a fake LLM.

from pipeline import Pipeline
from prompting import RULES

SECTION_BY_NUMBER = {
    "31": {"section_no": "31", "section_title": "Overtime", "text": "31. Overtime pay is 1.5 times."},
    "40": {"section_no": "40", "section_title": "Weekly leave", "text": "40. One day a week."},
}


class FakeRetriever:
    def __init__(self):
        self.modes_asked = []

    def search(self, question, mode, top_k):
        self.modes_asked.append(mode)
        hits = [
            {"section_no": "31", "piece": None, "score": 0.03},
            {"section_no": "40", "piece": None, "score": 0.02},
        ]
        return {"hits": hits[:top_k], "all_sections": ["31", "40"], "best_dense_score": 0.8,
                "timings": {"search_seconds": 0.01, "rerank_seconds": 0.0}}


class FakeLLM:
    def __init__(self):
        self.prompts = []

    def ask(self, prompt, system_instruction):
        assert system_instruction == RULES
        self.prompts.append(prompt)
        return {"text": "1.5 times [Section 31].", "input_tokens": 50, "output_tokens": 8, "thinking_tokens": 0,
                "llm_seconds": 0.1, "from_cache": False}


def test_dry_run_builds_prompt_without_llm():
    pipe = Pipeline(FakeRetriever(), SECTION_BY_NUMBER, llm=None)
    output = pipe.answer_question("Overtime pay?", "rrf", top_k=2, dry_run=True)
    assert output["answer"] is None
    assert output["retrieved"] == ["31", "40"]
    assert "[Section 40: Weekly leave]" in output["prompt"]
    assert output["prompt_words"] == len(output["prompt"].split())


def test_full_run_passes_prompt_to_llm():
    fake_llm = FakeLLM()
    pipe = Pipeline(FakeRetriever(), SECTION_BY_NUMBER, llm=fake_llm)
    output = pipe.answer_question("Overtime pay?", "rrf", top_k=1)
    assert output["answer"] == "1.5 times [Section 31]."
    assert output["input_tokens"] == 50
    assert fake_llm.prompts[0] == output["prompt"]
    assert "Weekly leave" not in output["prompt"]   # top_k=1


def test_answer_modes_map_to_search_modes():
    retriever = FakeRetriever()
    pipe = Pipeline(retriever, SECTION_BY_NUMBER)
    for mode in ["whole", "unique", "rrf"]:
        pipe.answer_question("q", mode, top_k=2, dry_run=True)
    assert retriever.modes_asked == ["pieces", "dense", "rrf"]
