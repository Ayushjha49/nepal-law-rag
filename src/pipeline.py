# The whole system for one question: retrieve -> build prompt -> ask the LLM.
# Used by eval_answers.py and answer.py, so both always run the same code.
#
# Answer modes (what we tested in Steps 2, 3 and 8):
#   "pieces" : top k pieces, sent as pieces
#   "whole"  : top k pieces, but the whole sections are sent
#   "unique" : one piece per section (fast search), whole sections sent
#   "rrf"    : RRF of fast search + reranker, whole sections sent (current baseline)

import time

import config
import corpus
import llm
import prompting
import retrieval

ANSWER_MODES = {
    "pieces": {"search_mode": "pieces", "whole_sections": False},
    "whole": {"search_mode": "pieces", "whole_sections": True},
    "unique": {"search_mode": "dense", "whole_sections": True},
    "rrf": {"search_mode": "rrf", "whole_sections": True},
}


class Pipeline:
    def __init__(self, retriever, section_by_number, llm=None):
        self.retriever = retriever
        self.section_by_number = section_by_number
        self.llm = llm   # can be None for a dry run

    def answer_question(self, question, mode="rrf", top_k=config.TOP_K, dry_run=False):
        # dry_run=True: retrieve and build the prompt, but do not call the LLM
        settings = ANSWER_MODES[mode]

        start = time.time()
        result = self.retriever.search(question, settings["search_mode"], top_k)
        retrieve_seconds = time.time() - start
        hits = result["hits"]

        if settings["whole_sections"]:
            prompt = prompting.build_prompt_whole(question, hits, self.section_by_number)
        else:
            prompt = prompting.build_prompt_pieces(question, hits)

        retrieved = []
        for hit in hits:
            retrieved.append(hit["section_no"])

        output = {
            "retrieved": retrieved,
            "hits": hits,
            "prompt": prompt,
            "prompt_words": len(prompt.split()),
            "retrieve_seconds": retrieve_seconds,
            "search_seconds": result["timings"]["search_seconds"],
            "rerank_seconds": result["timings"]["rerank_seconds"],
            "answer": None,
            "input_tokens": None,
            "output_tokens": None,
            "thinking_tokens": None,
            "llm_seconds": None,
            "from_cache": None,
        }
        if dry_run:
            return output

        reply = self.llm.ask(prompt, prompting.RULES)
        output["answer"] = reply["text"]
        output["input_tokens"] = reply["input_tokens"]
        output["output_tokens"] = reply["output_tokens"]
        output["thinking_tokens"] = reply["thinking_tokens"]
        output["llm_seconds"] = reply["llm_seconds"]
        output["from_cache"] = reply["from_cache"]
        return output


def load_pipeline(mode, llm_model_name=config.LLM_MODEL_NAME, dry_run=False, use_cache=True, temperature=None):
    # Loads data, models and (unless dry run) the Gemini client
    use_reranker = ANSWER_MODES[mode]["search_mode"] in ["rerank", "rrf"]
    retriever = retrieval.load_retriever(use_reranker)
    section_by_number = corpus.section_lookup(corpus.load_sections())
    gemini = None
    if not dry_run:
        gemini = llm.GeminiLLM(llm_model_name, temperature=temperature, use_cache=use_cache)
    return Pipeline(retriever, section_by_number, gemini)
