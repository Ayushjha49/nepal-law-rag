# All paths, model names and numbers used by the pipeline, in one place.
# Paths are built from the project folder, so scripts and tests work from any folder.

import os

PROJECT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def project_path(relative_path):
    return os.path.join(PROJECT_DIR, relative_path)


# ---------- Data ----------
GOLDEN_PATH = project_path("eval/golden_set_draft.csv")
PIECES_PATH = project_path("data/clean/labour_act_2074_pieces.json")
SECTIONS_PATH = project_path("data/clean/labour_act_2074_ready.json")
VECTORS_PATH = project_path("data/index/labour_act_pieces_embeddings.npy")
EVAL_DIR = project_path("eval")
LLM_CACHE_PATH = project_path("eval/llm_cache.json")

# ---------- Search ----------
EMBED_MODEL_NAME = "BAAI/bge-small-en-v1.5"
QUERY_INSTRUCTION = "Represent this sentence for searching relevant passages: "
RERANKER_NAME = "BAAI/bge-reranker-base"   # the ONLY place the reranker is named
RERANK_CANDIDATES = 50   # pieces from the fast search that the reranker re-sorts
RRF_CONSTANT = 60        # the k in 1 / (k + rank)
SEARCH_DEPTH = 30        # pieces looked at when picking one piece per section (dense mode)
TOP_K = 10               # sections given to the LLM

# ---------- LLM ----------
LLM_MODEL_NAME = "gemini-3.1-flash-lite"
RETRY_WAITS_SECONDS = [60, 120, 240, 480]   # waits after a 503: 1, 2, 4, 8 minutes
PAUSE_BETWEEN_QUESTIONS_SECONDS = 5        # free tier: 15 requests per minute, so at least 4 s apart
RATE_LIMIT_WAIT_SECONDS = 60               # after a per-minute 429: wait once, try once more

# Published paid price, standard tier, USD per 1 million tokens (we use the free tier,
# so this is what the same traffic WOULD cost). Thinking tokens are billed as output.
# Source: ai.google.dev/gemini-api/docs/pricing, checked 15 Dec 2026.
PRICE_PER_MILLION = {
    "gemini-3.1-flash-lite": {"input": 0.25, "output": 1.50},
}
