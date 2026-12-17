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


def is_mixed(answer):
    # Gives an answer first and only later says the Act does not answer it
    # (row 94 in the noise-floor rerun). A real refusal says so in its first line.
    if not is_refusal(answer):
        return False
    first_line = ""
    for line in answer.split("\n"):
        if line.strip() != "":
            first_line = line
            break
    return "do not answer this question" not in first_line.lower()


def needs_review(item):
    # Flag for a human: the answer gives content (not a clean refusal) but does not cite
    # every gold section, or it answers a question the Act does not answer.
    # Catches answers that the "cited" score cannot judge, like row 94 (cites 2(m), gold 66).
    gives_content = (not is_refusal(item["answer"])) or is_mixed(item["answer"])
    if not gives_content:
        return False
    if item["type"] == "not_in_act":
        return True
    cited = cited_sections(item["answer"])
    for gold in gold_sections(item["gold"]):
        if gold not in cited:
            return True
    return False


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


def percentile(values, percent):
    # Nearest-rank percentile: sort, then take the value at position ceil(percent/100 * n).
    # p50 of [1, 2, 3, 4] = 2nd value = 2.   p95 of 100 values = the 95th smallest.
    if len(values) == 0:
        return None
    ordered = sorted(values)
    position = (percent * len(ordered) + 99) // 100   # ceil without floats
    if position < 1:
        position = 1
    return ordered[position - 1]


def cost_per_thousand_queries(input_tokens, output_tokens, thinking_tokens, price):
    # Average tokens per query -> dollars for 1,000 queries.
    # price = {"input": $ per 1M tokens, "output": $ per 1M tokens}. Thinking is billed as output.
    average_in = average(input_tokens)
    average_out = average(output_tokens) + average(thinking_tokens)
    cost_one_query = average_in * price["input"] / 1_000_000 + average_out * price["output"] / 1_000_000
    return cost_one_query * 1000


# ---------- Scoring saved answers (used by eval_answers.py and compare.py) ----------

def score_answer(item):
    # item = one saved result. For not_in_act questions, pile and cited are None.
    refused = is_refusal(item["answer"])
    if item["type"] == "not_in_act":
        return {"type": item["type"], "refused": refused, "pile": None, "cited": None}

    gold_list = gold_sections(item["gold"])
    pile = recall_at_k(gold_list, item["retrieved"], len(item["retrieved"]))
    cited = cited_sections(item["answer"])
    in_cited = 0
    for gold in gold_list:
        if gold in cited:
            in_cited = in_cited + 1
    return {"type": item["type"], "refused": refused, "pile": pile, "cited": in_cited / len(gold_list)}


def summarize_scores(scores):
    # scores = list of (question id, score_answer result), in question order
    pile_scores = []
    cited_scores = []
    wrong_refusals = []
    no_answer_total = 0
    no_answer_refused = 0
    no_answer_answered = []
    for qid, score in scores:
        if score["type"] == "not_in_act":
            no_answer_total = no_answer_total + 1
            if score["refused"]:
                no_answer_refused = no_answer_refused + 1
            else:
                no_answer_answered.append(qid)
            continue
        pile_scores.append(score["pile"])
        cited_scores.append(score["cited"])
        if score["refused"]:
            wrong_refusals.append(qid)
    return {
        "answerable": len(pile_scores),
        "in_pile": average(pile_scores),
        "cited": average(cited_scores),
        "wrong_refusals": wrong_refusals,
        "no_answer_total": no_answer_total,
        "no_answer_refused": no_answer_refused,
        "no_answer_answered": no_answer_answered,
    }


def latency_and_tokens(items):
    # items = saved results that really called Gemini (not from the cache)
    search_times = []
    rerank_times = []
    llm_times = []
    total_times = []
    input_tokens = []
    output_tokens = []
    thinking_tokens = []
    for item in items:
        search_times.append(item["search_seconds"])
        rerank_times.append(item["rerank_seconds"])
        llm_times.append(item["llm_seconds"])
        total_times.append(item["retrieve_seconds"] + item["llm_seconds"])
        if item["input_tokens"] is not None:
            input_tokens.append(item["input_tokens"])
        if item["output_tokens"] is not None:
            output_tokens.append(item["output_tokens"])
        thinking = item.get("thinking_tokens")
        if thinking is None:
            thinking = 0
        thinking_tokens.append(thinking)

    seconds = {}
    for name, values in [("fast search", search_times), ("reranker", rerank_times),
                         ("Gemini", llm_times), ("total", total_times)]:
        seconds[name] = {"p50": percentile(values, 50), "p95": percentile(values, 95)}
    return {
        "count": len(items),
        "seconds": seconds,
        "input_tokens": input_tokens,
        "output_tokens": output_tokens,
        "thinking_tokens": thinking_tokens,
    }
