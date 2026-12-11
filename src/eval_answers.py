import csv
import json
import os
import re
import sys
import time
import numpy as np
from dotenv import load_dotenv
from google import genai
from google.genai import types
from sentence_transformers import SentenceTransformer, CrossEncoder

if len(sys.argv) < 2:
    print("Please give the number of pieces, for example: python src/eval_answers.py 5")
    sys.exit()

top_k = int(sys.argv[1])

# ---------- Settings ----------
golden_path = "eval/golden_set_draft.csv"
pieces_path = "data/clean/labour_act_2074_pieces.json"
vectors_path = "data/index/labour_act_pieces_embeddings.npy"
embed_model_name = "BAAI/bge-small-en-v1.5"
query_instruction = "Represent this sentence for searching relevant passages: "
llm_model_name = "gemini-3.5-flash"
if len(sys.argv) > 2:
    llm_model_name = sys.argv[2]
pause_seconds = 5
results_path = "eval/answers_" + llm_model_name + "_top" + str(top_k) + ".json"
sections_path = "data/clean/labour_act_2074_ready.json"
send_whole = False
if len(sys.argv) > 3 and sys.argv[3] == "whole":
    send_whole = True
    results_path = "eval/answers_" + llm_model_name + "_top" + str(top_k) + "_whole.json"
one_per_section = False
if len(sys.argv) > 3 and sys.argv[3] == "unique":
    send_whole = True
    one_per_section = True
    results_path = "eval/answers_" + llm_model_name + "_top" + str(top_k) + "_unique.json"
search_depth = 30
use_rrf = False
if len(sys.argv) > 3 and sys.argv[3] == "rrf":
    send_whole = True
    use_rrf = True
    results_path = "eval/answers_" + llm_model_name + "_top" + str(top_k) + "_rrf.json"
reranker_name = "BAAI/bge-reranker-base"
rerank_candidates = 50   # pieces from the fast search that the reranker re-sorts
rrf_constant = 60

rules = """You answer questions about the Labour Act of Nepal (2017 / 2074).

Follow these rules:
1. Use ONLY the sections given under SECTIONS. Do not use your own knowledge of Nepali law or any other law.
2. After each fact, name the section it came from, like [Section 12].
3. If the sections do not contain the answer, reply with exactly this sentence: "The provided sections of the Labour Act do not answer this question." After that sentence you may say in one line what the nearest sections are about.
4. Keep the answer short and in plain English.
5. End with this line: "This is information, not legal advice."
"""

# ---------- Load everything ----------
load_dotenv()
api_key = os.getenv("GEMINI_API_KEY")
if api_key is None:
    print("No key found. Check your .env file.")
    sys.exit()

client = genai.Client(api_key=api_key)

with open(pieces_path, "r", encoding="utf-8") as f:
    pieces = json.load(f)
vectors = np.load(vectors_path)
with open(sections_path, "r", encoding="utf-8") as f:
    sections = json.load(f)
section_by_number = {}
for section in sections:
    section_by_number[section["section_no"]] = section
embed_model = SentenceTransformer(embed_model_name)
if use_rrf:
    reranker = CrossEncoder(reranker_name)

questions = []
with open(golden_path, "r", encoding="utf-8", newline="") as f:
    reader = csv.DictReader(f)
    for row in reader:
        questions.append(row)

# Load answers saved by an earlier run, so we do not repeat them
results = {}
if os.path.exists(results_path):
    with open(results_path, "r", encoding="utf-8") as f:
        results = json.load(f)


# ---------- The three parts of the system ----------
def find_pieces(question):
    question_vector = embed_model.encode(query_instruction + question, normalize_embeddings=True)
    scores = vectors @ question_vector
    best_positions = np.argsort(scores)[::-1][:top_k]
    found = []
    for position in best_positions:
        found.append((pieces[position], float(scores[position])))
    return found


def find_pieces_unique(question):
    question_vector = embed_model.encode(query_instruction + question, normalize_embeddings=True)
    scores = vectors @ question_vector
    best_positions = np.argsort(scores)[::-1][:search_depth]
    found = []
    sections_seen = []
    for position in best_positions:
        piece = pieces[position]
        if piece["section_no"] in sections_seen:
            continue
        sections_seen.append(piece["section_no"])
        found.append((piece, float(scores[position])))
        if len(found) == top_k:
            break
    return found


def find_sections_rrf(question):
    question_vector = embed_model.encode(query_instruction + question, normalize_embeddings=True)
    scores = vectors @ question_vector
    fast_order = np.argsort(scores)[::-1]

    # List 1: fast search, each section once, over ALL pieces.
    # Also remember one piece per section (its best piece), to return later.
    fast_sections = []
    piece_for_section = {}
    for position in fast_order:
        section = pieces[position]["section_no"]
        if section not in fast_sections:
            fast_sections.append(section)
            piece_for_section[section] = pieces[position]

    # List 2: the reranker re-sorts the top 50 pieces, each section once
    candidate_positions = fast_order[:rerank_candidates]
    pairs = []
    for position in candidate_positions:
        pairs.append([question, pieces[position]["text_for_embedding"]])
    rerank_scores = reranker.predict(pairs)
    rerank_order = np.argsort(rerank_scores)[::-1]
    rerank_sections = []
    for index in rerank_order:
        section = pieces[candidate_positions[index]]["section_no"]
        if section not in rerank_sections:
            rerank_sections.append(section)

    # RRF: each section gets 1/(60 + rank) from every list it appears in
    fused_score = {}
    for rank_index in range(len(fast_sections)):
        section = fast_sections[rank_index]
        fused_score[section] = 1.0 / (rrf_constant + rank_index + 1)
    for rank_index in range(len(rerank_sections)):
        section = rerank_sections[rank_index]
        fused_score[section] = fused_score[section] + 1.0 / (rrf_constant + rank_index + 1)
    fused_sections = sorted(fused_score, key=fused_score.get, reverse=True)

    found = []
    for section in fused_sections[:top_k]:
        found.append((piece_for_section[section], fused_score[section]))
    return found


def build_prompt(question, found):
    text = "SECTIONS:\n\n"
    for piece, score in found:
        text = text + "[Section " + piece["section_no"] + ": " + piece["section_title"]
        text = text + ", part " + str(piece["piece_no"]) + " of " + str(piece["pieces_in_section"]) + "]\n"
        text = text + piece["text"] + "\n\n"
    text = text + "QUESTION: " + question + "\n"
    return text


def build_prompt_whole(question, found):
    text = "SECTIONS:\n\n"
    already_added = []
    for piece, score in found:
        number = piece["section_no"]
        if number in already_added:
            continue
        already_added.append(number)
        section = section_by_number[number]
        text = text + "[Section " + number + ": " + section["section_title"] + "]\n"
        text = text + section["text"] + "\n\n"
    text = text + "QUESTION: " + question + "\n"
    return text


retry_waits_seconds = [60, 120, 240, 480]   # 1, 2, 4, 8 minutes


def ask_llm(prompt):
    for attempt in range(len(retry_waits_seconds) + 1):
        try:
            response = client.models.generate_content(
                model=llm_model_name,
                contents=prompt,
                config=types.GenerateContentConfig(system_instruction=rules),
            )
            return response.text
        except Exception as error:
            server_busy = "503" in str(error) or "UNAVAILABLE" in str(error)
            last_try = attempt == len(retry_waits_seconds)
            if not server_busy or last_try:
                raise error
            wait = retry_waits_seconds[attempt]
            print("   server busy, waiting", wait // 60, "minute(s), then trying again")
            time.sleep(wait)


# ---------- Run the questions ----------
print("Using top_k =", top_k, "| whole sections:", send_whole, "| one per section:", one_per_section, "| rrf:", use_rrf, "| already done:", len(results), "of", len(questions))

for row in questions:
    qid = row["id"]
    if qid in results:
        continue

    if use_rrf:
        found = find_sections_rrf(row["question"])
    elif one_per_section:
        found = find_pieces_unique(row["question"])
    else:
        found = find_pieces(row["question"])
    retrieved = []
    for piece, score in found:
        retrieved.append(piece["section_no"])

    if send_whole:
        prompt = build_prompt_whole(row["question"], found)
    else:
        prompt = build_prompt(row["question"], found)

    try:
        answer = ask_llm(prompt)
    except Exception as error:
        print("")
        print("Stopped at question", qid, "because the LLM call failed:")
        print(error)
        print("Run the same command again later, and it will continue from here.")
        break

    if answer is None:
        answer = ""

    results[qid] = {
        "question": row["question"],
        "type": row["type"],
        "gold": row["gold_sections"],
        "retrieved": retrieved,
        "answer": answer,
        "prompt_words": len(prompt.split()),
    }
    with open(results_path, "w", encoding="utf-8") as f:
        json.dump(results, f, ensure_ascii=False, indent=2)

    print("done question", qid)
    time.sleep(pause_seconds)


# ---------- Mark the answers ----------
def is_refusal(answer):
    return "do not answer this question" in answer.lower()


def cited_sections(answer):
    numbers = re.findall(r"Sections?\s+(\d+)", answer)
    return set(numbers)


def average(numbers):
    if len(numbers) == 0:
        return 0.0
    return sum(numbers) / len(numbers)


print("")
print("id | type       | gold in pile | gold cited | refused")
print("-" * 60)

pile_scores = []
cited_scores = []
wrong_refusals = []
no_answer_total = 0
no_answer_refused = 0
no_answer_answered = []

for row in questions:
    qid = row["id"]
    if qid not in results:
        continue

    item = results[qid]
    refused = is_refusal(item["answer"])
    cited = cited_sections(item["answer"])

    if item["type"] == "not_in_act":
        no_answer_total = no_answer_total + 1
        if refused:
            no_answer_refused = no_answer_refused + 1
        else:
            no_answer_answered.append(qid)
        print(qid.ljust(2), "|", item["type"].ljust(10), "|      -       |     -      |", refused)
        continue

    gold_list = item["gold"].split(";")
    in_pile = 0
    in_cited = 0
    for gold in gold_list:
        gold = gold.strip()
        if gold in item["retrieved"]:
            in_pile = in_pile + 1
        if gold in cited:
            in_cited = in_cited + 1

    pile_fraction = in_pile / len(gold_list)
    cited_fraction = in_cited / len(gold_list)
    pile_scores.append(pile_fraction)
    cited_scores.append(cited_fraction)
    if refused:
        wrong_refusals.append(qid)

    print(
        qid.ljust(2), "|", item["type"].ljust(10), "|",
        str(round(pile_fraction, 2)).ljust(12), "|",
        str(round(cited_fraction, 2)).ljust(10), "|", refused
    )

print("")
print("=" * 60)
print("SUMMARY with top_k =", top_k)
print("Questions that have an answer in the Act:", len(pile_scores))
print("   Right section was in the pile :", round(average(pile_scores), 3))
print("   Right section was cited       :", round(average(cited_scores), 3))
print("   Wrongly refused               :", len(wrong_refusals), wrong_refusals)
print("Questions with NO answer in the Act:", no_answer_total)
print("   Refused correctly             :", no_answer_refused, "of", no_answer_total)
print("   Answered anyway (check these) :", no_answer_answered)

prompt_word_counts = []
for row in questions:
    qid = row["id"]
    if qid in results and "prompt_words" in results[qid]:
        prompt_word_counts.append(results[qid]["prompt_words"])
if len(prompt_word_counts) > 0:
    print("Average prompt length (words)    :", round(average(prompt_word_counts)))