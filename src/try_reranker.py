import csv
import json
import sys
import numpy as np
from sentence_transformers import SentenceTransformer, CrossEncoder

# Try-out: does a reranker move the right section higher?
# Usage: python src/try_reranker.py 15 75 86 94 1 18 62 97

golden_path = "eval/golden_set_draft.csv"
pieces_path = "data/clean/labour_act_2074_pieces.json"
vectors_path = "data/index/labour_act_pieces_embeddings.npy"
embed_model_name = "BAAI/bge-small-en-v1.5"
query_instruction = "Represent this sentence for searching relevant passages: "
reranker_name = "cross-encoder/ms-marco-MiniLM-L-6-v2"
candidates = 50      # how many pieces the fast search hands to the reranker
show_top = 10        # how many different sections to print after reranking

if len(sys.argv) < 2:
    print("Give question ids, for example: python src/try_reranker.py 15 75 86 94")
    sys.exit()

wanted_ids = sys.argv[1:]

with open(pieces_path, "r", encoding="utf-8") as f:
    pieces = json.load(f)
vectors = np.load(vectors_path)
embed_model = SentenceTransformer(embed_model_name)
reranker = CrossEncoder(reranker_name)

questions = {}
with open(golden_path, "r", encoding="utf-8", newline="") as f:
    reader = csv.DictReader(f)
    for row in reader:
        questions[row["id"]] = row


def sections_in_order(piece_list):
    # Keep each section once, in the order its first piece appears
    sections = []
    for piece in piece_list:
        if piece["section_no"] not in sections:
            sections.append(piece["section_no"])
    return sections


def rank_text(section_no, sections):
    if section_no in sections:
        return "rank " + str(sections.index(section_no) + 1)
    return "not in the top " + str(candidates) + " pieces"


for qid in wanted_ids:
    row = questions[qid]
    question = row["question"]

    # Stage 1: fast search, top 50 pieces
    question_vector = embed_model.encode(query_instruction + question, normalize_embeddings=True)
    scores = vectors @ question_vector
    best_positions = np.argsort(scores)[::-1][:candidates]
    fast_pieces = []
    for position in best_positions:
        fast_pieces.append(pieces[position])

    # Stage 2: the reranker reads the question and each piece together
    pairs = []
    for piece in fast_pieces:
        pairs.append([question, piece["text_for_embedding"]])
    rerank_scores = reranker.predict(pairs)

    # Sort the 50 pieces by the reranker score, best first
    order = np.argsort(rerank_scores)[::-1]
    reranked_pieces = []
    for index in order:
        reranked_pieces.append(fast_pieces[index])

    before = sections_in_order(fast_pieces)
    after = sections_in_order(reranked_pieces)

    print("=" * 70)
    print("Question", qid, "(" + row["type"] + "):", question)
    if row["gold_sections"].strip() == "":
        print("   (no gold section: this is a not_in_act question)")
    else:
        for gold in row["gold_sections"].split(";"):
            gold = gold.strip()
            print("   Section", gold.ljust(4), "| before:", rank_text(gold, before), "| after:", rank_text(gold, after))
    print("   Top", show_top, "sections after reranking:", after[:show_top])
