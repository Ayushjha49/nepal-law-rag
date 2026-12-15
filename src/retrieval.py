# Finding the right sections for a question.
#
# Search modes:
#   "pieces" : fast search, top k pieces (a section can appear more than once)
#   "dense"  : fast search, one piece per section, top k sections
#   "rerank" : fast search top 50 pieces, re-sorted by the reranker, top k sections
#   "rrf"    : fast search and reranker lists fused with RRF, top k sections
#
# Every mode returns the same shape:
#   {"hits": [{"section_no", "piece", "score"}, ...],   the top k
#    "all_sections": [...],                             the full section ranking (for the recall curve)
#    "best_dense_score": float,                        best fast-search score (any mode)
#    "timings": {"search_seconds", "rerank_seconds"}}  embedding + dot product, and reranker

import time

import numpy as np

import config
import corpus

SEARCH_MODES = ["pieces", "dense", "rerank", "rrf"]


def load_embed_model():
    # Imported here, not at the top of the file, so the tests of the small
    # functions below do not have to load the heavy sentence_transformers library.
    from sentence_transformers import SentenceTransformer
    return SentenceTransformer(config.EMBED_MODEL_NAME)


def load_reranker(name=config.RERANKER_NAME):
    from sentence_transformers import CrossEncoder
    return CrossEncoder(name)


def sections_in_order(positions, pieces):
    # Walk down a list of piece positions and keep each section once, in order
    sections = []
    for position in positions:
        section = pieces[position]["section_no"]
        if section not in sections:
            sections.append(section)
    return sections


def rrf_fuse(ranked_lists, constant=config.RRF_CONSTANT):
    # Each section gets 1 / (constant + rank) from every list it appears in.
    # Returns [(section, score), ...], highest score first.
    # On a tie, the section seen first (first list first) stays in front.
    fused_score = {}
    for ranked in ranked_lists:
        for rank_index in range(len(ranked)):
            section = ranked[rank_index]
            if section not in fused_score:
                fused_score[section] = 0.0
            fused_score[section] = fused_score[section] + 1.0 / (constant + rank_index + 1)

    fused_sections = sorted(fused_score, key=fused_score.get, reverse=True)
    result = []
    for section in fused_sections:
        result.append((section, fused_score[section]))
    return result


class Retriever:
    def __init__(self, pieces, vectors, embed_model, reranker=None):
        self.pieces = pieces
        self.vectors = vectors
        self.embed_model = embed_model
        self.reranker = reranker

    def dense_scores(self, question):
        question_vector = self.embed_model.encode(config.QUERY_INSTRUCTION + question, normalize_embeddings=True)
        return self.vectors @ question_vector

    def rerank(self, question, candidate_positions):
        # The reranker reads the question and each piece together.
        # Returns the piece positions sorted by its score (best first), and those scores.
        pairs = []
        for position in candidate_positions:
            pairs.append([question, self.pieces[position]["text_for_embedding"]])
        rerank_scores = self.reranker.predict(pairs)
        order = np.argsort(rerank_scores)[::-1]
        positions = []
        scores = []
        for index in order:
            positions.append(candidate_positions[index])
            scores.append(float(rerank_scores[index]))
        return positions, scores

    def one_hit_per_section(self, positions, scores, top_k):
        # Go down the positions and keep the first (best) piece of each section
        hits = []
        sections_seen = []
        for i in range(len(positions)):
            piece = self.pieces[positions[i]]
            if piece["section_no"] in sections_seen:
                continue
            sections_seen.append(piece["section_no"])
            hits.append({"section_no": piece["section_no"], "piece": piece, "score": scores[i]})
            if len(hits) == top_k:
                break
        return hits

    def search(self, question, mode, top_k=config.TOP_K):
        if mode not in SEARCH_MODES:
            raise ValueError("Unknown search mode: " + mode)
        if mode in ["rerank", "rrf"] and self.reranker is None:
            raise ValueError("Mode " + mode + " needs a reranker")

        start = time.time()
        scores = self.dense_scores(question)
        order = np.argsort(scores)[::-1]
        search_seconds = time.time() - start
        best_dense_score = float(scores[order[0]])
        rerank_seconds = 0.0

        if mode == "pieces":
            hits = []
            for position in order[:top_k]:
                piece = self.pieces[position]
                hits.append({"section_no": piece["section_no"], "piece": piece, "score": float(scores[position])})
            all_sections = sections_in_order(order, self.pieces)

        elif mode == "dense":
            depth_positions = order[:config.SEARCH_DEPTH]
            depth_scores = []
            for position in depth_positions:
                depth_scores.append(float(scores[position]))
            hits = self.one_hit_per_section(depth_positions, depth_scores, top_k)
            all_sections = sections_in_order(order, self.pieces)

        elif mode == "rerank":
            candidates = order[:config.RERANK_CANDIDATES]
            start = time.time()
            reranked_positions, rerank_scores = self.rerank(question, candidates)
            rerank_seconds = time.time() - start
            hits = self.one_hit_per_section(reranked_positions, rerank_scores, top_k)
            # Only the 50 reranked pieces have a reranker order
            all_sections = sections_in_order(reranked_positions, self.pieces)

        else:  # rrf
            # List 1: fast search over ALL pieces, each section once.
            # Also remember each section's best piece, to return later.
            fast_sections = []
            piece_for_section = {}
            for position in order:
                section = self.pieces[position]["section_no"]
                if section not in fast_sections:
                    fast_sections.append(section)
                    piece_for_section[section] = self.pieces[position]

            # List 2: reranker order of the top 50 pieces, each section once
            candidates = order[:config.RERANK_CANDIDATES]
            start = time.time()
            reranked_positions, rerank_scores = self.rerank(question, candidates)
            rerank_seconds = time.time() - start
            rerank_sections = sections_in_order(reranked_positions, self.pieces)

            fused = rrf_fuse([fast_sections, rerank_sections])
            hits = []
            for section, fused_score in fused[:top_k]:
                hits.append({"section_no": section, "piece": piece_for_section[section], "score": fused_score})
            all_sections = []
            for section, fused_score in fused:
                all_sections.append(section)

        timings = {"search_seconds": search_seconds, "rerank_seconds": rerank_seconds}
        return {"hits": hits, "all_sections": all_sections, "best_dense_score": best_dense_score,
                "timings": timings}


def load_retriever(use_reranker, reranker_name=config.RERANKER_NAME):
    # Loads data and models once. Used by the eval scripts and the app.
    pieces = corpus.load_pieces()
    vectors = corpus.load_vectors()
    embed_model = load_embed_model()
    reranker = None
    if use_reranker:
        reranker = load_reranker(reranker_name)
    return Retriever(pieces, vectors, embed_model, reranker)
