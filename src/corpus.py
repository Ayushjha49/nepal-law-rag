# Loads the processed Labour Act data and the golden set.
# Later (Stage 5) this gets a per-Act setting.

import csv
import json
import numpy as np

import config


def load_pieces():
    with open(config.PIECES_PATH, "r", encoding="utf-8") as f:
        return json.load(f)


def load_sections():
    with open(config.SECTIONS_PATH, "r", encoding="utf-8") as f:
        return json.load(f)


def load_vectors():
    return np.load(config.VECTORS_PATH)


def section_lookup(sections):
    # {"42": {...section 42...}, ...}
    by_number = {}
    for section in sections:
        by_number[section["section_no"]] = section
    return by_number


def load_golden_set():
    questions = []
    with open(config.GOLDEN_PATH, "r", encoding="utf-8", newline="") as f:
        reader = csv.DictReader(f)
        for row in reader:
            questions.append(row)
    return questions
