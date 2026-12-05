import os
import json
import numpy as np
from dotenv import load_dotenv
from google import genai
from google.genai import types
from sentence_transformers import SentenceTransformer

# ---------- Settings ----------
chunks_path = "data/clean/labour_act_2074_pieces.json"
vectors_path = "data/index/labour_act_pieces_embeddings.npy"
embed_model_name = "BAAI/bge-small-en-v1.5"
query_instruction = "Represent this sentence for searching relevant passages: "
llm_model_name = "gemini-3.5-flash"
top_k = 10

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
    raise SystemExit

client = genai.Client(api_key=api_key)

with open(chunks_path, "r", encoding="utf-8") as f:
    chunks = json.load(f)
vectors = np.load(vectors_path)
embed_model = SentenceTransformer(embed_model_name)


# ---------- Part 1: search ----------
def find_sections(question):
    question_vector = embed_model.encode(query_instruction + question, normalize_embeddings=True)
    scores = vectors @ question_vector
    best_positions = np.argsort(scores)[::-1][:top_k]

    found = []
    for position in best_positions:
        found.append((chunks[position], float(scores[position])))
    return found


# ---------- Part 2: build the message for the LLM ----------
def build_prompt(question, found):
    text = "SECTIONS:\n\n"
    for chunk, score in found:
        text = text + "[Section " + chunk["section_no"] + ": " + chunk["section_title"] + ", part " + str(chunk["piece_no"]) + " of " + str(chunk["pieces_in_section"]) + "]\n"
        text = text + chunk["text"] + "\n\n"
    text = text + "QUESTION: " + question + "\n"
    return text


# ---------- Part 3: ask Gemini ----------
def ask_llm(prompt):
    response = client.models.generate_content(
        model=llm_model_name,
        contents=prompt,
        config=types.GenerateContentConfig(system_instruction=rules),
    )
    return response.text


# ---------- The question loop ----------
print("Ready. Using", llm_model_name)
print("Type a question and press Enter. Type q to quit.")

while True:
    question = input("\nQuestion: ")
    if question.strip() == "q":
        break
    if question.strip() == "":
        continue

    found = find_sections(question)
    prompt = build_prompt(question, found)

    try:
        answer = ask_llm(prompt)
    except Exception as error:
        print("")
        print("The LLM call failed:")
        print(error)
        continue

    print("")
    print("ANSWER:")
    print(answer)

    print("")
    print("Sections that were given to the LLM:")
    for chunk, score in found:
        print("  Section", chunk["section_no"], "part", chunk["piece_no"], "|", chunk["section_title"], "| score", round(score, 3))