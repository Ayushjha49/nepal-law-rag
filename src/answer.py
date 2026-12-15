# Ask the Labour Act questions in the terminal.
# Uses the same pipeline as eval_answers.py (RRF, whole sections, top 10).
#
# Usage:
#   python src/answer.py        ask Gemini
#   python src/answer.py dry    no Gemini: only show which sections would be sent

import sys

import config
import pipeline

mode = "rrf"
dry_run = len(sys.argv) > 1 and sys.argv[1] == "dry"

system = pipeline.load_pipeline(mode, config.LLM_MODEL_NAME, dry_run=dry_run)

if dry_run:
    print("Ready (dry run: no Gemini call).")
else:
    print("Ready. Using", config.LLM_MODEL_NAME)
print("Type a question and press Enter. Type q to quit.")

while True:
    try:
        question = input("\nQuestion: ")
    except EOFError:
        break
    if question.strip() == "q":
        break
    if question.strip() == "":
        continue

    try:
        output = system.answer_question(question, mode, config.TOP_K, dry_run=dry_run)
    except Exception as error:
        print("")
        print("The LLM call failed:")
        print(error)
        continue

    if not dry_run:
        print("")
        print("ANSWER:")
        print(output["answer"])

    print("")
    print("Sections that were given to the LLM (" + str(output["prompt_words"]) + " words):")
    for hit in output["hits"]:
        number = hit["section_no"]
        title = system.section_by_number[number]["section_title"]
        print("  Section", number, "|", title, "| score", round(hit["score"], 4))
