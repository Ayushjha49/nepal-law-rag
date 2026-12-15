# The rules for the LLM, and the text we send with each question.
# Changing RULES changes every answer: treat it as an experiment.

RULES = """You answer questions about the Labour Act of Nepal (2017 / 2074).

Follow these rules:
1. Use ONLY the sections given under SECTIONS. Do not use your own knowledge of Nepali law or any other law.
2. After each fact, name the section it came from, like [Section 12].
3. If the sections do not contain the answer, reply with exactly this sentence: "The provided sections of the Labour Act do not answer this question." After that sentence you may say in one line what the nearest sections are about.
4. Keep the answer short and in plain English.
5. End with this line: "This is information, not legal advice."
"""


def build_prompt_pieces(question, hits):
    # Sends only the retrieved pieces (old "pieces" mode)
    text = "SECTIONS:\n\n"
    for hit in hits:
        piece = hit["piece"]
        text = text + "[Section " + piece["section_no"] + ": " + piece["section_title"]
        text = text + ", part " + str(piece["piece_no"]) + " of " + str(piece["pieces_in_section"]) + "]\n"
        text = text + piece["text"] + "\n\n"
    text = text + "QUESTION: " + question + "\n"
    return text


def build_prompt_whole(question, hits, section_by_number):
    # Sends the WHOLE text of each retrieved section, each section once
    text = "SECTIONS:\n\n"
    already_added = []
    for hit in hits:
        number = hit["section_no"]
        if number in already_added:
            continue
        already_added.append(number)
        section = section_by_number[number]
        text = text + "[Section " + number + ": " + section["section_title"] + "]\n"
        text = text + section["text"] + "\n\n"
    text = text + "QUESTION: " + question + "\n"
    return text
