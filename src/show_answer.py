import json
import sys

model_name = "gemini-3.1-flash-lite"
top_k = "5"
path = "eval/answers_" + model_name + "_top" + top_k + ".json"

if len(sys.argv) < 2:
    print("Give a question number, for example: python src/show_answer.py 30")
    sys.exit()

with open(path, "r", encoding="utf-8") as f:
    results = json.load(f)

item = results[sys.argv[1]]
print("Question :", item["question"])
print("Gold     :", item["gold"])
print("Sections in the pile:", item["retrieved"])
print("")
print(item["answer"])