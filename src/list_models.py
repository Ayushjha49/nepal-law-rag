import os
from dotenv import load_dotenv
from google import genai

# Read the key from the .env file
load_dotenv()
api_key = os.getenv("GEMINI_API_KEY")

if api_key is None:
    print("No key found. Check that .env is in the top folder and has the line GEMINI_API_KEY=...")
    raise SystemExit

print("Key found. Its length is", len(api_key), "characters")

client = genai.Client(api_key=api_key)

print("Models your key can use:")
for model in client.models.list():
    print("  ", model.name)