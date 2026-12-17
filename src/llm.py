# Calling Gemini: retries on 503 with growing waits, a response cache,
# and timing / token counts for every call.
#
# The cache is a JSON file keyed by everything that can change the answer:
# model, temperature, rules and prompt. Asking the same thing twice costs
# nothing the second time. Turn it off to measure noise.

import hashlib
import json
import os
import time

import config


def is_server_busy(error):
    text = str(error)
    return "503" in text or "UNAVAILABLE" in text


def is_rate_limited(error):
    text = str(error)
    return "429" in text or "RESOURCE_EXHAUSTED" in text


def is_daily_quota(error):
    # Gemini names the quota that ran out, e.g. "...RequestsPerDayPerProjectPerModel-FreeTier"
    return "PerDay" in str(error)


def call_with_backoff(call, waits=config.RETRY_WAITS_SECONDS, sleep=time.sleep,
                      rate_limit_wait=config.RATE_LIMIT_WAIT_SECONDS):
    # Try call().
    # 503 (server busy): wait 1, 2, 4, 8 minutes between tries, then give up.
    # 429 (rate limit): if it is the per-minute limit, wait 1 minute ONCE and try again.
    #   A per-day quota, or a second 429, is raised at once: waiting cannot fix it.
    #   If the message does not say which limit it is, it is treated as per-minute,
    #   so the worst case is one wasted minute before stopping.
    # Any other error is raised at once.
    busy_tries = 0
    waited_for_rate_limit = False
    while True:
        try:
            return call()
        except Exception as error:
            if is_rate_limited(error):
                if is_daily_quota(error) or waited_for_rate_limit:
                    raise error
                print("   rate limit (429), waiting", rate_limit_wait, "seconds, then trying once more")
                sleep(rate_limit_wait)
                waited_for_rate_limit = True
            elif is_server_busy(error) and busy_tries < len(waits):
                wait = waits[busy_tries]
                print("   server busy, waiting", wait // 60, "minute(s), then trying again")
                sleep(wait)
                busy_tries = busy_tries + 1
            else:
                raise error


def cache_key(model_name, temperature, system_instruction, prompt):
    # temperature None = Gemini's default (what every run so far used)
    text = model_name + "\n----\ntemperature=" + str(temperature)
    text = text + "\n----\n" + system_instruction + "\n----\n" + prompt
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


class GeminiLLM:
    def __init__(self, model_name=config.LLM_MODEL_NAME, temperature=None, use_cache=True,
                 cache_path=config.LLM_CACHE_PATH, client=None, waits=config.RETRY_WAITS_SECONDS,
                 sleep=time.sleep):
        self.model_name = model_name
        self.temperature = temperature
        self.use_cache = use_cache
        self.cache_path = cache_path
        self.waits = waits
        self.sleep = sleep

        if client is None:
            client = make_gemini_client()
        self.client = client

        self.cache = {}
        if use_cache and os.path.exists(cache_path):
            with open(cache_path, "r", encoding="utf-8") as f:
                self.cache = json.load(f)

    def ask(self, prompt, system_instruction):
        # Returns {"text", "input_tokens", "output_tokens", "thinking_tokens", "llm_seconds", "from_cache"}
        # Thinking tokens are billed as output tokens.
        key = cache_key(self.model_name, self.temperature, system_instruction, prompt)
        if self.use_cache and key in self.cache:
            saved = self.cache[key]
            return {
                "text": saved["text"],
                "input_tokens": saved["input_tokens"],
                "output_tokens": saved["output_tokens"],
                "thinking_tokens": saved.get("thinking_tokens"),
                "llm_seconds": 0.0,
                "from_cache": True,
            }

        def one_call():
            from google.genai import types
            return self.client.models.generate_content(
                model=self.model_name,
                contents=prompt,
                config=types.GenerateContentConfig(system_instruction=system_instruction,
                                                   temperature=self.temperature),
            )

        start = time.time()
        response = call_with_backoff(one_call, self.waits, self.sleep)
        seconds = time.time() - start

        text = response.text
        if text is None:
            text = ""
        input_tokens = None
        output_tokens = None
        thinking_tokens = None
        usage = getattr(response, "usage_metadata", None)
        if usage is not None:
            input_tokens = usage.prompt_token_count
            output_tokens = usage.candidates_token_count
            thinking_tokens = getattr(usage, "thoughts_token_count", None)

        if self.use_cache:
            self.cache[key] = {
                "model": self.model_name,
                "temperature": self.temperature,
                "text": text,
                "input_tokens": input_tokens,
                "output_tokens": output_tokens,
                "thinking_tokens": thinking_tokens,
            }
            with open(self.cache_path, "w", encoding="utf-8") as f:
                json.dump(self.cache, f, ensure_ascii=False, indent=1)

        return {
            "text": text,
            "input_tokens": input_tokens,
            "output_tokens": output_tokens,
            "thinking_tokens": thinking_tokens,
            "llm_seconds": seconds,
            "from_cache": False,
        }


def make_gemini_client():
    # The key is read from .env and never printed
    from dotenv import load_dotenv
    from google import genai
    load_dotenv(os.path.join(config.PROJECT_DIR, ".env"))
    api_key = os.getenv("GEMINI_API_KEY")
    if api_key is None:
        raise SystemExit("No key found. Check your .env file.")
    return genai.Client(api_key=api_key)
