import time
from groq import Groq


def call_groq(api_key: str, prompt: str, max_tokens: int = 300) -> str:
    client = Groq(api_key=api_key)
    last_err = None
    for attempt in range(3):
        try:
            response = client.chat.completions.create(
                model="llama-3.1-8b-instant",
                messages=[{"role": "user", "content": prompt}],
                max_tokens=max_tokens,
                temperature=0.2,
            )
            return response.choices[0].message.content.strip()
        except Exception as e:
            last_err = e
            if attempt < 2:
                print(f"Groq attempt {attempt+1} failed: {e}. Retrying...")
                time.sleep(5)
            else:
                print(f"Groq failed after 3 attempts: {e}")
                raise
    raise RuntimeError(f"Groq failed: {last_err}")


def safe_json_parse(text: str):
    import json
    text = text.strip()
    if text.startswith("```"):
        text = text.split("\n", 1)[1] if "\n" in text else text
        text = text.rsplit("```", 1)[0]
    return json.loads(text.strip())
