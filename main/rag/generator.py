import requests

def generate_answer(query: str, context: list[str]):
    prompt = f"""
You are a helpful AI assistant.

Context:
{chr(10).join(context)}

Question:
{query}
"""

    response = requests.post(
        "http://localhost:11434/api/generate",
        json={
            "model": "llama3",
            "prompt": prompt,
            "stream": True
        },
        stream=True
    )

    full_response = ""

    for line in response.iter_lines():
        if line:
            data = line.decode("utf-8")
            import json
            token = json.loads(data).get("response", "")
            full_response += token

    return full_response