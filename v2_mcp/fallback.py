import openai

class GPT4Fallback:
    def __init__(self, api_key):
        openai.api_key = api_key

    def generate(self, prompt):
        response = openai.ChatCompletion.create(
            model="gpt-4",
            messages=[{"role": "user", "content": prompt}],
            max_tokens=256,
            temperature=0.7,
            top_p=0.9,
            n=1,
            stop=None
        )
        return response.choices[0].message.content.strip()
