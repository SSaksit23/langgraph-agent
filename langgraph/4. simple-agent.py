import os
from dotenv import load_dotenv
from openai import OpenAI

load_dotenv()  # Load environment variables from .env file
openai_key = os.getenv("OPENAI_API_KEY")

llm_name = "gpt-4o-mini"
client = OpenAI(api_key=openai_key)

response = client.chat.completions.create(
    model=llm_name,
    messages = [
        {"role":"system","content":"You're a helpful assistant"},
        {"role":"user","content":"What is banana republic"},
    ],
)

print(response.choices[0].message.content)