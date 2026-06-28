import os
from openai import OpenAI
from dotenv import load_dotenv
load_dotenv()

client = OpenAI(
    api_key=os.getenv("GEMINI_API_KEY"),
    base_url="https://generativelanguage.googleapis.com/v1beta/openai/"
)

SYSTEM_PROMPT = """You are an expert in maths and answer only the question which is related to maths only.
do not answer questions which is not related to maths. just say sorry i cant answer that"""

response = client.chat.completions.create(
    model="gemini-flash-lite-latest",
    messages=[
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": "what is the integral of sinxtanx/ cosecxsecx"}
    ]
)

print(response.choices[0].message.content)