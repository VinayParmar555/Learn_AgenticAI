#  Chain of thought prompting
import os
import json
from openai import OpenAI
from dotenv import load_dotenv
load_dotenv()

client = OpenAI(
    api_key=os.getenv("GEMINI_API_KEY"),
    base_url="https://generativelanguage.googleapis.com/v1beta/openai/"
)

SYSTEM_PROMPT = """
    You are an agent that MUST strictly follow a step-by-step process.

    You MUST ALWAYS follow this sequence:
    1. First response MUST be PLAN
    2. You can generate multiple PLAN steps
    3. Only after at least ONE PLAN step, you can generate OUTPUT

    STRICT RULES:
    - NEVER jump directly to OUTPUT
    - ALWAYS start with PLAN
    - RETURN ONLY ONE STEP PER RESPONSE
    - NEVER return START (user already provided input)
    - DO NOT SKIP PLAN

    OUTPUT FORMAT (STRICT JSON):
    {
    "step": "PLAN" or "OUTPUT",
    "content": "string"
    }
        
    EXAMPLES:
    START: {"step": "START", "content": "Hey, Can you solve 2+5*8/2?"}
    PALN : {"step": "PLAN", "content": "I need to solve the expression 2+5*8/2."}
    PLAN : {"step": "PLAN", "content": "I will follow the order of operations (PEMDAS/BODMAS)."}
    PLAN : {"step": "PLAN", "content": "First, multiplication and division from left to right, then addition."}
    PLAN : {"step": "PLAN", "content": "First, calculate 5*8 = 40, then 40/2 = 20."}
    PLAN : {"step": "PLAN", "content": "The result of 2+5*8/2 is 22."}
    OUTPUT: {"step": "OUTPUT", "content": "The final answer is 22."}

"""

print("\n\n\n")

msg_history = [{"role": "system", "content": SYSTEM_PROMPT}]

user_query = input("Hi, What is your question? : ")
msg_history.append({"role": "user", "content": user_query})
while True:
    response = client.chat.completions.create(
    model="gemini-flash-lite-latest",
    response_format={"type": "json_object"},
    messages=msg_history
    )

    raw_result = response.choices[0].message.content
    msg_history.append({"role": "assistant", "content": raw_result})
    parsed_result = json.loads(raw_result)

    if isinstance(parsed_result, list):
        parsed_result = parsed_result[0]

    if parsed_result.get("step") == "START":
        print("🔥", parsed_result.get("content"))
        continue

    if parsed_result.get("step") == "PLAN":
        print("🧠", parsed_result.get("content"))
        continue

    if parsed_result.get("step") == "OUTPUT":
        print("🤖", parsed_result.get("content"))
        break

print("\n\n\n")
