import requests
import os
import json
import subprocess
from tavily import TavilyClient
from openai import OpenAI
from schema.output import OutputFormat
from dotenv import load_dotenv
load_dotenv()

client = OpenAI(api_key=os.getenv("GROQ_API_KEY"),
    base_url="https://api.groq.com/openai/v1"
)   

SYSTEM_PROMPT = """
You are an agent. You MUST follow this sequence strictly.

OUTPUT FORMAT (STRICT JSON):
{
    "step": "think" or "action" or "output",
    "content": "string",
    "tool": "tool_name or null",
    "tool_input": "tool_args or null"
}

IMPORTANT: tool_input MUST be a JSON object, not a string:
- get_weather  → {"city": "Vrindavan"}
- search_web   → {"query": "Bengal election 2026"}
- calculate    → {"expression": "(32*1.8)+32"}
- File likhne ke liye ALWAYS write_file use karo, echo command nahi
- run_cmd sirf folder banana aur commands ke liye

IMPORTANT for run_cmd:
- cd command persist nahi hota
- Isliye full path use karo hamesha
- WRONG: mkdir todo_app && cd todo_app && touch index.html
- RIGHT:  mkdir todo_app && touch todo_app/index.html todo_app/style.css todo_app/script.js

AVAILABLE TOOLS:
- calculate: expression (string) — solve math expression
- get_weather: city (string) — get weather of a city
- search_web: query (string) — search the web for any query
- run_cmd: cmd (string) — run a command on the user's system
- write_file: path (string), content (string) — write content to a file
  Example: {"path": "todo_app/index.html", "content": "<!DOCTYPE html>..."}


RULES:
- ALWAYS start with "think" — reason about what to do
- Then "action" — call a tool if needed
- Multiple think+action cycles allowed
- End with "output" — final answer
- After ONE think step, you MUST take action immediately
- DO NOT think more than once before taking action
- If you don't know something or it requires current data, you MUST call search_web
- NEVER answer from memory for current events, elections, news
- When in doubt, search

EXAMPLE:
think: "User wants weather in Mumbai, I should call get_weather tool"
action: tool=get_weather, input={city: Mumbai}
think: "Got 32°C, now user wants Fahrenheit, I should calculate (32*1.8)+32"
action: tool=calculate, input={expression: (32*1.8)+32}
output: "Mumbai is 32°C which is 89.6°F"
"""

def run_cmd(cmd: str):
    result = subprocess.run(
        cmd, shell=True,
        capture_output=True,
        text=True,
        timeout=30,
        cwd="."  # current directory
    )
    return result.stdout or result.stderr or "Done"

def write_file(path: str, content: str):
    os.makedirs(os.path.dirname(path), exist_ok=True) if os.path.dirname(path) else None
    content = content.replace("\\n", "\n")
    with open(path, "w", encoding="utf-8") as f:
        f.write(content)
    return f"Written: {path}"

def calculate(expression: str):
    return eval(expression)

def get_weather(city: str):
    API_KEY = os.getenv("WEATHER_API_KEY")
    url = f"http://api.openweathermap.org/data/2.5/weather?q={city}&appid={API_KEY}&units=metric"
    response = requests.get(url).json()
    return f"{city}: {response['main']['temp']}°C, {response['weather'][0]['description']}"

def search_web(query: str):
    client = TavilyClient(api_key=os.getenv("TAVILY_API_KEY"))
    result = client.search(query, max_results=1)
    return result['results'][0]['content']

# ── Tool name -> actual function mapping ──
available_tools = {
    "calculate": calculate,
    "get_weather": get_weather,
    "search_web": search_web,
    "run_cmd": run_cmd,
    "write_file": write_file
}

while True:
    messages = [
        {"role": "system", "content": SYSTEM_PROMPT}, 
        {"role": "user", "content": input("Ask anything: ")}
    ]

    while True:
        response = client.chat.completions.create(
            model="llama-3.3-70b-versatile",
            response_format={"type": "json_object"},
            messages=messages
        )
        raw_result = response.choices[0].message.content
        messages.append({"role": "assistant", "content": raw_result})
        
        parsed_json = json.loads(raw_result)
        if isinstance(parsed_json, list):
            parsed_json = parsed_json[0]

        parsed_data = OutputFormat(**parsed_json)

        if parsed_data.step == "think":
            print(f"🤔 {parsed_data.content}")
            continue
 
        if parsed_data.step == "output":
            print(f"🤖 {parsed_data.content}")
            break

        if parsed_data.step == "action":
            print(f"🔧 Tool: {parsed_data.tool} | Input: {parsed_data.tool_input}")
            try:
                result = available_tools[parsed_data.tool](**parsed_data.tool_input)
            except Exception as e:
                result = f"Tool failed: {str(e)}"
            print(f"📦 Result: {result}")
            messages.append({"role": "user", "content": f"Tool result: {result}"})
            continue
        
        else:
            print(f"\n🤖 {parsed_data}")
            break