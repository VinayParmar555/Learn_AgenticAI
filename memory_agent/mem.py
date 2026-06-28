from dotenv import load_dotenv
load_dotenv()
import os
import warnings
import json
from mem0 import Memory
from openai import OpenAI
from langsmith.wrappers import wrap_openai
warnings.filterwarnings("ignore")

client = wrap_openai(OpenAI(
    api_key=os.getenv("GROQ_API_KEY"),
    base_url="https://api.groq.com/openai/v1"
))

config = {
    "version" : "v1.1",
    "embedder": {
        "provider": "gemini",
        "config": {
            "api_key": os.getenv("GEMINI_API_KEY"),
            "model": "models/gemini-embedding-001",
            "embedding_dims": 3072
        }
    },
    "llm": {
        "provider": "groq",
        "config": {
            "api_key": os.getenv("GROQ_API_KEY"),
            "model": "llama-3.3-70b-versatile"
        }
    },
    "vector_store": {
        "provider": "qdrant",
        "config": {
            "host": "localhost",
            "port": 6333,
            "embedding_model_dims": 3072,
            "collection_name": "mem0_gemini2"
        }
    }   
}

mem_client = Memory.from_config(config)
# print(mem_client.config)
# print(type(mem_client.embedding_model)) 

while True:
    user_query = input("Ask: ")
    if not user_query:
        break

    search_client = mem_client.search(query=user_query, filters={"user_id" : "Vinay"})

    memories = [
        f"ID: {mem.get('id')}\nMemory: {mem.get('memory')}" for mem in search_client.get('results')
    ]

    print(f"\nFOUND: {memories}")

    SYSTEM_PROMPT = f"""
        here is the context about the user:
        {json.dumps(memories)}
    """

    response = client.chat.completions.create(
        model="llama-3.3-70b-versatile",
        messages=[
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": user_query}
        ]
    )

    ai_response = response.choices[0].message.content

    print("\n\nAI: ", ai_response)

    mem_client.add(
        user_id="Vinay",
        messages=[
            {"role": "user", "content": user_query},
            {"role": "assistant", "content": ai_response}
        ]
    )

    print("\n\nMemory has been saved...!")