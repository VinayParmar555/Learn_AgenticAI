import os
import warnings
from langchain_core._api.deprecation import LangChainPendingDeprecationWarning
warnings.filterwarnings("ignore", category=LangChainPendingDeprecationWarning)
from dotenv import load_dotenv
from typing_extensions import TypedDict
from typing import Optional, Literal
from langgraph.graph import StateGraph, START, END
from openai import OpenAI
from langchain_google_genai import GoogleGenerativeAI

load_dotenv()

client1 = OpenAI(
    api_key=os.getenv("GROQ_API_KEY"),
    base_url="https://api.groq.com/openai/v1"
)

client2 = OpenAI(
    api_key=os.getenv("GEMINI_API_KEY"),
    base_url="https://generativelanguage.googleapis.com/v1beta/openai/"
)

class State(TypedDict):
    user_query : str
    llm_output : Optional[str]
    is_good : Optional[bool]

def chatbot(state: State):
    response = client1.chat.completions.create(
        model="llama-3.3-70b-versatile",
        messages=[
            {"role": "user", "content": state["user_query"]}
        ]
    )
    state["llm_output"] = response.choices[0].message.content
    return state

def evaluation(state: State) -> Literal["end", "chatbot_gemini"]:
    output = state["llm_output"]

    if "I don't know" in output or "I cannot" in output or len(output) < 50:
        return "chatbot_gemini"
    
    return "end"


def chatbot_gemini(state: State):
    response = client2.chat.completions.create(
        model="gemini-2.0-flash",
        messages=[
            {"role": "user", "content": state["user_query"]}
        ]
    )
    state["llm_output"] = response.choices[0].message.content
    return state

# Graph builder
graph_builder = StateGraph(State)

# Nodes
graph_builder.add_node("chatbot", chatbot)
graph_builder.add_node("chatbot_gemini", chatbot_gemini)

# Edges
graph_builder.add_edge(START, "chatbot")
graph_builder.add_conditional_edges(
    "chatbot",
    evaluation,
    {"end": END, "chatbot_gemini": "chatbot_gemini"}
)
graph_builder.add_edge("chatbot_gemini", END)

graph = graph_builder.compile()
updated_state = graph.invoke({"user_query": "What is the capital of France?"})

print(updated_state)