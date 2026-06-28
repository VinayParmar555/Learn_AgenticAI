from typing_extensions import TypedDict
from typing import Annotated
from langgraph.graph.message import add_messages
from langgraph.graph import StateGraph, START, END
from langchain.chat_models import init_chat_model
from dotenv import load_dotenv

load_dotenv()

llm = init_chat_model(
    model="llama-3.3-70b-versatile",
    model_provider="groq"
)

class State(TypedDict):
    messages: Annotated[list, add_messages]

def chatbot(state: State):
    response = llm.invoke(state["messages"])
    return {"messages": [response]}

def end(state: State):
    print("\n\nend node", state)
    return {"messages": ["Sample msg appended"]}

# state = {"messages": ["Hey there"]}
# node runs: chatbot(state : ["Hey there"]) -> ["hello there, i am an assistant"]
# state = {"messages" : ["Hey there", "hello there, i am an assistant"]}

graph_builder = StateGraph(State)
graph_builder.add_node("chatbot", chatbot)
graph_builder.add_node("end", end)

graph_builder.add_edge(START, "chatbot")
graph_builder.add_edge("chatbot", "end")
graph_builder.add_edge("end", END)     # (START) -> chatbot -> end -> (END)

graph = graph_builder.compile()

updated_state = graph.invoke(State({"messages": ["Hey there"]}))

print(f"\n\nFinal State: {updated_state}")