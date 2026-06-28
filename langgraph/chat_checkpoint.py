from typing_extensions import TypedDict
from typing import Annotated
from langgraph.graph.message import add_messages
from langgraph.graph import StateGraph, START, END
from langchain.chat_models import init_chat_model
from dotenv import load_dotenv
from langgraph.checkpoint.mongodb import MongoDBSaver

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
    # print("\n\nend node", state)
    return

# state = {"messages": ["Hey there"]}
# node runs: chatbot(state : ["Hey there"]) -> ["hello there, i am an assistant"]
# state = {"messages" : ["Hey there", "hello there, i am an assistant"]}

graph_builder = StateGraph(State)
graph_builder.add_node("chatbot", chatbot)
graph_builder.add_node("end", end)

graph_builder.add_edge(START, "chatbot")
graph_builder.add_edge("chatbot", "end")
graph_builder.add_edge("end", END)     # (START) -> chatbot -> end -> (END)

def graph_with_checkpointer(checkpointer):
    return graph_builder.compile(checkpointer=checkpointer)

DB_URI = "mongodb://admin:admin@localhost:27017"
with MongoDBSaver.from_conn_string(DB_URI) as checkpointer:
    graph_with_memory = graph_with_checkpointer(checkpointer=checkpointer)

    config = {
        "configurable": {
            "thread_id": "Vinay"
        }
    }
    while True:
        for chunks in graph_with_memory.stream(State({"messages": [f"user: {input('Ask: ')}"]}), config=config, stream_mode="values"):
            chunks["messages"][-1].pretty_print()