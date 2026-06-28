import os
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["OMP_NUM_THREADS"] = "1"
from langchain_google_genai import GoogleGenerativeAIEmbeddings
from dotenv import load_dotenv
from langchain_qdrant import QdrantVectorStore
from openai import OpenAI
from ragas import evaluate
from ragas.metrics import Faithfulness, AnswerRelevancy, ContextPrecision, ContextRecall
from ragas.llms import LangchainLLMWrapper
from ragas.embeddings import LangchainEmbeddingsWrapper
from langchain_groq import ChatGroq
from datasets import Dataset
import cohere
load_dotenv()

client = OpenAI(
    api_key=os.getenv("GROQ_API_KEY"),
    base_url="https://api.groq.com/openai/v1"
)

# Vector Embedding
embeding = GoogleGenerativeAIEmbeddings(
    model="models/gemini-embedding-001",
    google_api_key=os.getenv("GEMINI_API_KEY")
    )

vector_db = QdrantVectorStore.from_existing_collection(
    embedding=embeding,
    collection_name="learning_rag",
    url="http://localhost:6333"
)


co = cohere.Client(os.getenv("COHERE_API_KEY"))

user_query = input("Ask a Question: ")

relevant_docs = vector_db.similarity_search(query=user_query, k=10)
docs_text = [chunk.page_content for chunk in relevant_docs]  # From Section 21

reranked = co.rerank(
    query=user_query,
    documents=docs_text,
    model="rerank-english-v3.0",
    top_n=3
)

final_docs = [docs_text[r.index] for r in reranked.results]

context = "\n\n\n".join(final_docs)

SYSTEM_PROMPT = f"""
You are a helpful assistant.  
Use the context provided below to answer the question.
If the answer is not in the context, say "I don't know." NEVER generate from memory.
Context: {context}
Question: {user_query}
"""

response = client.chat.completions.create(
    model="llama-3.3-70b-versatile",
    messages=[
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": user_query}
    ]
)

print(f"🤖: {response.choices[0].message.content}")

print("\n--- Reranking Scores ---")
for r in reranked.results:
    print(f"Score: {r.relevance_score:.3f} | {docs_text[r.index][:100]}")

questions = [
    "What is Node.js?",
    "What is REPL terminal?",
    "What is callback in Node.js?",
    "What is event loop?",
    "What is NPM?"
]

ground_truths = [
    "Node.js is a server-side platform built on Google Chrome's JavaScript V8 Engine.",
    "REPL stands for Read Eval Print Loop, it represents a computer environment like Windows console.",
    "Callback is an asynchronous equivalent for a function, called at the completion of a given task.",
    "Node.js uses a single threaded model with event looping to handle concurrency.",
    "NPM stands for Node Package Manager, it provides online repositories and command line utility."
]

# Har question ke liye RAG pipeline run karo
answers = []
contexts = []

for question in questions:
    # Tera existing retrieval code
    relevant_docs = vector_db.similarity_search(query=question, k=10)
    
    # Reranking
    docs_text = [doc.page_content for doc in relevant_docs]
    reranked = co.rerank(
        query=question,
        documents=docs_text,
        model="rerank-english-v3.0",
        top_n=3
    )
    final_docs = [docs_text[r.index] for r in reranked.results]
    context = "\n\n".join(final_docs)
    
    # LLM answer
    SYSTEM_PROMPT = f"""
    You are a helpful assistant.
    Use the context provided below to answer the question.
    If the answer is not in the context, say "I don't know."
    Context: {context}
    """
    response = client.chat.completions.create(
        model="llama-3.3-70b-versatile",
        messages=[
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": question}
        ]
    )
    
    answers.append(response.choices[0].message.content)
    contexts.append(final_docs)

# RAGAS eval
data = {
    "question": questions,
    "answer": answers,
    "contexts": contexts,
    "ground_truth": ground_truths
}

dataset = Dataset.from_dict(data)

# Configure RAGAS to use Groq + Gemini instead of OpenAI
ragas_llm = LangchainLLMWrapper(ChatGroq(
    model="llama-3.3-70b-versatile",
    api_key=os.getenv("GROQ_API_KEY")
))

ragas_embeddings = LangchainEmbeddingsWrapper(embeding)

results = evaluate(
    dataset=dataset,
    metrics=[
        Faithfulness(llm=ragas_llm),
        AnswerRelevancy(llm=ragas_llm, embeddings=ragas_embeddings),
        ContextPrecision(llm=ragas_llm),
        ContextRecall(llm=ragas_llm)
    ]
)

print(results)