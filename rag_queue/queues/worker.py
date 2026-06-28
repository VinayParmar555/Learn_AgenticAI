from openai import OpenAI
from dotenv import load_dotenv
from langchain_google_genai import GoogleGenerativeAIEmbeddings
from langchain_qdrant import QdrantVectorStore
import os
load_dotenv()

opneai_client = OpenAI(
    api_key=os.getenv("GROQ_API_KEY"),
    base_url="https://api.groq.com/openai/v1"
)

def process_query(query:str):

    embeddings = GoogleGenerativeAIEmbeddings(
        model="models/gemini-embedding-001",
        google_api_key=os.getenv("GEMINI_API_KEY")
    )

    vector_db = QdrantVectorStore.from_existing_collection(
        embedding=embeddings,
        collection_name="learning_rag",
        url="http://localhost:6333"
    )
    print(f"Searching chunks: {query}")
    search_results = vector_db.similarity_search(query=query, k=10)

    context = "\n\n".join([chunk.page_content for chunk in search_results])

    SYSTEM_PROMPT = f"""
    You are a helpful assistant.  
    Use the context provided below to answer the question.
    If the answer is not in the context, say "I don't know." NEVER generate from memory.
    Context: {context}
    Question: {query}
    """

    response = opneai_client.chat.completions.create(
        model="llama-3.3-70b-versatile",
        messages=[
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": query}
        ]
    )

    return response.choices[0].message.content