from pathlib import Path
import os
import time
from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_google_genai import GoogleGenerativeAIEmbeddings
from langchain_qdrant import QdrantVectorStore
from qdrant_client import QdrantClient
from qdrant_client.models import Distance, VectorParams
from dotenv import load_dotenv
load_dotenv()

pdf_path = Path(__file__).parent / "nodejs_tutorial.pdf"

loader = PyPDFLoader(file_path=pdf_path)
docs = loader.load()
print(f"Pages: {len(docs)}")

text_splitter = RecursiveCharacterTextSplitter(
    chunk_size=1000,
    chunk_overlap=150,
)

chunks = text_splitter.split_documents(documents=docs)
print(f"Chunks: {len(chunks)}")

embedding = GoogleGenerativeAIEmbeddings(
    model="models/gemini-embedding-001",
    google_api_key=os.getenv("GEMINI_API_KEY")
)

# Collection banao
client = QdrantClient("http://localhost:6333")
if client.collection_exists("learning_rag"):
    client.delete_collection("learning_rag")

client.create_collection(
    collection_name="learning_rag",
    vectors_config=VectorParams(size=3072, distance=Distance.COSINE)
)

vector_store = QdrantVectorStore(
    client=client,
    collection_name="learning_rag",
    embedding=embedding
)

# Batch mein index karo
BATCH_SIZE = 10
for i in range(0, len(chunks), BATCH_SIZE):
    batch = chunks[i:i+BATCH_SIZE]
    vector_store.add_documents(batch)
    print(f"Indexed {min(i+BATCH_SIZE, len(chunks))}/{len(chunks)}")
    time.sleep(10)

print("All data indexed successfully!")