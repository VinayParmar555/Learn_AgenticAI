import requests
import json
import os
from qdrant_client.models import PointStruct, SparseVector
from fastembed import TextEmbedding, SparseTextEmbedding
from qdrant_client import QdrantClient
from qdrant_client.models import Distance, VectorParams
from langchain_google_genai import GoogleGenerativeAIEmbeddings

url = "https://storage.googleapis.com/generall-shared-data/startups_demo.json"
response = requests.get(url)
data = [json.loads(line) for line in response.text.strip().split('\n') if line]

print(f"Total startups: {len(data)}")
print(data[0])

client = QdrantClient("http://localhost:6333")

# Collection banao — hybrid search ke liye
client.recreate_collection(
    collection_name="startups",
    vectors_config={
        "text-dense": VectorParams(
            size=384,          # sentence transformer output size
            distance=Distance.COSINE
        )
    },
    sparse_vectors_config={
        "text-sparse": {}      # SPLADE sparse vectors
    }
)

print("Collection created!")


# Models load karo
dense_model = GoogleGenerativeAIEmbeddings(
    model="models/embedding-001",
    google_api_key=os.getenv("GEMINI_API_KEY")
)
sparse_model = SparseTextEmbedding("prithivida/Splade_PP_EN_V1")

print("Models loaded!")

# Descriptions extract karo
descriptions = [
    item.get("description", "") or item.get("alt", "") 
    for item in data
]

# Batch mein embed karo — 40k records hain, batch zaroori hai
BATCH_SIZE = 100
points = []

for i in range(0, len(data), BATCH_SIZE):
    batch_data = data[i:i+BATCH_SIZE]
    batch_desc = descriptions[i:i+BATCH_SIZE]
    
    # Dense embeddings
    dense_embeds = list(dense_model.embed(batch_desc))
    
    # Sparse embeddings
    sparse_embeds = list(sparse_model.embed(batch_desc))
    
    for j, (item, dense, sparse) in enumerate(zip(batch_data, dense_embeds, sparse_embeds)):
        points.append(PointStruct(
            id=i+j,
            vector={
                "text-dense": dense.tolist(),
                "text-sparse": SparseVector(
                    indices=sparse.indices.tolist(),
                    values=sparse.values.tolist()
                )
            },
            payload={
                "name": item.get("name", ""),
                "description": item.get("description", ""),
                "city": item.get("city", ""),
                "link": item.get("link", "")
            }
        ))
    
    # Qdrant mein upload karo
    client.upsert(collection_name="startups", points=points[-BATCH_SIZE:])
    print(f"Indexed {min(i+BATCH_SIZE, len(data))}/{len(data)}")

print("All indexed!")