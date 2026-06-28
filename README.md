# 🤖 Learn Agentic AI

A hands-on, project-based repository for learning **Agentic AI Engineering** from scratch — covering RAG pipelines, LangGraph agents, memory systems, function calling, and production-ready patterns.

> Built while learning. Meant for anyone who wants to go beyond LLM wrappers and build real agentic systems.

---

## 📁 Repository Structure

```
Learn_AgenticAI/
│
├── Rag/                    # RAG (Retrieval Augmented Generation) pipeline
├── rag_queue/              # RAG with async queue processing (Redis RQ)
├── langgraph/              # LangGraph — stateful multi-agent workflows
├── memory_agent/           # Agents with persistent memory (Mem0)
├── schema/                 # Pydantic schema definitions & structured outputs
├── todo_app/               # Full-stack agentic todo app (FastAPI + LLM)
│
├── CoT.py                  # Chain of Thought prompting patterns
├── llm.py                  # LLM client setup (OpenAI, Gemini, Groq)
├── raw_openai_func_call.py # Raw OpenAI function/tool calling (no framework)
├── api_key.py              # API key management with python-dotenv
└── requirements.txt        # All dependencies
```

---

## 🧠 What You'll Learn

| Module | Concepts Covered |
|--------|-----------------|
| `Rag/` | Document loading, chunking, vector embeddings, similarity search, Qdrant |
| `rag_queue/` | Async RAG with Redis queues, background jobs, scalable retrieval |
| `langgraph/` | Stateful graphs, nodes, edges, conditional routing, multi-agent workflows |
| `memory_agent/` | Short-term vs long-term memory, Mem0 integration, memory-aware agents |
| `schema/` | Structured outputs with Pydantic, Instructor, typed LLM responses |
| `todo_app/` | End-to-end agentic app with FastAPI backend |
| `CoT.py` | Chain of Thought, few-shot prompting patterns |
| `raw_openai_func_call.py` | Tool/function calling without LangChain abstraction |

---

## ⚙️ Tech Stack

**LLM Providers**
- OpenAI GPT
- Google Gemini (`google-genai`, `langchain-google-genai`)
- Groq (`groq`, `langchain-groq`)

**Frameworks & Orchestration**
- [LangChain](https://www.langchain.com/) — chains, retrievers, tools
- [LangGraph](https://www.langchain.com/langgraph) — stateful agent workflows
- [LangSmith](https://smith.langchain.com/) — tracing & evaluation

**Vector Store & Retrieval**
- [Qdrant](https://qdrant.tech/) — vector database
- [Cohere](https://cohere.com/) — reranking
- [RAGAS](https://docs.ragas.io/) — RAG evaluation

**Memory**
- [Mem0](https://www.mem0.ai/) — persistent agent memory

**Backend & Queue**
- [FastAPI](https://fastapi.tiangolo.com/) — REST API
- [Redis](https://redis.io/) + [RQ](https://python-rq.org/) — async job queue
- [MongoDB](https://www.mongodb.com/) — document storage (`pymongo`, `langchain-mongodb`)

**Structured Outputs**
- [Instructor](https://python.useinstructor.com/) — typed LLM responses
- [Pydantic v2](https://docs.pydantic.dev/) — data validation

**Web Search**
- [Tavily](https://tavily.com/) — search tool for agents

---

## 🚀 Getting Started

### 1. Clone the repo

```bash
git clone https://github.com/VinayParmar555/Learn_AgenticAI.git
cd Learn_AgenticAI
```

### 2. Create a virtual environment

```bash
python -m venv venv
source venv/bin/activate        # Linux/Mac
venv\Scripts\activate           # Windows
```

### 3. Install dependencies

```bash
pip install -r requirements.txt
```

### 4. Set up API keys

Create a `.env` file in the root:

```env
OPENAI_API_KEY=your_openai_key
GOOGLE_API_KEY=your_gemini_key
GROQ_API_KEY=your_groq_key
COHERE_API_KEY=your_cohere_key
TAVILY_API_KEY=your_tavily_key
QDRANT_URL=your_qdrant_url
QDRANT_API_KEY=your_qdrant_key
MONGODB_URI=your_mongodb_uri
REDIS_URL=redis://localhost:6379
LANGSMITH_API_KEY=your_langsmith_key
```

> Never commit your `.env` file. It's already in `.gitignore`.

---

## 🗺️ Learning Path (Recommended Order)

```
1. llm.py               →  Understand LLM client setup
2. CoT.py               →  Prompting patterns (Chain of Thought)
3. raw_openai_func_call →  Tool calling from scratch
4. schema/              →  Structured outputs with Pydantic + Instructor
5. Rag/                 →  Build a basic RAG pipeline
6. rag_queue/           →  Scale RAG with async queues
7. memory_agent/        →  Add memory to your agents
8. langgraph/           →  Build stateful multi-agent systems
9. todo_app/            →  Full production-style agentic app
```

---

## 📦 Key Dependencies (Quick Reference)

```
langchain / langchain-core      # Core abstractions
langgraph                       # Stateful agent graphs
langsmith                       # Tracing & eval
openai / google-genai / groq    # LLM providers
qdrant-client                   # Vector store
cohere                          # Reranking
mem0ai                          # Agent memory
instructor                      # Structured outputs
fastapi + uvicorn               # API server
redis + rq                      # Job queue
pymongo                         # MongoDB client
ragas                           # RAG evaluation
tavily-python                   # Web search tool
python-dotenv                   # Env management
```

---

## 🤝 Contributing

This is a learning repo — PRs, corrections, and additions are welcome!

1. Fork the repo
2. Create a feature branch (`git checkout -b feature/add-xyz-agent`)
3. Commit your changes
4. Open a Pull Request

---

## 📄 License

MIT — use freely, learn openly.

---

<p align="center">
  Built with curiosity. One agent at a time. 🚀
</p>
