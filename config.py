"""Configuration settings for the RAG chatbot."""
import os
from dotenv import load_dotenv

load_dotenv()

# Vector Store Configuration (Free: ChromaDB, Paid: Pinecone)
USE_CHROMADB = os.getenv("USE_CHROMADB", "true").lower() == "true"
CHROMADB_PERSIST_DIR = os.getenv("CHROMADB_PERSIST_DIR", "./chroma_db")

# Pinecone Configuration (optional, for paid API)
PINECONE_API_KEY = os.getenv("PINECONE_API_KEY")
PINECONE_INDEX_NAME = os.getenv("PINECONE_INDEX_NAME", "rag-chatbot")

# LLM Configuration (Free: Ollama, Paid: OpenAI)
USE_OLLAMA = os.getenv("USE_OLLAMA", "true").lower() == "true"
OLLAMA_BASE_URL = os.getenv("OLLAMA_BASE_URL", "http://localhost:11434")
OLLAMA_MODEL = os.getenv("OLLAMA_MODEL", "llama3.2")

# OpenAI Configuration (optional, for paid API)
OPENAI_API_KEY = os.getenv("OPENAI_API_KEY")
LLM_MODEL = os.getenv("LLM_MODEL", "gpt-4o-mini")

# Embedding Model Configuration (Free: sentence-transformers, Paid: OpenAI)
EMBEDDING_MODEL = os.getenv("EMBEDDING_MODEL", "all-MiniLM-L6-v2")  # Free local model
USE_OPENAI_EMBEDDINGS = os.getenv("USE_OPENAI_EMBEDDINGS", "false").lower() == "true"

# Chunk Configuration
CHUNK_SIZE = 1000
CHUNK_OVERLAP = 200

# Retrieval Configuration
TOP_K = 5
