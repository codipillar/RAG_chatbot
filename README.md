# RAG Chatbot with Free/Local Alternatives

A Retrieval-Augmented Generation (RAG) chatbot that works **completely free** using local models, or can use paid APIs (Pinecone/OpenAI) if you have them.

## Features

- **100% Free Option**: Uses ChromaDB (local), sentence-transformers (local), and Ollama (local)
- **Paid Option**: Can also use Pinecone and OpenAI APIs if you have keys
- Document ingestion (PDF, TXT)
- Automatic text chunking and embedding
- Vector storage (local or cloud)
- Semantic search and retrieval
- Context-aware responses
- Interactive chat interface

## Setup (Free/Local - Recommended)

### 1. Activate Virtual Environment

```bash
source venv/bin/activate
```

### 2. Install Dependencies

```bash
pip install -r requirements.txt
```

### 3. Install Ollama (for free local LLM)

Download and install Ollama from [ollama.ai](https://ollama.ai)

Then pull a model:
```bash
ollama pull llama3.2
```

Or use a smaller model:
```bash
ollama pull phi3  # Smaller, faster model
```

### 4. Configure Environment Variables (Optional)

Create a `.env` file (optional - defaults work for free setup):

```bash
# Use free local models (default)
USE_CHROMADB=true
USE_OLLAMA=true
OLLAMA_BASE_URL=http://localhost:11434
OLLAMA_MODEL=llama3.2

# Free local embedding model
EMBEDDING_MODEL=all-MiniLM-L6-v2
```

## Setup (Paid APIs - Optional)

If you have paid API keys, you can use them instead:

```bash
# Use paid APIs
USE_CHROMADB=false
USE_OLLAMA=false
USE_OPENAI_EMBEDDINGS=true

# Pinecone Configuration
PINECONE_API_KEY=your_pinecone_api_key_here
PINECONE_INDEX_NAME=rag-chatbot

# OpenAI Configuration
OPENAI_API_KEY=your_openai_api_key_here
LLM_MODEL=gpt-4o-mini
EMBEDDING_MODEL=text-embedding-3-small
```

## Usage

### Ingest Documents

To add documents to the knowledge base:

```bash
python rag_chatbot.py path/to/your/document.pdf
```

Or for text files:

```bash
python rag_chatbot.py path/to/your/document.txt
```

### Start Chatting

After ingesting documents, the chatbot will start an interactive session. You can also start chatting without ingesting:

```bash
python rag_chatbot.py
```

Then type your questions and press Enter. Type `quit` or `exit` to end the conversation.

### Example Usage

```bash
# Activate virtual environment
source venv/bin/activate

# Ingest a document
python rag_chatbot.py documents/manual.pdf

# The chatbot will then prompt you for questions
You: What is the main topic of this document?
Bot: [Response based on retrieved context]

You: stats
Bot: [Shows index statistics]

You: quit
```

## Project Structure

```
RAG/
├── venv/                  # Virtual environment
├── config.py              # Configuration settings
├── document_processor.py  # Document loading and embedding
├── vector_store.py        # Vector store (ChromaDB or Pinecone)
├── rag_chatbot.py         # Main chatbot application
├── requirements.txt       # Python dependencies
├── chroma_db/            # ChromaDB storage (created automatically)
├── .env                   # Environment variables (optional)
└── README.md             # This file
```

## How It Works

1. **Document Ingestion**: Documents are loaded, split into chunks, and embedded using local or OpenAI embeddings
2. **Vector Storage**: Embeddings are stored in ChromaDB (local, free) or Pinecone (cloud, paid)
3. **Query Processing**: User queries are embedded and used to search for similar chunks
4. **Response Generation**: Retrieved context is combined with the query and sent to Ollama (local, free) or OpenAI (paid) for answer generation

## Configuration

You can modify settings in `config.py`:
- `CHUNK_SIZE`: Size of text chunks (default: 1000)
- `CHUNK_OVERLAP`: Overlap between chunks (default: 200)
- `EMBEDDING_MODEL`: OpenAI embedding model (default: text-embedding-3-small)
- `LLM_MODEL`: GPT model for generation (default: gpt-4o-mini)
- `TOP_K`: Number of chunks to retrieve (default: 5)

## Notes

### Free/Local Setup:
- **ChromaDB**: Stores vectors locally in `./chroma_db/` directory
- **Ollama**: Must be running locally. Start with `ollama serve` (usually runs automatically)
- **Embeddings**: Uses sentence-transformers models (downloads automatically on first use)
- No API keys needed!

### Paid Setup:
- The Pinecone index will be created automatically if it doesn't exist
- Make sure you have sufficient API credits for your usage
- OpenAI embeddings dimension is 1536 (for text-embedding-3-small)

### General:
- Use the `stats` command during chat to see index statistics
- First run will download embedding models (one-time download)
- Ollama models are downloaded when you run `ollama pull`
