"""RAG Chatbot main application."""
from langchain_core.prompts import ChatPromptTemplate
from typing import List, Dict
import sys

from config import (
    USE_OLLAMA, OLLAMA_BASE_URL, OLLAMA_MODEL,
    OPENAI_API_KEY, LLM_MODEL, TOP_K
)
from document_processor import DocumentProcessor
from vector_store import VectorStore


class RAGChatbot:
    """RAG Chatbot that retrieves context and generates responses."""
    
    def __init__(self):
        """Initialize the RAG chatbot."""
        # Initialize LLM (free Ollama by default, OpenAI if configured)
        if USE_OLLAMA:
            from langchain_ollama import ChatOllama
            self.llm = ChatOllama(
                base_url=OLLAMA_BASE_URL,
                model=OLLAMA_MODEL,
                temperature=0.7
            )
            print(f"Using Ollama LLM: {OLLAMA_MODEL} (free, local)")
        else:
            if not OPENAI_API_KEY:
                raise ValueError("OPENAI_API_KEY not found. Set USE_OLLAMA=true for free local LLM.")
            from langchain_openai import ChatOpenAI
            self.llm = ChatOpenAI(
                model=LLM_MODEL,
                temperature=0.7,
                openai_api_key=OPENAI_API_KEY
            )
            print(f"Using OpenAI LLM: {LLM_MODEL} (paid)")
        
        self.document_processor = DocumentProcessor()
        self.vector_store = VectorStore()
        
        # RAG prompt template
        self.prompt_template = ChatPromptTemplate.from_messages([
            ("system", """You are a helpful assistant that answers questions based on the provided context.
            Use the context information to answer the user's question. If the context doesn't contain
            enough information to answer the question, say so. Be concise and accurate in your responses.
            
            Context:
            {context}"""),
            ("human", "{question}")
        ])
    
    def ingest_documents(self, file_path: str):
        """
        Ingest documents into the vector store.
        
        Args:
            file_path: Path to the document file
        """
        print(f"\n{'='*60}")
        print(f"Loading document: {file_path}")
        print(f"{'='*60}")
        
        chunks = self.document_processor.load_document(file_path)
        print(f"Document split into {len(chunks)} chunks")
        
        print(f"Generating embeddings for {len(chunks)} chunks...")
        embeddings = self.document_processor.get_embeddings(chunks)
        print("Embeddings generated successfully")
        
        print("Uploading to vector store...")
        self.vector_store.upsert_documents(chunks, embeddings)
        print("Document ingestion complete!")
        print(f"{'='*60}\n")
    
    def query(self, question: str, top_k: int = None) -> str:
        """
        Query the RAG chatbot.
        
        Args:
            question: User's question
            top_k: Number of context chunks to retrieve (defaults to config value)
            
        Returns:
            Generated response
        """
        if top_k is None:
            top_k = TOP_K
        
        # Generate query embedding
        query_embedding = self.document_processor.embed_query(question)
        
        # Retrieve relevant documents
        results = self.vector_store.query(query_embedding, top_k=top_k)
        
        if not results:
            return "I couldn't find any relevant information in the knowledge base."
        
        # Build context from retrieved documents
        context = "\n\n".join([f"[{i+1}] {result['text']}" for i, result in enumerate(results)])
        
        # Generate response using LLM
        chain = self.prompt_template | self.llm
        response = chain.invoke({
            "context": context,
            "question": question
        })
        return response.content
    
    def chat(self):
        """Interactive chat loop."""
        print("\n" + "="*60)
        print("RAG Chatbot initialized!")
        print("Type 'quit', 'exit', or 'q' to end the conversation")
        print("Type 'stats' to see index statistics")
        print("="*60 + "\n")
        
        while True:
            question = input("You: ").strip()
            
            if question.lower() in ['quit', 'exit', 'q']:
                print("Goodbye!")
                break
            
            if question.lower() == 'stats':
                stats = self.vector_store.get_stats()
                print(f"\nVector Store Statistics:")
                for key, value in stats.items():
                    print(f"  {key}: {value}")
                print()
                continue
            
            if not question:
                continue
            
            print("Bot: ", end="", flush=True)
            try:
                response = self.query(question)
                print(response + "\n")
            except ConnectionError as e:
                if USE_OLLAMA:
                    print(f"Error: Cannot connect to Ollama at {OLLAMA_BASE_URL}")
                    print("Please make sure Ollama is running:")
                    print("  1. Install Ollama: https://ollama.ai")
                    print(f"  2. Run: ollama pull {OLLAMA_MODEL}")
                    print("  3. Start Ollama service (it should run automatically after installation)")
                    print(f"  4. Verify it's accessible at: {OLLAMA_BASE_URL}\n")
                else:
                    print(f"Error: {str(e)}\n")
            except Exception as e:
                error_msg = str(e)
                if "10061" in error_msg or "actively refused" in error_msg.lower():
                    if USE_OLLAMA:
                        print(f"Error: Cannot connect to Ollama at {OLLAMA_BASE_URL}")
                        print("Please make sure Ollama is running:")
                        print("  1. Install Ollama: https://ollama.ai")
                        print(f"  2. Run: ollama pull {OLLAMA_MODEL}")
                        print("  3. Start Ollama service (it should run automatically after installation)")
                        print(f"  4. Verify it's accessible at: {OLLAMA_BASE_URL}\n")
                    else:
                        print(f"Error: {error_msg}\n")
                else:
                    print(f"Error: {error_msg}\n")


if __name__ == "__main__":
    try:
        chatbot = RAGChatbot()
        
        # Check if a file path is provided for ingestion
        if len(sys.argv) > 1:
            file_path = sys.argv[1]
            chatbot.ingest_documents(file_path)
        
        # Start interactive chat
        chatbot.chat()
        
    except ValueError as e:
        print(f"Configuration Error: {e}")
        print("\nFor free/local setup:")
        print("  1. Install Ollama: https://ollama.ai")
        print("  2. Run: ollama pull llama3.2")
        print("  3. Make sure USE_OLLAMA=true in .env (default)")
        sys.exit(1)
    except Exception as e:
        print(f"Error: {e}")
        import traceback
        traceback.print_exc()
        sys.exit(1)