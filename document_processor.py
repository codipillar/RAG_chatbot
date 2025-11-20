"""Document processing and embedding module."""
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.document_loaders import PyPDFLoader, TextLoader
from typing import List
import os

from config import CHUNK_SIZE, CHUNK_OVERLAP, EMBEDDING_MODEL, USE_OPENAI_EMBEDDINGS, OPENAI_API_KEY


class DocumentProcessor:
    """Handles document loading, splitting, and embedding."""
    
    def __init__(self):
        """Initialize the document processor with embeddings."""
        # Use free local embeddings by default
        if USE_OPENAI_EMBEDDINGS:
            if not OPENAI_API_KEY:
                raise ValueError("OPENAI_API_KEY not found in environment variables")
            from langchain_openai import OpenAIEmbeddings
            self.embeddings = OpenAIEmbeddings(
                model=EMBEDDING_MODEL,
                openai_api_key=OPENAI_API_KEY
            )
            print(f"Using OpenAI embeddings: {EMBEDDING_MODEL}")
        else:
            # Use free local embeddings (sentence-transformers)
            from langchain_huggingface import HuggingFaceEmbeddings
            self.embeddings = HuggingFaceEmbeddings(
                model_name=EMBEDDING_MODEL,
                model_kwargs={'device': 'cpu'}  # Use 'cuda' if you have GPU
            )
            print(f"Using local embeddings: {EMBEDDING_MODEL}")
        
        self.text_splitter = RecursiveCharacterTextSplitter(
            chunk_size=CHUNK_SIZE,
            chunk_overlap=CHUNK_OVERLAP,
            length_function=len,
        )
    
    def load_document(self, file_path: str) -> List[str]:
        """
        Load a document from file path.
        
        Args:
            file_path: Path to the document file
            
        Returns:
            List of document chunks
        """
        if not os.path.exists(file_path):
            raise FileNotFoundError(f"File not found: {file_path}")
        
        file_ext = os.path.splitext(file_path)[1].lower()
        
        if file_ext == '.pdf':
            loader = PyPDFLoader(file_path)
        elif file_ext == '.txt':
            loader = TextLoader(file_path)
        else:
            raise ValueError(f"Unsupported file type: {file_ext}. Supported types: .pdf, .txt")
        
        documents = loader.load()
        chunks = self.text_splitter.split_documents(documents)
        
        return [chunk.page_content for chunk in chunks]
    
    def get_embeddings(self, texts: List[str]) -> List[List[float]]:
        """
        Generate embeddings for a list of texts.
        
        Args:
            texts: List of text strings to embed
            
        Returns:
            List of embedding vectors
        """
        return self.embeddings.embed_documents(texts)
    
    def embed_query(self, query: str) -> List[float]:
        """
        Generate embedding for a single query.
        
        Args:
            query: Query string
            
        Returns:
            Embedding vector
        """
        return self.embeddings.embed_query(query)