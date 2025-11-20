"""Vector store integration - supports both ChromaDB (free) and Pinecone (paid)."""
from typing import List, Dict, Optional
import uuid

from config import USE_CHROMADB, CHROMADB_PERSIST_DIR, PINECONE_API_KEY, PINECONE_INDEX_NAME


class VectorStore:
    """Manages vector storage and retrieval - supports ChromaDB and Pinecone."""
    
    def __init__(self):
        """Initialize vector store (ChromaDB by default, Pinecone if configured)."""
        if USE_CHROMADB:
            self._init_chromadb()
        else:
            self._init_pinecone()
    
    def _init_chromadb(self):
        """Initialize ChromaDB (free, local)."""
        import chromadb
        from chromadb.config import Settings
        
        self.store_type = "chromadb"
        self.client = chromadb.PersistentClient(
            path=CHROMADB_PERSIST_DIR,
            settings=Settings(anonymized_telemetry=False)
        )
        
        # Get or create collection
        self.collection = self.client.get_or_create_collection(
            name="rag_chatbot",
            metadata={"hnsw:space": "cosine"}
        )
        print(f"Using ChromaDB (local, free) - stored at: {CHROMADB_PERSIST_DIR}")
    
    def _init_pinecone(self):
        """Initialize Pinecone (paid API)."""
        if not PINECONE_API_KEY:
            raise ValueError("PINECONE_API_KEY not found. Set USE_CHROMADB=true for free local storage.")
        
        from pinecone import Pinecone, ServerlessSpec
        
        self.store_type = "pinecone"
        self.pc = Pinecone(api_key=PINECONE_API_KEY)
        self.index_name = PINECONE_INDEX_NAME
        self._ensure_index_exists()
        print(f"Using Pinecone (cloud, paid)")
    
    def _ensure_index_exists(self):
        """Create Pinecone index if it doesn't exist."""
        existing_indexes = [idx.name for idx in self.pc.list_indexes()]
        
        if self.index_name not in existing_indexes:
            print(f"Creating new Pinecone index: {self.index_name}")
            from pinecone import ServerlessSpec
            self.pc.create_index(
                name=self.index_name,
                dimension=1536,  # OpenAI embedding dimension
                metric="cosine",
                spec=ServerlessSpec(cloud="aws", region="us-east-1")
            )
            print(f"Index '{self.index_name}' created successfully!")
        else:
            print(f"Using existing Pinecone index: {self.index_name}")
        
        self.index = self.pc.Index(self.index_name)
    
    def upsert_documents(self, texts: List[str], embeddings: List[List[float]], 
                      metadata: Optional[List[Dict]] = None):
        """
        Upsert documents into the vector store.
        
        Args:
            texts: List of text chunks
            embeddings: List of embedding vectors
            metadata: Optional list of metadata dictionaries
        """
        if len(texts) != len(embeddings):
            raise ValueError("Number of texts must match number of embeddings")
        
        if self.store_type == "chromadb":
            # ChromaDB upsert
            ids = [str(uuid.uuid4()) for _ in texts]
            metadatas = metadata if metadata else [{}] * len(texts)
            
            # Add text to metadata for ChromaDB
            for i, text in enumerate(texts):
                metadatas[i]['text'] = text
            
            self.collection.add(
                ids=ids,
                embeddings=embeddings,
                metadatas=metadatas
            )
            print(f"Successfully upserted {len(texts)} vectors to ChromaDB")
        
        else:
            # Pinecone upsert
            vectors = []
            for i, (text, embedding) in enumerate(zip(texts, embeddings)):
                vector_id = str(uuid.uuid4())
                meta = metadata[i] if metadata and i < len(metadata) else {}
                meta['text'] = text
                
                vectors.append({
                    'id': vector_id,
                    'values': embedding,
                    'metadata': meta
                })
            
            # Upsert in batches
            batch_size = 100
            for i in range(0, len(vectors), batch_size):
                batch = vectors[i:i + batch_size]
                self.index.upsert(vectors=batch)
            
            print(f"Successfully upserted {len(vectors)} vectors to Pinecone")
    
    def query(self, query_embedding: List[float], top_k: int = 5, 
              filter: Optional[Dict] = None) -> List[Dict]:
        """
        Query the vector store for similar vectors.
        
        Args:
            query_embedding: Query embedding vector
            top_k: Number of results to return
            filter: Optional metadata filter
            
        Returns:
            List of matching documents with scores
        """
        if self.store_type == "chromadb":
            # ChromaDB query
            results = self.collection.query(
                query_embeddings=[query_embedding],
                n_results=top_k,
                where=filter
            )
            
            matches = []
            if results['ids'] and len(results['ids'][0]) > 0:
                for i in range(len(results['ids'][0])):
                    matches.append({
                        'text': results['metadatas'][0][i].get('text', ''),
                        'score': 1 - results['distances'][0][i] if 'distances' in results else 0.0,
                        'id': results['ids'][0][i]
                    })
            
            return matches
        
        else:
            # Pinecone query
            results = self.index.query(
                vector=query_embedding,
                top_k=top_k,
                include_metadata=True,
                filter=filter
            )
            
            matches = []
            for match in results.matches:
                matches.append({
                    'text': match.metadata.get('text', ''),
                    'score': match.score,
                    'id': match.id
                })
            
            return matches
    
    def get_stats(self) -> Dict:
        """Get statistics about the vector store."""
        if self.store_type == "chromadb":
            count = self.collection.count()
            return {
                'total_vectors': count,
                'store_type': 'ChromaDB (local, free)',
                'location': CHROMADB_PERSIST_DIR
            }
        else:
            stats = self.index.describe_index_stats()
            return {
                'total_vectors': stats.total_vector_count,
                'dimension': stats.dimension,
                'index_fullness': stats.index_fullness,
                'store_type': 'Pinecone (cloud, paid)'
            }
    
    def delete_all(self):
        """Delete all vectors (use with caution!)."""
        if self.store_type == "chromadb":
            self.client.delete_collection("rag_chatbot")
            print("Deleted ChromaDB collection")
        else:
            self.pc.delete_index(self.index_name)
            print(f"Deleted Pinecone index: {self.index_name}")
