import os
from pydantic import BaseModel, Field
from dotenv import load_dotenv

# Load environment variables from .env file if present
load_dotenv()

class AppSettings(BaseModel):
    # API Keys
    openai_api_key: str = Field(default_factory=lambda: os.getenv("OPENAI_API_KEY", ""))
    
    # Paths
    data_dir: str = Field(default="./data")
    qdrant_path: str = Field(default="./data/qdrant")
    
    # Models
    embedding_model: str = Field(default=os.getenv("EMBEDDING_MODEL", "BAAI/bge-small-en"))
    cross_encoder_model: str = Field(default=os.getenv("CROSS_ENCODER_MODEL", "BAAI/bge-reranker-base"))
    llm_model: str = Field(default=os.getenv("LLM_MODEL", "gpt-3.5-turbo"))
    
    # Chunking
    chunk_size: int = Field(default=int(os.getenv("CHUNK_SIZE", "500")))
    chunk_overlap: int = Field(default=int(os.getenv("CHUNK_OVERLAP", "100")))
    
    # Server
    host: str = Field(default=os.getenv("HOST", "0.0.0.0"))
    port: int = Field(default=int(os.getenv("PORT", "8000")))

# Global settings instance
settings = AppSettings()

# Ensure directories exist
os.makedirs(settings.data_dir, exist_ok=True)
