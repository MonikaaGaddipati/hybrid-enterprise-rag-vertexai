from pydantic_settings import BaseSettings


class Settings(BaseSettings):
    gcp_project_id: str = "your-gcp-project-id"
    gcp_location: str = "us-central1"
    embedding_model: str = "text-embedding-004"
    llm_model: str = "gemini-2.5-flash"
    qdrant_url: str = "./qdrant_local_db"
    collection_name: str = "enterprise_docs"
    top_k_retrieval: int = 20
    top_k_rerank: int = 5
    min_faithfulness_score: float = 0.85

    class Config:
        env_file = ".env"


settings = Settings()
