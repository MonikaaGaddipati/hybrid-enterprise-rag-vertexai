from typing import List, Dict, Any
from fastembed import SparseTextEmbedding
from langchain_google_vertexai import VertexAIEmbeddings
from qdrant_client import QdrantClient, models
from src.config import settings


class HybridRetriever:
    def __init__(self, client: QdrantClient | None = None):
        self.client = client or QdrantClient(path=settings.qdrant_url)
        self.dense_model = VertexAIEmbeddings(
            model_name=settings.embedding_model,
            project=settings.gcp_project_id,
            location=settings.gcp_location,
        )
        self.sparse_model = SparseTextEmbedding(model_name="Qdrant/bm25")

    def search(self, query: str, limit: int = settings.top_k_rerank) -> List[Dict[str, Any]]:
        if not self.client.collection_exists(settings.collection_name):
            return []

        dense_query = self.dense_model.embed_query(query)
        sparse_query = next(self.sparse_model.embed([query]))

        results = self.client.query_points(
            collection_name=settings.collection_name,
            prefetch=[
                models.Prefetch(
                    query=dense_query,
                    using="dense",
                    limit=settings.top_k_retrieval,
                ),
                models.Prefetch(
                    query=models.SparseVector(
                        indices=sparse_query.indices.tolist(),
                        values=sparse_query.values.tolist(),
                    ),
                    using="sparse",
                    limit=settings.top_k_retrieval,
                ),
            ],
            query=models.FusionQuery(fusion=models.Fusion.RRF),
            limit=limit,
        )

        return [
            {
                "id": point.id,
                "score": point.score,
                "text": point.payload["text"],
                "source": point.payload["source"],
                "page": point.payload["page"],
            }
            for point in results.points
        ]
