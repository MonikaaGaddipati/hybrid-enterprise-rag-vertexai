from typing import List, Dict, Any
import uuid
from fastembed import SparseTextEmbedding
from langchain_google_vertexai import VertexAIEmbeddings
from qdrant_client import QdrantClient, models
from src.config import settings


class HybridIndexer:
    def __init__(self, client: QdrantClient | None = None):
        self.dense_model = VertexAIEmbeddings(
            model_name=settings.embedding_model,
            project=settings.gcp_project_id,
            location=settings.gcp_location,
        )
        self.sparse_model = SparseTextEmbedding(model_name="Qdrant/bm25")
        self.client = client or QdrantClient(path=settings.qdrant_url)
        self._ensure_collection()

    def _ensure_collection(self):
        if not self.client.collection_exists(settings.collection_name):
            self.client.create_collection(
                collection_name=settings.collection_name,
                vectors_config={
                    "dense": models.VectorParams(
                        size=768, distance=models.Distance.COSINE
                    )
                },
                sparse_vectors_config={
                    "sparse": models.SparseVectorParams(
                        modifier=models.Modifier.IDF
                    )
                },
            )

    def index_chunks(self, chunks: List[Dict[str, Any]]) -> int:
        texts = [c["text"] for c in chunks]
        dense_vectors = self.dense_model.embed_documents(texts)
        sparse_vectors = list(self.sparse_model.embed(texts))

        points = []
        for idx, chunk in enumerate(chunks):
            sparse_vec = sparse_vectors[idx]
            points.append(
                models.PointStruct(
                    id=str(uuid.uuid4()),
                    vector={
                        "dense": dense_vectors[idx],
                        "sparse": models.SparseVector(
                            indices=sparse_vec.indices.tolist(),
                            values=sparse_vec.values.tolist(),
                        ),
                    },
                    payload={
                        "text": chunk["text"],
                        "source": chunk["source"],
                        "page": chunk.get("page", 1),
                    },
                )
            )

        self.client.upsert(collection_name=settings.collection_name, points=points)
        return len(points)
