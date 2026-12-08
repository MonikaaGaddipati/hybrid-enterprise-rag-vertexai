from typing import List, Dict, Any
from langchain_google_vertexai import ChatVertexAI
from langchain_core.prompts import ChatPromptTemplate
from src.config import settings


SYSTEM_PROMPT = """You are an enterprise technical assistant. Answer the user's question
STRICTLY using the provided context chunks below.

Rules:
1. Every factual claim MUST include an inline citation in the format.
2. If the provided context does not contain enough information to answer the question,
   respond ONLY with: "Insufficient verified context to answer this question."
3. Do not extrapolate, guess, or use outside knowledge.

Context:
{context}
"""


class GroundedRAGChain:
    def __init__(self):
        self.llm = ChatVertexAI(
            model_name=settings.llm_model,
            project=settings.gcp_project_id,
            location=settings.gcp_location,
            temperature=0.0,
        )
        self.prompt = ChatPromptTemplate.from_messages([
            ("system", SYSTEM_PROMPT),
            ("human", "{question}"),
        ])

    def _format_context(self, retrieved_docs: List[Dict[str, Any]]) -> str:
        formatted = []
        for i, doc in enumerate(retrieved_docs, 1):
            formatted.append(
                f"[{i}] (Source: {doc['source']}, Page: {doc['page']})\n{doc['text']}"
            )
        return "\n\n---\n\n".join(formatted)

    def generate(self, question: str, retrieved_docs: List[Dict[str, Any]]) -> Dict[str, Any]:
        if not retrieved_docs:
            return {
                "answer": "Insufficient verified context to answer this question.",
                "citations": [],
            }

        context_str = self._format_context(retrieved_docs)
        chain = self.prompt | self.llm
        response = chain.invoke({"context": context_str, "question": question})

        return {
            "answer": response.content,
            "citations": [
                {"source": d["source"], "page": d["page"], "score": round(d["score"], 4)}
                for d in retrieved_docs
            ],
        }
