import tempfile
import streamlit as st
from qdrant_client import QdrantClient
from src.config import settings
from src.ingestion.chunker import parse_and_chunk_pdf
from src.ingestion.indexer import HybridIndexer
from src.retrieval.hybrid_search import HybridRetriever
from src.generation.rag_chain import GroundedRAGChain

st.set_page_config(page_title="Hybrid Enterprise RAG | Vertex AI", layout="wide")
st.title("Hybrid Enterprise RAG Pipeline (Vertex AI + BM25)")
st.caption("Dense Semantic Search + Sparse Keyword Retrieval with Grounded Citations")

if "qdrant_client" not in st.session_state:
    st.session_state.qdrant_client = QdrantClient(path=settings.qdrant_url)

with st.sidebar:
    st.header("1. Ingest Enterprise PDF")
    uploaded_file = st.file_uploader("Upload PDF Document", type=["pdf"])
    if uploaded_file and st.button("Index Document", type="primary"):
        with st.spinner("Chunking and generating Hybrid Embeddings..."):
            with tempfile.NamedTemporaryFile(delete=False, suffix=".pdf") as tmp:
                tmp.write(uploaded_file.read())
                chunks = parse_and_chunk_pdf(tmp.name, uploaded_file.name)
            indexer = HybridIndexer(client=st.session_state.qdrant_client)
            count = indexer.index_chunks(chunks)
            st.success(f"Indexed {count} chunks from {uploaded_file.name}")

query = st.text_input("Ask a question grounded in your indexed documents:")
if query:
    with st.spinner("Running Hybrid Search (RRF) & Grounded Gemini Generation..."):
        retriever = HybridRetriever(client=st.session_state.qdrant_client)
        docs = retriever.search(query)
        rag = GroundedRAGChain()
        result = rag.generate(query, docs)

    col1, col2 = st.columns([3, 2])
    with col1:
        st.subheader("Grounded Answer")
        st.markdown(result["answer"])
    with col2:
        st.subheader("Retrieved Evidence (RRF Ranked)")
        for idx, doc in enumerate(docs, 1):
            with st.expander(f"[{idx}] {doc['source']} — Page {doc['page']} (Score: {doc['score']:.4f})"):
                st.write(doc["text"])
