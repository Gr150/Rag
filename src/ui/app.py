import streamlit as st
import os
import sys

# Ensure src namespace works directly
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '../..')))

from src.ingestion.ingest_pipeline import IngestionPipeline
from src.retrieval.hybrid_retriever import HybridRetriever
from src.reranking.cross_encoder import Reranker
from src.generation.generator import AnswerGenerator
from src.config import settings
from src.utils.logger import setup_logger

logger = setup_logger(__name__)

st.set_page_config(page_title="Ask My Docs", page_icon="📚", layout="wide")

# Initialize models in session state to avoid reloading on every interaction
if "models_initialized" not in st.session_state:
    with st.spinner("Initializing models... This may take a moment."):
        try:
            st.session_state.retriever = HybridRetriever()
            st.session_state.reranker = Reranker()
            st.session_state.generator = AnswerGenerator()
            st.session_state.models_initialized = True
            logger.info("Models initialized in Streamlit session state.")
        except Exception as e:
            st.error(f"Failed to initialize models. Check your API keys and configuration. Error: {e}")
            st.stop()

if "messages" not in st.session_state:
    st.session_state.messages = []

# --- Sidebar ---
with st.sidebar:
    st.title("📁 Document Management")
    st.write("Upload documents to your knowledge base.")
    
    uploaded_files = st.file_uploader(
        "Upload PDF, TXT, or MD files",
        type=["pdf", "txt", "md"],
        accept_multiple_files=True
    )
    
    if st.button("Ingest Uploaded Documents", type="primary"):
        if uploaded_files:
            # Save files to data directory
            saved_count = 0
            for uploaded_file in uploaded_files:
                file_path = os.path.join(settings.data_dir, uploaded_file.name)
                with open(file_path, "wb") as f:
                    f.write(uploaded_file.getbuffer())
                saved_count += 1
            
            st.success(f"Saved {saved_count} file(s) to '{settings.data_dir}'.")
            
            # Run Ingestion
            with st.spinner("Ingesting and embedding documents..."):
                try:
                    # Release Qdrant lock held by active retriever
                    if "retriever" in st.session_state:
                        if hasattr(st.session_state.retriever.vector_retriever.qdrant_manager.client, 'close'):
                            st.session_state.retriever.vector_retriever.qdrant_manager.client.close()

                    pipeline = IngestionPipeline()
                    pipeline.run()
                    
                    # Re-initialize models
                    st.session_state.retriever = HybridRetriever()
                    st.session_state.reranker = Reranker()
                    st.session_state.generator = AnswerGenerator()
                    
                    st.success("Ingestion complete! You can now query your documents.")
                except Exception as e:
                    st.error(f"Ingestion failed: {e}")
        else:
            st.warning("Please upload files first.")
            
    st.divider()
    st.markdown("### Settings")
    st.markdown(f"**Data Directory:** `{settings.data_dir}`")
    st.markdown(f"**Embedding Model:** `{settings.embedding_model}`")

# --- Main Interface ---
st.title("📚 Ask My Docs RAG")
st.markdown("Ask questions about your ingested documents.")

# Display chat messages from history on app rerun
for message in st.session_state.messages:
    with st.chat_message(message["role"]):
        st.markdown(message["content"])
        if "citations" in message and message["citations"]:
             with st.expander("Sources", expanded=False):
                 for citation in message["citations"]:
                     st.markdown(f"- {citation}")

# React to user input
if prompt := st.chat_input("What is this document about?"):
    # Display user message in chat message container
    st.chat_message("user").markdown(prompt)
    # Add user message to chat history
    st.session_state.messages.append({"role": "user", "content": prompt})

    # Generate assistant response
    with st.chat_message("assistant"):
        message_placeholder = st.empty()
        
        with st.spinner("Retrieving and generating answer..."):
            try:
                # 1. Retrieve
                docs = st.session_state.retriever.retrieve(prompt, top_k=20)
                # 2. Rerank
                reranked_docs = st.session_state.reranker.rerank(prompt, docs, top_k=5)
                # 3. Generate
                response = st.session_state.generator.generate(prompt, reranked_docs)
                
                answer = response["answer"]
                citations = response.get("citations", [])
                
                message_placeholder.markdown(answer)
                
                if citations:
                    with st.expander("Sources", expanded=False):
                        for citation in citations:
                            st.markdown(f"- {citation}")
                
            except Exception as e:
                answer = f"Error generating answer: {e}"
                message_placeholder.error(answer)
                citations = []
                
        # Add assistant response to chat history
        st.session_state.messages.append(
            {"role": "assistant", "content": answer, "citations": citations}
        )
