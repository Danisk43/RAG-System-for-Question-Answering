import streamlit as st
import os
from pathlib import Path
import tempfile
import shutil
from typing import List, Dict, Any
import json
from dotenv import load_dotenv

# Load environment variables from .env file
load_dotenv()

from rag_system_for_QnA import (
    build_document_chunks,
    create_faiss_index,
    retrieve,
    generate_answer_gemini,
    generate_answer_locally,
    INDEX_PATH,
    DOCSTORE_PATH,
    TOP_K
)

st.set_page_config(
    page_title="RAG Question Answering System",
    page_icon="📚",
    layout="wide"
)

# Initialize session state
if 'index_built' not in st.session_state:
    st.session_state.index_built = False
if 'uploaded_files' not in st.session_state:
    st.session_state.uploaded_files = []
if 'chat_history' not in st.session_state:
    st.session_state.chat_history = []

st.title("📚 RAG Question Answering System")
st.markdown("Upload PDF documents and ask questions based on their content.")

# Sidebar for PDF upload and index building
with st.sidebar:
    st.header("📄 Document Management")
    
    # File uploader
    uploaded_files = st.file_uploader(
        "Upload PDF files",
        type=['pdf'],
        accept_multiple_files=True,
        help="Upload one or more PDF files to build the knowledge base"
    )
    
    # Display uploaded files
    if uploaded_files:
        st.write(f"**{len(uploaded_files)} file(s) uploaded:**")
        for file in uploaded_files:
            st.write(f"- {file.name}")
    
    # Build index button
    if st.button("🔨 Build/Rebuild Index", type="primary", disabled=not uploaded_files):
        with st.spinner("Processing PDFs and building index..."):
            try:
                # Create temporary directory for uploaded PDFs
                temp_dir = Path(tempfile.gettempdir()) / "rag_pdfs"
                temp_dir.mkdir(exist_ok=True)
                
                # Save uploaded files
                pdf_paths = []
                for uploaded_file in uploaded_files:
                    file_path = temp_dir / uploaded_file.name
                    with open(file_path, 'wb') as f:
                        f.write(uploaded_file.getbuffer())
                    pdf_paths.append(file_path)
                
                # Build document chunks
                chunks = build_document_chunks(pdf_paths)
                
                # Create FAISS index
                create_faiss_index(chunks)
                
                st.session_state.index_built = True
                st.session_state.uploaded_files = [f.name for f in uploaded_files]
                st.success(f"✅ Index built successfully with {len(chunks)} chunks!")
                
            except Exception as e:
                st.error(f"❌ Error building index: {str(e)}")
    
    # Display index status
    st.divider()
    if st.session_state.index_built:
        st.success("✅ Index is ready")
        st.write("**Indexed files:**")
        for fname in st.session_state.uploaded_files:
            st.write(f"- {fname}")
    else:
        if INDEX_PATH.exists() and DOCSTORE_PATH.exists():
            st.info("ℹ️ Existing index found")
            if st.button("Use Existing Index"):
                st.session_state.index_built = True
                st.rerun()
        else:
            st.warning("⚠️ No index built yet")
    
    # Settings
    st.divider()
    st.header("⚙️ Settings")
    use_gemini = st.checkbox(
        "Use Gemini AI",
        value=bool(os.getenv("GEMINI_API_KEY")),
        help="Use Gemini for answer generation (requires API key)"
    )
    
    if use_gemini and not os.getenv("GEMINI_API_KEY"):
        st.warning("⚠️ GEMINI_API_KEY not set in environment")
    
    num_results = st.slider("Number of retrieved chunks", 1, 10, TOP_K)
    
    # Clear chat button
    if st.button("🗑️ Clear Chat History"):
        st.session_state.chat_history = []
        st.rerun()

# Main content area
col1, col2 = st.columns([2, 1])

with col1:
    st.header("💬 Ask Questions")
    
    # Display chat history
    for i, chat in enumerate(st.session_state.chat_history):
        with st.chat_message("user"):
            st.write(chat["question"])
        with st.chat_message("assistant"):
            st.write(chat["answer"])
            if chat.get("sources"):
                with st.expander("📖 View Sources"):
                    for j, source in enumerate(chat["sources"], 1):
                        st.markdown(f"**Source {j}:** {source['source_title']} - Page {source['page']} (Score: {source['score']:.3f})")
                        st.text(source['text'][:300] + "...")
                        st.divider()
    
    # Question input
    if st.session_state.index_built or (INDEX_PATH.exists() and DOCSTORE_PATH.exists()):
        question = st.chat_input("Ask a question about your documents...")
        
        if question:
            # Add user question to chat
            with st.chat_message("user"):
                st.write(question)
            
            # Retrieve and generate answer
            with st.chat_message("assistant"):
                with st.spinner("Searching documents..."):
                    try:
                        # Retrieve relevant chunks
                        retrieved = retrieve(question, k=num_results)
                        
                        # Generate answer
                        if use_gemini and os.getenv("GEMINI_API_KEY"):
                            result = generate_answer_gemini(question, retrieved)
                        else:
                            result = generate_answer_locally(question, retrieved)
                        
                        st.write(result["answer"])
                        
                        # Show sources
                        if retrieved:
                            with st.expander("📖 View Sources"):
                                for j, source in enumerate(retrieved, 1):
                                    st.markdown(f"**Source {j}:** {source['source_title']} - Page {source['page']} (Score: {source['score']:.3f})")
                                    st.text(source['text'][:300] + "...")
                                    st.divider()
                        
                        # Add to chat history
                        st.session_state.chat_history.append({
                            "question": question,
                            "answer": result["answer"],
                            "sources": retrieved
                        })
                        
                    except Exception as e:
                        st.error(f"❌ Error: {str(e)}")
    else:
        st.info("👈 Please upload PDFs and build the index first using the sidebar.")

with col2:
    st.header("ℹ️ About")
    st.markdown("""
    This RAG (Retrieval-Augmented Generation) system allows you to:
    
    1. **Upload** multiple PDF documents
    2. **Build** a searchable index using FAISS
    3. **Ask** questions about the content
    4. **Get** AI-generated answers with source citations
    
    ### How it works:
    - Documents are split into chunks
    - Chunks are embedded using sentence transformers
    - Questions retrieve relevant chunks
    - AI generates answers based on retrieved context
    
    ### Features:
    - ✅ Multiple PDF support
    - ✅ Semantic search with FAISS
    - ✅ Gemini AI integration
    - ✅ Source citations
    - ✅ Chat history
    """)
    
    st.divider()
    st.markdown("**💡 Tip:** Set `GEMINI_API_KEY` environment variable to use Gemini AI for better answers!")
