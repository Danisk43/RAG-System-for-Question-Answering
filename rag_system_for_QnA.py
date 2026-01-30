
import os
import json
from pathlib import Path
from typing import List, Dict, Any
import numpy as np
import faiss
import PyPDF2
from sentence_transformers import SentenceTransformer
import textwrap
import google.generativeai as genai
import time
from dotenv import load_dotenv

# Load environment variables from .env file
load_dotenv()

DATA_DIR = Path(".")
PDF_FILES = [
    DATA_DIR / "1706.03762v7.pdf",
    DATA_DIR / "2005.11401v4.pdf",
    DATA_DIR / "2005.14165v4.pdf"
]  
INDEX_PATH = DATA_DIR / "rag_faiss.index"
DOCSTORE_PATH = DATA_DIR / "rag_docstore.json"
EMBED_MODEL_NAME = "all-MiniLM-L6-v2"   
CHUNK_SIZE = 900         
CHUNK_OVERLAP = 200
TOP_K = 5                
NORMALIZE = True       
GEMINI_MODEL = "gemini-2.5-flash-lite"  

genai.configure(api_key=os.getenv("GEMINI_API_KEY", None))

def extract_pages_from_pdf(pdf_path: Path) -> List[Dict[str, Any]]:
    """Return list of dicts with page_num and text for each page in pdf."""
    reader = PyPDF2.PdfReader(str(pdf_path))
    pages = []
    for i, page in enumerate(reader.pages):
        txt = page.extract_text() or ""
        pages.append({"page_num": i + 1, "text": txt})
    return pages

def chunk_text(text: str, chunk_size: int = CHUNK_SIZE, overlap: int = CHUNK_OVERLAP):
    """Chunk a single page/text into overlapping chunks (character-based)."""
    if not text:
        return []
    chunks = []
    start = 0
    n = len(text)
    while start < n:
        end = min(n, start + chunk_size)
        chunk = text[start:end].strip()
        if chunk:
            chunks.append({"char_start": start, "char_end": end, "text": chunk})
        if end == n:
            break
        start = end - overlap
    return chunks

def build_document_chunks(pdf_paths: List[Path]) -> List[Dict[str, Any]]:
    """Load PDFs, split into chunks and return chunk metadata list."""
    all_chunks = []
    for doc_id, pdf in enumerate(pdf_paths):
        print(f"[+] Reading {pdf} ...")
        pages = extract_pages_from_pdf(pdf)
        for page in pages:
            page_num = page["page_num"]
            text = page["text"]
            page_chunks = chunk_text(text)
            for i, ch in enumerate(page_chunks):
                chunk_meta = {
                    "doc_id": doc_id,
                    "source_file": pdf.name,
                    "source_title": Path(pdf).stem,
                    "page": page_num,
                    "chunk_index": i,
                    "char_start": ch["char_start"],
                    "char_end": ch["char_end"],
                    "text": ch["text"]
                }
                all_chunks.append(chunk_meta)
    print(f"[+] Created {len(all_chunks)} chunks.")
    return all_chunks

def create_faiss_index(chunks: List[Dict[str, Any]],
                       embed_model_name: str = EMBED_MODEL_NAME,
                       index_path: Path = INDEX_PATH,
                       docstore_path: Path = DOCSTORE_PATH):
    """Create embeddings for chunks and save FAISS index + docstore metadata."""
    if not chunks:
        raise ValueError("No chunks provided for indexing.")
    print("[+] Loading embedder:", embed_model_name)
    embedder = SentenceTransformer(embed_model_name)
    dim = embedder.get_sentence_embedding_dimension()
    print("[+] Embedding dimension:", dim)

    index = faiss.IndexFlatIP(dim)

    metadata_store = []
    batch_size = 64
    embeddings = []

    print("[+] Computing embeddings in batches ...")
    for i in range(0, len(chunks), batch_size):
        batch = chunks[i:i + batch_size]
        texts = [c["text"] for c in batch]
        embs = embedder.encode(texts, convert_to_numpy=True, show_progress_bar=False)
        
        if NORMALIZE:
            norms = np.linalg.norm(embs, axis=1, keepdims=True)
            norms[norms == 0] = 1.0
            embs = embs / norms
        embeddings.append(embs.astype("float32"))
        metadata_store.extend(batch)

    matrix = np.vstack(embeddings).astype("float32")
    print(f"[+] Adding {matrix.shape[0]} embeddings to FAISS index ...")
    index.add(matrix)
    faiss.write_index(index, str(index_path))
    with open(docstore_path, "w", encoding="utf8") as f:
        json.dump(metadata_store, f, ensure_ascii=False, indent=2)
    print("[+] Index and docstore saved:", index_path, docstore_path)
    return index, metadata_store


def load_index_and_store(index_path: Path = INDEX_PATH, docstore_path: Path = DOCSTORE_PATH, embed_model_name: str = EMBED_MODEL_NAME):
    embedder = SentenceTransformer(embed_model_name)
    if not index_path.exists():
        raise FileNotFoundError(f"FAISS index not found at {index_path}")
    index = faiss.read_index(str(index_path))
    with open(docstore_path, "r", encoding="utf8") as f:
        metadata_store = json.load(f)
    return embedder, index, metadata_store

def retrieve(query: str, k: int = TOP_K, embed_model_name: str = EMBED_MODEL_NAME):
    embedder, index, docstore = load_index_and_store(embed_model_name=embed_model_name)
    qvec = embedder.encode([query], convert_to_numpy=True)
    if NORMALIZE:
        qvec = qvec / np.linalg.norm(qvec, axis=1, keepdims=True)
    qvec = qvec.astype("float32")
    D, I = index.search(qvec, k)
    results = []
    for score, idx in zip(D[0], I[0]):
        md = docstore[idx]
        results.append({
            "score": float(score),
            "source_file": md["source_file"],
            "source_title": md.get("source_title"),
            "page": md["page"],
            "chunk_index": md["chunk_index"],
            "text": md["text"]
        })
    return results


def generate_answer_locally(query: str, retrieved: List[Dict[str, Any]], max_excerpt_chars=400):
    """
    Very conservative generator:
    - If retrieved evidence contains keywords from query, returns concise answer assembled from retrieved text.
    - Always lists sources used like: [SourceTitle — page X].
    This is deterministic and avoids external LLM usage.
    """
    if not retrieved:
        return {"answer": "No relevant documents found.", "sources": []}


    excerpts = []
    used_sources = []
    for r in retrieved:
        excerpt = r["text"][:max_excerpt_chars].replace("\n", " ").strip()
        excerpts.append(excerpt)
        used_sources.append(f"[{r['source_title']} — page {r['page']}]")


    assembled = " ".join(excerpts[:2])
    
    assembled_short = (assembled[:800] + "...") if len(assembled) > 800 else assembled

    answer = textwrap.shorten(assembled_short, width=800, placeholder="...")
    return {
        "answer": f"{answer}\n\nSOURCES: {'; '.join(dict.fromkeys(used_sources))}",
        "sources": list(dict.fromkeys(used_sources))
    }
    

PROMPT_TEMPLATE = """You are an assistant answering a technical question using ONLY the evidence below.
Cite sources in the form: [SourceTitle — page X] next to statements or at the end.

Question:
{query}

Evidence:
{evidence}

Instructions:
- Use only the Evidence; if evidence is insufficient, say "Insufficient evidence in provided documents to answer."
- Provide a concise answer (2-6 sentences), then an explicit SOURCES line.

Answer:
"""

def make_evidence_text(retrieved: List[Dict[str, Any]]):
    parts = []
    for i, r in enumerate(retrieved, start=1):
        header = f"CHUNK {i} | {r['source_title']} — page {r['page']} | score {r['score']:.3f}"
        parts.append(f"{header}\n{r['text']}\n")
    return "\n".join(parts)

def generate_answer_gemini(query: str, retrieved: List[Dict[str, Any]], model: str = GEMINI_MODEL, temperature: float = 0.0):
    gemini_api_key = os.getenv("GEMINI_API_KEY", None)
    if gemini_api_key is None:
        raise RuntimeError("Gemini API key not set in environment and gemini asked for generation.")
    evidence = make_evidence_text(retrieved)
    prompt = PROMPT_TEMPLATE.format(query=query, evidence=evidence)
    
    system_instruction = "You are a helpful and precise scientific assistant."
    full_prompt = f"{system_instruction}\n\n{prompt}"
    
    model_instance = genai.GenerativeModel(model)
    generation_config = genai.GenerationConfig(
        temperature=temperature,
        max_output_tokens=512
    )
    
    resp = model_instance.generate_content(
        full_prompt,
        generation_config=generation_config
    )
    text = resp.text
    return {"answer": text, "sources": [r for r in retrieved]}


def pretty_print_retrieved(retrieved: List[Dict[str, Any]]):
    for i, r in enumerate(retrieved, 1):
        print(f"--- RETRIEVED {i} (score {r['score']:.4f}) ---")
        print(f"{r['source_title']} — page {r['page']}")
        print(r['text'][:600].replace("\n", " "))
        print()


def run_full_pipeline_example():
    
    chunks = build_document_chunks(PDF_FILES)


    create_faiss_index(chunks)


    queries = [
        "What are the two sub-layers in each encoder layer of the Transformer?",
        "Explain how positional encoding is implemented and why it is necessary.",
        "What are the main components of a RAG model and how do they interact?"
    ]

    for q in queries:
        print("\n=== QUERY:", q)
        retrieved = retrieve(q, k=TOP_K)
        pretty_print_retrieved(retrieved)


        try:
            gemini_api_key = os.getenv("GEMINI_API_KEY", None)
            if gemini_api_key:
                print("[*] Generating with Gemini LLM ...")
                out = generate_answer_gemini(q, retrieved)
                print(out["answer"])
            else:
                print("[*] Generating with local evidence-assembler ...")
                out = generate_answer_locally(q, retrieved)
                print(out["answer"])
        except Exception as e:
            print("[!] Generation failed:", e)
            print("[*] Falling back to local generator.")
            out = generate_answer_locally(q, retrieved)
            print(out["answer"])

if __name__ == "__main__":
    start = time.time()
    
    run_full_pipeline_example()
    print("Elapsed:", time.time() - start)
