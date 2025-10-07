# indexer.py
import os
import json
import numpy as np
from pypdf import PdfReader
from sentence_transformers import SentenceTransformer
import faiss
from tqdm import tqdm

EMBED_MODEL_NAME = "all-MiniLM-L6-v2"  
INDEX_DIR = "data"
INDEX_FILE = os.path.join(INDEX_DIR, "index.faiss")
META_FILE = os.path.join(INDEX_DIR, "meta.json")
EMBED_DIM = 384  

os.makedirs(INDEX_DIR, exist_ok=True)

class PDFIndexer:
    def __init__(self, embed_model_name=EMBED_MODEL_NAME):
        self.embed_model = SentenceTransformer(embed_model_name)

    def extract_text(self, pdf_path):
        reader = PdfReader(pdf_path)
        text = []
        for p in reader.pages:
            try:
                txt = p.extract_text()
                if txt:
                    text.append(txt)
            except Exception:
                pass
        return "\n\n".join(text)

    def chunk_text(self, text, chunk_size=1000, overlap=200):
        chunks = []
        start = 0
        while start < len(text):
            end = min(start + chunk_size, len(text))
            chunk = text[start:end].strip()
            if chunk:
                chunks.append(chunk)
            if end == len(text):
                break
            start = end - overlap
        return chunks

    def embeddings(self, texts, batch_size=32):
        return self.embed_model.encode(texts, show_progress_bar=True,
                                       convert_to_numpy=True, batch_size=batch_size)

    def build_index(self, pdf_path, chunk_size=1000, overlap=200):
        raw_text = self.extract_text(pdf_path)
        chunks = self.chunk_text(raw_text, chunk_size, overlap)
        embeddings = self.embeddings(chunks)
        index = faiss.IndexFlatL2(EMBED_DIM)
        index.add(embeddings.astype("float32"))
        faiss.write_index(index, INDEX_FILE)
        with open(META_FILE, "w", encoding="utf-8") as f:
            json.dump({"chunks": chunks}, f, indent=2)
        return len(chunks)

    def load_index_and_meta(self):
        index = faiss.read_index(INDEX_FILE)
        with open(META_FILE, "r", encoding="utf-8") as f:
            meta = json.load(f)
        return index, meta

    def query(self, query_text, top_k=5):
        index, meta = self.load_index_and_meta()
        q_emb = self.embed_model.encode([query_text], convert_to_numpy=True)
        D, I = index.search(q_emb.astype("float32"), top_k)
        results = []
        for idx, score in zip(I[0], D[0]):
            results.append({"index": int(idx), "score": float(score), "text": meta["chunks"][idx]})
        return results
