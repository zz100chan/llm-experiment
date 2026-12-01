# ingest.py
# Goal: load PDFs + Word docs from /data, build a vector index, save it to disk

from llama_index.core import VectorStoreIndex, Settings
from llama_index.embeddings.huggingface import HuggingFaceEmbedding
from llama_index.readers.file import PyMuPDFReader, DocxReader
from pathlib import Path

# --- CONFIG ---
DATA_DIR = "./data"
PERSIST_DIR = "./storage"

# No LLM needed during indexing — only embeddings
Settings.llm = None
Settings.embed_model = HuggingFaceEmbedding(model_name="BAAI/bge-small-en-v1.5")
Settings.chunk_size = 512
Settings.chunk_overlap = 50

# Load PDFs with PyMuPDF (extracts visible text only, no XML junk)
pdf_reader = PyMuPDFReader()
docs = []
for pdf in Path(DATA_DIR).glob("*.pdf"):
    docs.extend(pdf_reader.load_data(file_path=pdf))

# Load Word docs with DocxReader (extracts text, not binary ZIP data)
docx_reader = DocxReader()
for docx in Path(DATA_DIR).glob("*.docx"):
    docs.extend(docx_reader.load_data(file=docx))

print(f"Loaded {len(docs)} document chunks.")

# Build index
index = VectorStoreIndex.from_documents(docs, show_progress=True)

# Save to disk so you don't re-embed every time
index.storage_context.persist(persist_dir=PERSIST_DIR)

print("Indexing complete.")
