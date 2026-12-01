# query.py
# Goal: load saved index, query it, return answer + sources

from llama_index.core import StorageContext, load_index_from_storage, Settings
from llama_index.llms.openai import OpenAI
from llama_index.embeddings.huggingface import HuggingFaceEmbedding
from llama_index.core.postprocessor import SentenceTransformerRerank
from dotenv import load_dotenv
import os

# --- CONFIG ---
PERSIST_DIR = "./storage"

load_dotenv()

# Must match what was used in ingest.py
Settings.llm = OpenAI(model="gpt-4o-mini", api_key=os.getenv("OPENAI_API_KEY"))
Settings.embed_model = HuggingFaceEmbedding(model_name="BAAI/bge-small-en-v1.5")

storage_context = StorageContext.from_defaults(persist_dir=PERSIST_DIR)
index = load_index_from_storage(storage_context)


# Retrieve 8 candidates by cosine similarity, cross-encoder reranks, keep top 3
reranker = SentenceTransformerRerank(model="BAAI/bge-reranker-base", top_n=3)
query_engine = index.as_query_engine(similarity_top_k=8, node_postprocessors=[reranker])


# Load questions from file and run each one
with open("eval/questions.txt") as f:
    questions = [line.strip().split(". ", 1)[1] for line in f if line.strip() and not line.startswith("#")]

for i, question in enumerate(questions, 1):
    print(f"\n{'='*60}")
    print(f"Q{i}: {question}")
    print(f"{'='*60}")
    response = query_engine.query(question)
    print(response)
