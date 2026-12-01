# run_ragas.py
# Run all questions through the RAG pipeline and score them with RAGAS.
# Output: eval/<run>_<date>.csv

import json
import os
from datetime import date
from pathlib import Path

import pandas as pd
from dotenv import load_dotenv

from llama_index.core import Settings, StorageContext, load_index_from_storage
from llama_index.embeddings.huggingface import HuggingFaceEmbedding
from llama_index.llms.openai import OpenAI
from llama_index.core.postprocessor import SentenceTransformerRerank

from datasets import Dataset
from ragas import evaluate
from ragas.metrics import faithfulness, answer_relevancy, context_precision
from ragas.llms import LangchainLLMWrapper
from ragas.embeddings import LangchainEmbeddingsWrapper
from langchain_openai import ChatOpenAI
from langchain_huggingface import HuggingFaceEmbeddings

# --- CONFIG ---
PERSIST_DIR = "./storage"
QA_PATH = Path("./eval/qa.json")
OUT_DIR = Path("./eval")

load_dotenv()
api_key = os.getenv("OPENAI_API_KEY")

# Same models as ingest/query so the eval reflects the real pipeline
Settings.llm = OpenAI(model="gpt-4o-mini", api_key=os.getenv("OPENAI_API_KEY"))
Settings.embed_model = HuggingFaceEmbedding(model_name="BAAI/bge-small-en-v1.5")

# --- LOAD INDEX + Q/A ---
storage_context = StorageContext.from_defaults(persist_dir=PERSIST_DIR)
index = load_index_from_storage(storage_context)
reranker = SentenceTransformerRerank(model="BAAI/bge-reranker-base", top_n=3)
query_engine = index.as_query_engine(similarity_top_k=8, node_postprocessors=[reranker])

with open(QA_PATH, "r", encoding="utf-8") as f:
    qa = json.load(f)

# --- RUN RAG ON EACH QUESTION ---
rows = []
for item in qa:
    print(f"Querying {item['id']}...")
    response = query_engine.query(item["question"])
    rows.append({
        "id": item["id"],
        "category": item["category"],
        "question": item["question"],
        "answer": str(response),
        "contexts": [n.node.get_content() for n in response.source_nodes],
        "ground_truth": item["ground_truth"],
    })

# RAGAS expects specific column names. "reference" is the new name for ground_truth.
ds = Dataset.from_list([
    {
        "question": r["question"],
        "answer": r["answer"],
        "contexts": r["contexts"],
        "ground_truth": r["ground_truth"],
        "reference": r["ground_truth"],
    }
    for r in rows
])

# --- RAGAS judge: same model as the generator, which tends to inflate scores ---
judge_llm = LangchainLLMWrapper(ChatOpenAI(model="gpt-4o-mini", api_key=os.getenv("OPENAI_API_KEY")))
judge_embed = LangchainEmbeddingsWrapper(HuggingFaceEmbeddings(model_name="BAAI/bge-small-en-v1.5"))

result = evaluate(
    ds,
    metrics=[faithfulness, answer_relevancy, context_precision],
    llm=judge_llm,
    embeddings=judge_embed,
)

# --- SAVE ---
df = result.to_pandas()
df.insert(0, "id", [r["id"] for r in rows])
df.insert(1, "category", [r["category"] for r in rows])

OUT_DIR.mkdir(exist_ok=True)
out_path = OUT_DIR / f"reranker_{date.today().isoformat()}.csv"
df.to_csv(out_path, index=False)

print(f"\nSaved {out_path}")
print("\n--- Overall scores ---")
print(df[["faithfulness", "answer_relevancy", "context_precision"]].mean())
print("\n--- By category ---")
print(df.groupby("category")[["faithfulness", "answer_relevancy", "context_precision"]].mean())
