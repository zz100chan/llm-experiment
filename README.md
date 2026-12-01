# Biocontrol RAG — an evaluation experiment

An experiment project, not a product. I built a small retrieval-augmented generation
(RAG) pipeline over scientific literature in my own research field (biological pest
control in greenhouses), then used it to test a single question:
**does adding a cross-encoder reranker improve retrieval and answer quality, and can
I measure that reliably?**

The pipeline itself was built by following a LlamaIndex tutorial and is deliberately
ordinary. The point of the project is the hypothesis → measure → intervene →
measure-again loop, plus an honest look at how much the measurements can be trusted.

## Setup

| Component  | Choice |
|------------|--------|
| Framework  | LlamaIndex |
| Parsing    | PyMuPDF (PDF), DocxReader (Word) |
| Chunking   | fixed-size, 512 tokens, 50 overlap |
| Embeddings | `BAAI/bge-small-en-v1.5` (local) |
| Reranker   | `BAAI/bge-reranker-base` cross-encoder (local) |
| Generator  | OpenAI `gpt-4o-mini` |
| Evaluation | RAGAS — faithfulness, answer relevancy, context precision; judge `gpt-4o-mini` |

**Corpus.** A small set of scientific papers on greenhouse biocontrol (predatory bugs,
predatory mites and their prey), including two of my own published papers. They are not
included in this repository (copyright), so the index in `storage/` is not included
either. To run the pipeline, put your own PDFs/Word files in `data/`.

**Questions.** Six questions with hand-written ground-truth answers (`eval/qa.json`),
written by me because I know the domain:

- *Factual* (3): answerable from a single document
- *Cross-document* (2): need information combined from several documents
- *Inference* (1): asks what is missing across the literature

Question ids are not consecutive: the original set had ten questions, and four that
concern unpublished work were removed before publishing. All scores below are
recomputed on the remaining six.

## What I tested

| Run | Date | Retrieval |
|-----|------|-----------|
| 1 — baseline | 2026-04-18 | top-2 by cosine similarity |
| 2 — baseline (repeat) | 2026-04-25 | same as run 1 |
| 3 — reranker | 2026-04-25 | top-8 by cosine similarity → cross-encoder reranks → keep top 3 |

Hypothesis: with only two chunks retrieved by embedding similarity, cross-document
questions miss relevant chunks. Retrieving more candidates and letting a cross-encoder
pick the best three should raise context precision, especially for cross-document questions.

## Results

Mean RAGAS scores (n = 6 questions):

| Run | Faithfulness | Answer relevancy | Context precision |
|-----|-------------:|-----------------:|------------------:|
| 1 — baseline | 0.60 | 0.90 | 0.58 |
| 2 — baseline (repeat) | 0.72 | 0.89 | 0.50 |
| 3 — reranker | 0.67 | 0.87 | 0.61 |

By question type (run 2 vs run 3, same day):

| Category | Faithfulness | Answer relevancy | Context precision |
|----------|-------------:|-----------------:|------------------:|
| Factual (3) | 0.89 → 0.67 | 0.89 → 0.88 | 0.50 → 0.33 |
| Cross-document (2) | 0.31 → 0.50 | 0.93 → 0.91 | 0.25 → 0.83 |
| Inference (1) | 1.00 → 1.00 | 0.77 → 0.78 | 1.00 → 1.00 |

Per-question scores, answers and ground truths are in `eval/results/`; retrieved
chunks were removed because they contain text from the source documents.

## What I take from it

- **Run-to-run noise is about as large as some of the effects.** Runs 1 and 2 have
  identical configuration, yet overall faithfulness moved by 0.12 and context precision
  by 0.08. The overall changes from the reranker are inside that range, so I don't claim
  them as improvements.
- **The effect that stands out from the noise is cross-document context precision**:
  0.25 → 0.83 (run 1 baseline: 0.50). That matches the hypothesis: retrieving more
  candidates and reranking helps when the relevant information is spread over several
  documents. It rests on two questions, so it is a signal, not a result.
- **Factual questions got worse.** Context precision dropped 0.50 → 0.33. The reranker
  scores relevance to the question, not usefulness for the answer; with single-document
  questions the top-2 cosine hits were often already right, and reranking from a wider
  pool sometimes promoted a related but less useful chunk.
- **Better retrieval did not lead to better answers.** Answer relevancy was already high (~0.9)
  and did not change; faithfulness moved in opposite directions for factual and
  cross-document questions. Retrieval metrics and generation metrics need to be read
  separately.

## Limitations

- Six questions, one of them in the inference category. Category-level numbers are
  based on 1–3 questions and should be read as indicative only.
- The published scores are a subset of runs made with ten questions on a corpus that
  also contained two further documents that are not part of this write-up; retrieval for
  the remaining questions could draw on those documents too.
- Single run per configuration (apart from the repeated baseline); no confidence intervals.
- The judge is the same model as the generator (`gpt-4o-mini`), which tends to inflate scores.
- Ground truth is written by one person (me); its quality caps what the evaluation can show.

## What I would try next

- Repeat each configuration several times and report the spread before comparing.
- Hybrid retrieval (BM25 + dense) for questions with specific technical terms
  (species names, model names), possibly routed by query type.
- A different judge model from the generator.
- More questions, particularly cross-document and inference.

## Running it

```bash
python -m venv .venv && .venv/Scripts/activate      # Windows
pip install -r requirements.txt
cp .env.example .env                                 # add your OpenAI API key
# put documents in data/
python src/ingest.py        # build the index into storage/
python src/query.py         # answer eval/questions.txt
python eval/run_ragas.py    # score eval/qa.json with RAGAS -> eval/*.csv
```

The code is set to the reranker configuration (run 3). For the baseline, use
`index.as_query_engine()` without the reranker (LlamaIndex default `similarity_top_k=2`).

## Files

```
src/ingest.py        load documents, chunk, embed, persist index
src/query.py         load index, answer questions with reranked retrieval
eval/qa.json         6 questions + ground truth
eval/run_ragas.py    run the pipeline on qa.json and score with RAGAS
eval/results/        per-question scores for runs 1–3
note.txt             working notes on what the metrics capture
```
