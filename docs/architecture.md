# Architecture

## How a document becomes searchable

1. **Load.** `ingestion/loader.py` reads a policy and checks its metadata: ID, title, version, effective date, owner, department and classification. It also records a SHA-256 fingerprint of the file, so a citation can be traced to the exact content it came from.
2. **Chunk.** `ingestion/chunking.py` splits the policy by section. Each chunk carries the document's metadata.
3. **Index.** `retrieval/keyword.py` builds a BM25 index over the chunks, and `retrieval/semantic.py` turns each chunk into a vector.
4. **Search.** Any retriever takes a question and returns ranked chunks, each with a citation such as `TRV-001 v3.2, section 6 (Receipts)`.
5. **Answer.** `answering/answerer.py` takes the five closest sections, asks a local language model to read each policy separately, compares the rules if two policies answer, and checks the result.

## Concepts

**Retrieval-augmented generation (RAG).** A language model on its own answers from memory and can invent policy. RAG first finds relevant passages, then asks the model to answer from those passages. If retrieval misses the right passage, the answer cannot be grounded, so PRISM builds and measures retrieval first.

**Chunking.** Search returns pieces of documents, not whole documents. Pieces that are too large mix topics and blur the match. Pieces that are too small lose context. Policies already divide their rules into sections, so PRISM uses those boundaries.

**BM25.** A ranking formula that rewards chunks containing the question's rarer words. It needs no model and is easy to explain, which makes it a fair baseline: a more complex method is worth its cost only if it does better.

**Embeddings.** A model turns text into a list of numbers so that texts with similar meaning sit close together. This can match "vacation" with "annual leave", which BM25 cannot.

**Reciprocal rank fusion (RRF).** Keyword and semantic scores use different scales, so they cannot be added directly. RRF uses positions instead: each method gives a chunk 1 / (60 + rank) points, and the points are added up.

**Hit rate, completeness and MRR.** Hit@k asks whether at least one expected passage is in the top k results. Complete@k asks whether all of them are, which matters for conflicts because one side alone is misleading. Mean reciprocal rank (MRR) rewards placing the first correct passage near the top.

## Design decisions

| Decision | Reason | Trade-off |
|---|---|---|
| Reject documents with missing metadata | A source without a version or date cannot be cited reliably | Real documents will need a cleanup step |
| Chunk by section, up to 150 words | One rule per chunk, and the text should fit MiniLM's 256-token limit | Depends on numbered headings |
| Write BM25 in the project | It is short, and the scoring can be read and tested by hand | A search engine would be faster on a large corpus |
| Use retriever and embedder contracts | Keyword, semantic and hybrid search can be swapped and compared with the same evaluation | A small amount of extra structure |
| Exact vector search in memory | It is accurate and simple for a small corpus | Needs a vector database at a much larger scale |
| Make semantic packages optional | PyTorch is a large download, and the baseline does not need it | One extra install command |
| Pin the model revision | A change on the Hugging Face Hub cannot silently change results | Updates are manual |

## Semantic and hybrid retrieval

`DenseRetriever` accepts any object that turns text into vectors. Tests use a small fake embedder, and `SentenceTransformerEmbedder` runs `sentence-transformers/all-MiniLM-L6-v2`. The longest chunk is 99 tokens, well inside the model's 256-token limit, so no text is cut off. The model runs on the CPU by default: on an M4 MacBook Air that was faster than the Apple GPU for this small corpus, and both gave the same rankings for all 40 questions.

`HybridRetriever` merges rankings with reciprocal rank fusion, using the published constant k = 60 and the top 20 results from each side. On this dataset it scored below semantic search alone, as the [README](../README.md#retrieval-results) shows. Weighting semantic results more heavily might help, but choosing the weight on these 40 questions would make the score look better than it is. That needs a separate set of questions.

## Written answers

Qwen3 4B runs on this computer through Ollama. Three choices matter most:

- **Small steps instead of thinking mode.** With thinking on, practice questions took from 12 seconds to over 2 minutes, and conflicts were missed. Asked to do everything in one step without thinking, the model said "not found" to most questions. Asking about one policy at a time, with a short form to fill in, was both faster and better on the practice set.
- **The model points, and code quotes.** Every sentence has a number, and the model names the ones it used. The quote shown is copied from the policy, so it cannot be invented.
- **Numbers are checked.** A number in the answer must appear in the quoted sentences or the question. If not, the model gets one more try, and then the answer is withheld.

Ollama keeps recent prompts in memory, and its process grew to about 9 GB during testing. PRISM asks it to unload two minutes after the last question, and every ten questions during an evaluation.

## Known limits

- Only Markdown files are supported. PDF, image and receipt parsers will register in `ingestion/loader.py` and return the same `Document` type.
- Search does not enforce document classification. Access control is needed before any real use.
- Answers can be wrong even with a real quote. The checks cover quotes and numbers, not reasoning.
- "No policy mentions this" can turn into a confident "no", as in Q33.
- A conflict is found only if the search returns both sections, and only two policies are shown.
