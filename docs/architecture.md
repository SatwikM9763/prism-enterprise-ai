# Architecture

## How a document becomes searchable

1. **Load.** `ingestion/loader.py` reads a policy and checks its metadata: ID, title, version, effective date, owner, department and classification. It also records a SHA-256 fingerprint of the file, so a citation can be traced to the exact content it came from.
2. **Chunk.** `ingestion/chunking.py` splits the policy by section. Each chunk carries the document's metadata.
3. **Index.** `retrieval/keyword.py` builds a BM25 index over the chunks.
4. **Search.** Any retriever takes a question and returns ranked chunks, each with a citation such as `TRV-001 v3.2, section 6 (Receipts)`.

## Concepts

**Retrieval-augmented generation (RAG).** A language model on its own answers from memory and can invent policy. RAG first finds relevant passages, then asks the model to answer from those passages. If retrieval misses the right passage, the answer cannot be grounded, so PRISM builds and measures retrieval first.

**Chunking.** Search returns pieces of documents, not whole documents. Pieces that are too large mix topics and blur the match. Pieces that are too small lose context. Policies already divide their rules into sections, so PRISM uses those boundaries.

**BM25.** A ranking formula that rewards chunks containing the question's rarer words. It needs no model and is easy to explain, which makes it a fair baseline: a more complex method is worth its cost only if it does better.

**Embeddings.** A model turns text into a list of numbers so that texts with similar meaning sit close together. This can match "vacation" with "annual leave", which BM25 cannot.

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

## Adding semantic retrieval

`DenseRetriever` accepts any object that turns text into vectors. Tests use a small fake embedder. `SentenceTransformerEmbedder` wraps `sentence-transformers/all-MiniLM-L6-v2` and **has not been run yet**. To finish the work:

1. Install the packages with `pip install -e ".[semantic]"`.
2. Add a retriever option to `prism evaluate`.
3. Run the same 40 questions and compare the result with the keyword baseline.

The model has 22.7 million parameters, so a 16 GB Mac has ample memory for it. The library can use the Apple GPU through Metal (MPS).

## Known limits

- Only Markdown files are supported. PDF, image and receipt parsers will register in `ingestion/loader.py` and return the same `Document` type.
- Search does not enforce document classification. Access control is needed before any real use.
- PRISM does not detect conflicts yet. The dataset can measure whether both sides are found, but nothing compares them.
