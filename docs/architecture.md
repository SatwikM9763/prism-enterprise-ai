# Architecture

## How a document becomes searchable

1. **Load.** `ingestion/loader.py` reads a policy and checks its metadata: ID, title, version, effective date, owner, department and classification. It also records a SHA-256 fingerprint of the file, so a citation can be traced to the exact content it came from.
2. **Chunk.** `ingestion/chunking.py` splits the policy by section. Each chunk carries the document's metadata.
3. **Index.** `retrieval/keyword.py` builds a BM25 index over the chunks, and `retrieval/semantic.py` turns each chunk into a vector.
4. **Search.** Any retriever takes a question and returns ranked chunks, each with a citation such as `TRV-001 v3.2, section 6 (Receipts)`.
5. **Answer.** `answering/answerer.py` takes the five closest sections, asks a local language model to read each policy separately, checks that the rule it found is about the question, compares the rules if two policies answer, and checks the numbers.

A policy can also be a [PDF](#policy-pdfs). A receipt takes its own path, described under [Receipts](#receipts).

## Concepts

**Retrieval-augmented generation (RAG).** A language model on its own answers from memory and can invent policy. RAG first finds relevant passages, then asks the model to answer from those passages. If retrieval misses the right passage, the answer cannot be grounded, so PRISM builds and measures retrieval first.

**Chunking.** Search returns pieces of documents, not whole documents. Pieces that are too large mix topics and blur the match. Pieces that are too small lose context. Policies already divide their rules into sections, so PRISM uses those boundaries.

**BM25.** A ranking formula that rewards chunks containing the question's rarer words. It needs no model and is easy to explain, which makes it a fair baseline: a more complex method is worth its cost only if it does better.

**Embeddings.** A model turns text into a list of numbers so that texts with similar meaning sit close together. This can match "vacation" with "annual leave", which BM25 cannot.

**Reciprocal rank fusion (RRF).** Keyword and semantic scores use different scales, so they cannot be added directly. RRF uses positions instead: each method gives a chunk 1 / (60 + rank) points, and the points are added up.

**Optical character recognition (OCR).** Turning a picture of text into text a program can use. It gives words and their positions, but not their meaning: it cannot tell a total from a phone number.

**Hit rate, completeness and MRR.** Hit@k asks whether at least one expected passage is in the top k results. Complete@k asks whether all of them are, which matters for conflicts because one side alone is misleading. Mean reciprocal rank (MRR) rewards placing the first correct passage near the top.

## Design decisions

| Decision | Reason | Trade-off |
|---|---|---|
| Reject Markdown policies with missing metadata | A source without a version or date cannot be cited reliably | A PDF is accepted without them, and PRISM says "not stated" |
| Chunk by section, up to 150 words | One rule per chunk, and the text should fit MiniLM's 256-token limit | Depends on numbered headings |
| Write BM25 in the project | It is short, and the scoring can be read and tested by hand | A search engine would be faster on a large corpus |
| Use retriever and embedder contracts | Keyword, semantic and hybrid search can be swapped and compared with the same evaluation | A small amount of extra structure |
| Exact vector search in memory | It is accurate and simple for a small corpus | Needs a vector database at a much larger scale |
| Make semantic packages optional | PyTorch is a large download, and the baseline does not need it | One extra install command |
| Pin the model revision | A change on the Hugging Face Hub cannot silently change results | Updates are manual |

## Semantic and hybrid retrieval

`DenseRetriever` accepts any object that turns text into vectors. Tests use a small fake embedder, and `SentenceTransformerEmbedder` runs `sentence-transformers/all-MiniLM-L6-v2`. The longest chunk is 99 tokens, well inside the model's 256-token limit, so no text is cut off. The model runs on the CPU by default: on an M4 MacBook Air that was faster than the Apple GPU for this small corpus, and both gave the same rankings for all 40 questions.

`HybridRetriever` merges rankings with reciprocal rank fusion, using the published constant k = 60 and the top 20 results from each side. On this dataset it scored below semantic search alone, as the [results](results.md#retrieval-results) show. Weighting semantic results more heavily might help, but choosing the weight on these 40 questions would make the score look better than it is. That needs a separate set of questions.

## Written answers

Qwen3 4B runs on this computer through Ollama. Three choices matter most:

- **Small steps instead of thinking mode.** With thinking on, practice questions took from 12 seconds to over 2 minutes, and conflicts were missed. Asked to do everything in one step without thinking, the model said "not found" to most questions. Asking about one policy at a time, with a short form to fill in, was both faster and better on the practice set.
- **The model points, and code quotes.** Every sentence has a number, and the model names the ones it used. The quote shown is copied from the policy, so it cannot be invented.
- **Numbers are checked.** A number in the answer must appear in the quoted sentences or the question. If not, the model gets one more try. If that is wrong too, PRISM shows the policy's own sentence instead.

### How the Day 3 mistakes were reduced

On Day 3, the first 40-question test showed a few kinds of mistakes. Each fix below aims at the kind, not at one question, and was developed on separate practice questions, except where noted. The [results page](results.md#written-answer-results) has the scores: PRISM stopped making up answers, but did not get better at questions the policies do cover.

| Kind of mistake | Example | What changed |
|---|---|---|
| "Never mentioned" became "no" | "The company does not offer pet insurance" | A second step sees only the chosen sentences and says what they are really about. If that is something else, PRISM says it found no answer |
| A rule for one group was used for another | London got the limit for Indian cities | The same step compares the people and the place. Code also tells the model when a place it knows is outside India |
| Yes and no were mixed up | A ₹70,000 claim "needs approval because it is above ₹80,000" | The model applies the rule to the person's situation before it replies. Code works out the comparison first: "₹70,000 is not above ₹80,000" |
| A number was garbled | ₹500 written as ₹50:00 | Code mends "1:4 days" if the policy has exactly those digits. Amounts of money are never mended. They are replaced by the policy's own sentence |
| The model's own instructions came back as the answer | "a reply to the employee in one or two short, complete sentences" | Code spots the copied words, asks again, and then shows the policy's own sentence. This was found in the newer test and added after it |
| A word was cut | "Wi-Fi" written as "Wi" | Code completes the word. This was added on Day 11, after the tests |
| A condition was left out | Encryption missing for card data | The model is asked for every sentence needed for a full answer. This cannot help if the search did not find the section |

**Why a second step instead of a longer instruction?** The first step is good at finding sentences that look useful, and bad at doubting them. Asking a fresh question, "what are these sentences about?", with nothing else on the page, made the same model notice that the rule did not fit. It costs time, and it sometimes drops a rule that did fit.

### A redesign that was tried on Day 8 and not kept

On the older questions, the model often had the right sentence and then lost it. A redesign showed it the sentences of all policies together, used shorter forms, let it write from the whole section, and added a separate search for a second rule. It fixed most of the older mistakes, including the medical certificate one.

On 44 new questions it gave the right behaviour on 39, and the existing version on 43. So the existing version stays. The redesign was adjusted while looking at the older questions, and part of its gain there did not carry over:

| Mistake of the redesign | Likely reason |
|---|---|
| "No answer" for a ₹420 taxi receipt and for 4 days of leave | It still drops rules when the person is under their limit, just for other questions |
| Reported a disagreement about a phishing email that is not there | The search for a second rule is too eager |
| Contradicted itself on a late claim and missed the other policy | The writer saw a whole section and mixed its rules |
| Added a condition about written notice that the rule does not have | The same |

It was faster: the middle time was 8.1 seconds instead of 10.6. The code is in the Git history, in the commit "Pick the best policy sentence by comparing all of them side by side".

Ollama keeps recent prompts in memory, and its process grew to about 9 GB during testing. PRISM asks it to unload two minutes after the last question, and every ten questions during an evaluation.

## Policy PDFs

1. **Read the lines.** `ingestion/read_pdf.swift` uses PDFKit, which is part of macOS, to get each line with its place, size and bold type.
2. **Clean up.** `ingestion/pdf.py` removes page numbers, repeated headers and footers, and the table of contents. It joins table cells into rows and broken lines into sentences.
3. **Find the sections.** A heading is a short numbered line that stands out, or any short line that stands out if nothing is numbered. Without headings, each page becomes a section.
4. **Find the details.** The version, date, ID and owner are read from the top of the document. Anything missing is shown as "not stated".

After that, a PDF is the same kind of document as a Markdown policy. Its citations also give the page.

**Why added files have their own folder.** The evaluation questions were written for the six main policies. Some of them expect "no answer", and an added policy could contain one. So every evaluation uses only the main folder unless it is told otherwise. Receipts are also compared with the main policies only.

**Why scans are refused.** The Mac's text reader can read ₹7,500 as 27,500. On a receipt the sum reveals such a mistake. In a policy nothing would, and the wrong limit would be shown as a quote.

**Rupees.** "Rs. 500" and "INR 500" become "₹500". The dot after "Rs" would otherwise look like the end of a sentence.

## Receipts

1. **Read the text.** `receipts/read_text.swift` uses Vision and PDFKit, which are part of macOS. It finds the paper in a photo and straightens it. A normal PDF already contains its text, so that is used directly. The program is compiled once, into `artifacts/`.
2. **Rebuild the rows.** `receipts/text.py` joins an item and its price when they sit at the same height.
3. **Find the fields.** Qwen3 4B sees numbered rows and answers only with row numbers: which one is the total, which are items, and so on. Code then copies the words and amounts from those rows, so the model cannot invent a figure.
4. **Check the sum.** Code adds the items, taxes and discounts. If they do not give the printed total, PRISM asks the person to check.
5. **Compare with the policies.** Code checks the amounts and the date against the policy limits, as described below.
6. **Suggest questions.** A person picks one, and it goes through the normal answering steps.

**The rupee sign.** Vision does not know ₹. Its English reader often sees a digit, so ₹742 becomes 8742. Its Japanese reader sees a yen sign in the same place. PRISM reads each photo both ways and drops the first digit only when the Japanese reading shows a currency sign followed by the remaining digits.

**Why the questions are fixed.** The first idea was to ask "Can I claim ...?" about every item. On a practice receipt, PRISM answered "No, because Paneer Tikka is not alcohol", which is wrong. A short list of general questions was more reliable.

## Comparing a receipt with the policies

`receipts/checks.py` does this without an AI model. The model is useful for reading, but "is 8,500 more than 7,500?" is a question that code always gets right.

**The limits are not written in the code.** PRISM finds the sentence that holds each limit and reads the number from it. If Finance changes ₹7,500 to ₹9,000 in the policy, the check changes too. If a sentence is reworded so much that PRISM no longer finds it, PRISM says that it did not check that rule.

| Check | Rule | When a person is asked |
|---|---|---|
| Hotel | Nightly limit, before tax | City, nights, rooms or tax are unclear and it matters, or the hotel is abroad |
| Meal | Daily allowance, without alcohol | The country or currency is unclear, or the money is not rupees or US dollars |
| Alcohol | Not reimbursable | |
| Travel | Taxi, own car, train and flight, and fines | Always, except for fines, because the receipt does not show the reason for the trip |
| Purchase | Who must approve it | Above the reporting manager's limit, and always about what was bought |
| Large claim | Above ₹50,000 | The department head must approve it too |
| Itemised receipt | Above ₹500 | PRISM found no items |
| Deadline | 15 or 30 days | The date is missing or in the future |

**When something is unknown, PRISM works out the lowest and highest possible amount.** If both are inside the limit, it fits. If both are over, it is a problem. Otherwise a person decides. For example, a ₹4,000 room is fine in any Indian city, so it does not matter that the city is unreadable.

**Metro cities.** The policy gives metros a higher limit but never lists them. The project owner decided that PRISM counts six: Delhi, Mumbai, Kolkata, Chennai, Hyderabad and Bengaluru. Lists differ on Pune and Ahmedabad, so for those it asks a person if the price is between the two limits. The list is in `src/prism/places.py`. Written answers use it too: the model is told which kind of city the question names, because it wrongly treated Bengaluru and Hyderabad as other cities when left to decide. The answer then says which list was used.

**Samples on the web page.** The made-up receipts have fixed dates, so they would all become too late to claim. The page checks a sample as if it were claimed two days after its date, and says so. A person's own receipt always uses today's date. The saved tests are not affected, because each test receipt has its own fixed day.

**Disagreeing policies.** The travel policy allows 30 days to claim and the procurement policy 15. Between day 16 and day 30, PRISM shows both and does not pick one.

## Known limits

- Policy PDFs can be read only on a Mac, up to 100 pages, and only if their text can be selected. Text in columns can end up in the wrong order, and PRISM warns about it.
- Headings in a PDF are found by their looks, so an unusual layout can give wrong section names. The page number helps to check.
- Receipts can be read only on a Mac, and have been tested only on made-up ones.
- A correct sum is strong evidence but not proof. If one item and its total are misread in the same way, they still match.
- Only the rules in the table above are checked on a receipt. Others, such as the rules on software or home internet, are not.
- Receipts are checked one at a time, so PRISM does not add up several meals from one day or notice a purchase that was split.
- A meal is compared with the allowance for one person.
- A receipt in rupees is taken to be from India unless it names a foreign place that PRISM knows.
- If the reader misses an alcoholic drink, the check misses it too.
- A date such as 05/12/2026 is read as 5 December, as in India.
- Search does not enforce document classification. Access control is needed before any real use.
- Answers can be wrong even with a real quote. The model checks its own reasoning, and it can be wrong twice.
- "No policy mentions this" can still turn into a confident "no" when a similar rule exists. On the practice questions, a ban on pets in company flats was used for dogs in the office.
- Comparisons work only for numbers written as digits, such as "20 days", and not for "two weeks".
- A conflict is found only if the search returns both sections, and only two policies are shown.
