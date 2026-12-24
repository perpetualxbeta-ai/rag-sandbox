# Design Decisions

## DD-01: 600-character chunks with 100 overlap

| | |
|---|---|
| **Status** | Keep, provisionally. Not yet checked with the real OpenAI models. |
| **Applies to** | `CHUNK_SIZE`, `CHUNK_OVERLAP` in `src/naive_rag_engine.py` |
| **Evaluated** | 2026-12-24, on `data/Wacky Acme Company Policy.pdf` |

### Decision

Split each handbook page with `RecursiveCharacterTextSplitter(chunk_size=600, chunk_overlap=100)` and retrieve the top 4 chunks.

600 was set in the first commit (`a165cca`) with no reason or comparison recorded. The reasoning below was worked out afterwards. It explains why 600 is reasonable, not why it was originally picked.

### Why 600 works here

- **It fits the handbook's sections.** Split at its numbered headings, the handbook has 29 sections with a median of 305 characters. 27 of them are 600 characters or shorter; at 500, it is 24.
- **It keeps rules whole.** 63 of 64 rules (bullets and paragraphs) sit complete inside at least one chunk. At 400/67, 12 rules are cut.
- **It keeps the prompt selective.** Four chunks average about 2,050 characters, or 21% of the handbook. At 1,000 it is about 37%, and with whole pages about 80%, at which point retrieval is doing little work.

The embedding model's input limit is not a factor: 600 characters is roughly 150 tokens.

### Evidence

"Answerable" counts the golden questions whose required keywords all appear in the retrieved text. It covers the 20 questions that have required keywords. Two keyword-based retrievers were used: the repo's offline `BagOfWordsEmbeddings`, and BM25.

| Size / overlap | Chunks | Rules kept whole (of 64) | Answerable, top 4: bag-of-words | Answerable, top 4: BM25 | Characters sent (bag-of-words) |
|---|---|---|---|---|---|
| 300 / 50 | 42 | 83% | 17 | 19 | 997 |
| 400 / 67 | 30 | 81% | 17 | 19 | 1,365 |
| 500 / 100 | 24 | 97% | 18 | 20 | 1,803 |
| 600 / 0 | 18 | 92% | 18 | 20 | 2,179 |
| **600 / 100** | **22** | **98%** | **19** | **20** | **2,052** |
| 800 / 133 | 15 | 98% | 19 | 20 | 2,936 |
| 1000 / 167 | 12 | 100% | 18 | 20 | 3,575 |
| Whole page | 5 | 100% | 20 | 20 | 7,706 |
| By section heading | 29 | 100% | 19 | 20 | 1,437 |

What this shows:

- **500 to 800 is a plateau.** Differences of one question out of 20 are noise, so 600 is a sound choice within that range, not a proven optimum.
- **Overlap matters as much as size.** Dropping it at 600 raises the number of cut rules from 1 to 5. Extracted lines are roughly 100 characters long and the splitter breaks on line ends, so an overlap much below 100 often carries nothing over.
- **Larger chunks mostly win by sending more text.** With the context capped at 2,400 characters, whole pages drop from 20 to 14 (bag-of-words) and from 20 to 17 (BM25).

### Limits of this evidence

- **No OpenAI embeddings or answers were tested.** Keyword retrievers cannot stand in for semantic search, so the live ranking of sizes could differ.
- **Keyword presence is a proxy.** It shows that the answer could be found in the context, not that the model would answer correctly.
- **The corpus is one 5-page document.** The result should not be carried over to longer or denser policies.

### Known weaknesses

- **The splitter ignores section structure.** PDF extraction leaves no blank lines, so it splits at visual line ends. 5 of 22 chunks start mid-sentence, and chunks can mix unrelated sections.
- **Chunk size cannot fix page breaks.** Pages are split separately, so the password policy (7.1, pages 3 and 4) is always in two chunks. GQ-03 is the one question 600/100 misses with bag-of-words.

### Alternative to try next: split by section heading

Section splitting kept every rule whole, matched 600/100 on answerable questions and sent about 30% less text. It also joins the password policy across the page break. The costs are a custom splitter tied to this handbook's numbering, a size cap for long sections (the longest is 724 characters), and page metadata that can span two pages.

### When to revisit

Run `python evals/run_eval.py --judge` at 400, 600, 800 and by section, with the same `TOP_K`. Change the default only if another option passes every gate in `TEST_PLAN.md` and wins by more than one or two questions across repeated runs.

Also revisit if the handbook, the embedding model or `TOP_K` changes. After any change, run `python src/main.py --rebuild` and update the 600-character and 22-chunk expectations in `TEST_PLAN.md`, plus the value in `README.md`.

### Not covered: the benchmark's 500-character chunks

The pgvector vs Qdrant benchmark uses 500/100 (`common.py`) with a different splitter, corpus and embedding model. It compares database engines, so its value need not match, and its results say nothing about whether 600 is right here.

## DD-02: Reciprocal Rank Fusion with k = 60

| | |
|---|---|
| **Status** | Keep for the benchmark. Not tuned on this repo's data. |
| **Applies to** | `RRF_K` in `hybrid_query.py` (pgvector vs Qdrant benchmark only) |
| **Evaluated** | 2026-12-24, by reading the code and the original paper. No new benchmark was run. |

### Decision

Merge the vector and keyword result lists with Reciprocal Rank Fusion (RRF), using `k = 60` on both engines. Each list contributes its top 40 candidates (`CANDIDATES`), and the best 10 merged results are returned (`TOP_K`).

The handbook chatbot (`src/naive_rag_engine.py`) uses vector search only, so this value does not affect it.

The only reason recorded in the code is the comment "standard RRF constant". The reasoning below was worked out afterwards.

### What k does

A chunk scores `1 / (k + rank)` in each list it appears in, and the scores are added. A larger `k` makes a top rank count for less and agreement between the lists count for more.

| | k = 1 | k = 60 |
|---|---|---|
| Rank 1 score | 0.500 | 0.0164 |
| Rank 10 score | 0.091 | 0.0143 |
| Rank 1 relative to rank 10 | 5.5x | 1.15x |

### Why 60

- **It is the published default.** Cormack, Clarke and Büttcher fixed it in pilot experiments for the [original RRF paper](https://plg.uwaterloo.ca/~gvcormac/cormacksigir09-rrf.pdf) (SIGIR 2009). They found it close to optimal, and that the exact value was not critical.
- **It limits outliers.** One list's odd top pick cannot dominate the merged result. This is useful here because the keyword scorers differ: `ts_rank_cd` in Postgres, BM25 in Qdrant.
- **It keeps the comparison fair.** With the same `k` on both engines, the constant is not a cause of differences between them.

### Consequence: appearing in both lists always wins

With 40 candidates per list, a chunk found by both lists always outranks a chunk found by only one:

- Lowest possible score in both lists: `2 / (60 + 40)` = 0.0200
- Highest possible score in one list: `1 / (60 + 1)` = 0.0164

This holds for any `k` above 38 at this candidate depth. The downside is that an exact keyword match ranked first, but missing from the vector list, loses to a chunk ranked 40th in both.

### Limits

- **No relevance test backs this value here.** The benchmark measures speed, engine overlap and vector recall, not whether the merged results are the right ones.
- **The paper's setting was different.** Its pilots merged 30 rankings over large TREC collections. This repo merges two.
- **Old Qdrant versions may not use 60.** If the client or server rejects a custom `k`, `qdrant_fusion()` falls back to Qdrant's built-in default, and the engines may no longer match. The report labels this. The 2026-11-01 run shows `RRF k=60`, so it was not affected.

### When to revisit

- **If hybrid search is added to the chatbot:** compare values such as 10, 30 and 60 on the golden questions first.
- **If `CANDIDATES` changes:** the "both lists always wins" rule holds only while `k` is greater than `CANDIDATES - 2`.
- **If exact terms such as policy numbers or names rank too low:** try a smaller `k`, or weight the keyword list more heavily.
