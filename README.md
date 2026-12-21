# LLM QA Pipeline

Turns documents into question-answer training data for language models, and rejects answers the source does not support. Runs entirely on a laptop with a 2.2 GB local model.

It also includes [`rag`](#ask-questions-about-your-documents-rag), which answers questions about your own documents with citations.

## Results

First full run: 47 passages from the [NIST AI Risk Management Framework](https://nvlpubs.nist.gov/nistpubs/ai/NIST.AI.100-1.pdf) and [NASA's Apollo 11 overview](https://www.nasa.gov/history/apollo-11-mission-overview/), using `qwen2.5:3b`.

| | |
|---|---|
| Pairs generated | 141 |
| Pairs accepted | 104 (92 train, 12 validation) |
| Planted errors caught | 50 of 50 (95% CI 93%–100%) |

The planted errors are obvious ones: swapped answers and changed numbers. Accuracy on real pairs still needs human labels, and some wrong answers do get through: one accepted pair says Apollo 11's second midcourse correction was not needed, when the source says it was performed.

## How it works

1. **Load** a PDF, web page or text file, dropping page headers and navigation.
2. **Split** it into passages at sentence boundaries, with no overlap.
3. **Generate** up to three pairs per passage, each with a supporting quote, as schema-checked JSON.
4. **Check** each pair: rules first (quote exists, numbers match, question stands alone), then an LLM judge.
5. **Remove duplicates** and **export** train and validation JSONL, split by passage.

## Run it

Needs Python 3.11+ and [Ollama](https://ollama.com).

```bash
python3.11 -m venv .venv && .venv/bin/pip install -e '.[dev]'
ollama serve                 # in a second terminal
ollama pull qwen2.5:3b

.venv/bin/llmqa run report.pdf https://example.com/page --limit 40
.venv/bin/llmqa stress       # plant known errors and count how many are caught
.venv/bin/llmqa test         # find where the filter works and fails
.venv/bin/llmqa label        # label a blind sample by hand
.venv/bin/llmqa evaluate     # compare the filter with those labels
.venv/bin/llmqa report       # build data/report.html
.venv/bin/pytest
```

## Limitations

- The same small model writes and judges, so it may share blind spots across both jobs.
- The strict judge also rejects some correct answers.
- 104 pairs demonstrate the method; they are too few to train a useful model.

## Database

Every `run` also saves its pairs, passages and decisions to `qa.db` (SQLite). After labelling, or for an older dataset
folder, run `llmqa db --out data`. Saving the same passage again replaces its pairs.

```bash
sqlite3 -box qa.db "SELECT question, answer FROM pairs WHERE accepted = 1 LIMIT 5"
```

## Ask questions about your documents (RAG)

`rag` finds the passages in your documents that best match a question, and Claude answers from them with citations. It is
written without LangChain or similar frameworks. Search runs entirely on your machine, on the CPU. Only the question and the
retrieved passages, with their file names and page numbers, are sent to Claude.

```
ingest:  files -> text + page numbers -> passages -> embeddings -> Postgres (pgvector)
ask:     question -> embedding -> closest passages -> Claude -> answer with [1], [2] and sources
```

| File in `src/rag` | Job |
|---|---|
| `extract.py` | Reads PDF, DOCX, MD, TXT and HTML; reuses `llmqa`'s cleaning and header removal |
| `chunking.py` | Packs whole sentences into passages of up to 350 tokens, with up to 50 shared |
| `embedding.py` | `BAAI/bge-small-en-v1.5` through `fastembed`: 384 numbers per passage |
| `ingest.py` | Skips unchanged files by sha256, replaces changed ones, forgets deleted ones |
| `retrieval.py` | Closest passages by cosine distance; exact up to 50,000 passages, HNSW index beyond |
| `generation.py`, `llm.py` | The prompt and citations; the only call to Claude, with a spending limit |
| `service.py`, `cli.py` | Functions a web API can also import; the commands |

### Run it

Needs Docker and a Claude Console account with credits.

```bash
.venv/bin/pip install -e '.[dev]'
cp .env.example .env             # then choose a database password
docker compose up -d --wait      # Postgres with pgvector, on port 5434
.venv/bin/python -m rag.db       # create the tables
ant auth login                   # or set ANTHROPIC_API_KEY in .env

mkdir -p documents               # put your own files here, or try these two
curl -L -o documents/NIST.AI.100-1.pdf https://nvlpubs.nist.gov/nistpubs/ai/NIST.AI.100-1.pdf
curl -L -o documents/apollo-11-mission-overview.html https://www.nasa.gov/history/apollo-11-mission-overview/

.venv/bin/rag ingest documents   # downloads the 64 MB embedding model the first time
.venv/bin/rag ask "How long were they on the moon's surface?" --show-passages
.venv/bin/rag search "..."       # only show the passages: free
.venv/bin/rag stats              # what is stored and what has been spent
.venv/bin/rag evaluate           # measure the search: free
```

On a server, run everything in Docker instead. It needs `ANTHROPIC_API_KEY` in `.env`:

```bash
docker compose up -d --wait
docker compose run --rm --entrypoint python app -m rag.db
docker compose run --rm app ingest documents
docker compose run --rm app ask "..."
```

Use one way or the other with a given database. Files are stored by full path, so ingesting both ways stores them twice.

### How well search works

`rag evaluate` asks the 104 accepted questions that `llmqa` generated and checks whether a passage containing the supporting
quote comes back. There are 77 passages; picking at random would score 1%, 4% and 7%.

| | Recall | 95% CI | MRR |
|---|---|---|---|
| Top 1 | 53% (55 of 104) | 43%–62% | 0.53 |
| Top 3 | 69% (72 of 104) | 60%–77% | 0.61 |
| Top 5 | 80% (83 of 104) | 71%–86% | 0.63 |

Alternatives tried on the same questions, top 5: Postgres keyword search 73, keyword and embedding search combined 78, no
question prefix 80. None beat the current setup, and differences this small may be chance.

- **It may look better than real use:** the questions were written from these passages, and there are only two documents.
- **It may look worse, too:** some questions are vague ("What is required for effective risk management?") and other passages
  answer them, but only the one with the quote counts.
- **Answers are not scored.** In a handful of checks they were correct, but one citation pointed to the wrong passage.
- **Short phrases can miss.** Full questions work better than a few keywords.

### Cost

Claude Haiku 5.5 cost about $0.0003 per question in testing. Each call's worst case is recorded before it is sent, and calls stop
at `RAG_BUDGET_USD` (default $5). That covers this project only, not other use of the same account.
