# RAG Studio: the dissected RAG pipeline

RAG Studio is a teaching app for Retrieval-Augmented Generation (RAG). You upload documents and watch every stage run live, with real timings and numbers: chunking, embedding, the vector store and index, retrieval, augmentation and generation. It follows the Module 2 course engine (`chunk_text` → `TfidfVectorizer` → cosine top-K → grounded prompt → LLM).

Everything runs on your own laptop. Your documents never leave it, except the prompt text sent to Claude when you choose Claude as the generator.

---

## 1. Install (one time, about 5 minutes)

### Step 1: Install Python 3.10 or newer

Check whether you already have it. Open **Terminal** (Mac/Linux) or **Command Prompt** (Windows) and type:

```
python3 --version        (Mac / Linux)
py --version             (Windows)
```

If it prints `Python 3.10` or higher, skip to step 2. Otherwise download Python from <https://www.python.org/downloads/> and install it.

> **Windows:** on the first screen of the installer, tick **"Add python.exe to PATH"** before clicking Install.
> **Ubuntu/Debian Linux:** also run `sudo apt install python3-venv`.

### Step 2: Unzip the project

Unzip `RAG_Studio.zip` somewhere easy to find, such as your Desktop or Documents. You get a folder called `RAG_Studio`.

### Step 3: Start the app

| Your laptop | What to do |
|---|---|
| **Windows** | Open the `RAG_Studio` folder and double-click **`start_windows.bat`**. If Windows shows "Windows protected your PC", click **More info → Run anyway**. |
| **Mac** | Open the folder, **right-click `start_mac.command` → Open**, then click **Open** in the warning. (Needed the first time only; after that, double-click works.) |
| **Linux** | In a terminal: `cd RAG_Studio` then `./start_linux.sh` |

The first start needs internet and takes 1–3 minutes, because it installs the Python packages into a private `.venv` folder inside the project. Nothing is installed system-wide. Later starts take a few seconds.

Your browser then opens **<http://127.0.0.1:5050>**. If it doesn't, open that address yourself.

**Keep the black terminal window open while you use the app.** Closing it (or pressing `Ctrl+C`) stops the app.

> **If the Mac says the file can't be opened**, run this once in Terminal from inside the folder, then double-click again:
> `chmod +x start_mac.command start_linux.sh && xattr -d com.apple.quarantine start_mac.command`

---

## 2. Use your own API key (for real AI answers)

The app works without any key: it uses an **offline generator** that copies the best-matching sentences from your documents. For real AI-written answers, use **one** of these options.

### Option A: Claude (your own Anthropic API key)

1. Create an account at <https://console.anthropic.com>, add credits under **Billing**, then go to **API Keys → Create Key**. Copy the key (it starts with `sk-ant-`). Keep it secret, like a password.
2. In RAG Studio, open the **Augment & Generate** tab.
3. Under **Claude → API key**, paste your key, leave **"Remember on this laptop"** ticked, and click **Save**.
4. The app checks the key straight away and shows **"Key works"**, or tells you what's wrong.
5. Click the **Claude** card (or leave **Auto**) and ask a question in the **Query lab**.

With "Remember on this laptop" ticked, the key is saved in the `.env` file inside your `RAG_Studio` folder, so you don't need to paste it again. Untick it to keep the key only until you close the app. **Forget** removes it.

**Alternative:** open the `.env` file in any text editor and fill in the line:

```
ANTHROPIC_API_KEY=sk-ant-your-key-here
```

Save the file and restart the app.

**Cost:** each answer shows its cost. Typical questions cost a fraction of a US cent. Pick **Claude Haiku 5.5** in the model list for the cheapest answers.

> **Never share your `.env` file, send it to anyone, or upload it to GitHub.** It contains your personal key. If you share the project folder, delete `.env` first. If a key leaks, delete it at console.anthropic.com and create a new one.

### Option B: a free local model (no key, no cost)

1. Install **Ollama** from <https://ollama.com/download> and open it.
2. In RAG Studio's **Augment & Generate** tab, under **Local model**, pick a model and click **Download** (`qwen2.5:0.5b` is about 400 MB; `llama3.2:3b` is about 2 GB and gives better answers).
3. Click the **Local model** card.

Small local models are fast and free but follow instructions less reliably than Claude. That makes them good for seeing hallucination and grounding in action.

---

## 3. First steps in the app

1. **Load data:** in the left sidebar, pick a **preset** (examples from the course) and click **Load**, or drop your own PDF, Word, TXT, Markdown, HTML, CSV or JSON files on the upload box.
2. Click **▶ Run live indexing** and watch the **Live indexing** tab.
3. Explore the **Chunks**, **Embeddings**, **Vector space** and **Index & DB** tabs.
4. Ask a question in the **Query lab** (or use the search bar at the top) and follow each stage: embed → search → augment → generate.
5. Change a setting (chunk size, overlap, embedder, top-K, prompt template), re-index or ask again, and compare. The **Evaluation** tab measures Recall@K and MRR.

Everything is kept in memory: restarting the app clears uploads and the index (your API key and the `.env` file stay).

---

## 4. Troubleshooting

| Problem | Fix |
|---|---|
| "Python 3.10 or newer was not found" | Install Python (step 1). On Windows, re-run the installer and tick **Add python.exe to PATH**. |
| Package install fails | Check your internet connection and run the start file again. On office/college networks, a proxy may block it; try another network. |
| Browser shows "This site can't be reached" | The terminal window was closed, or the app is still starting. Start it again and wait for "Starting RAG Studio". |
| "Address already in use" / port 5050 busy | Another copy is already running: use that one, or close it first. Or set `PORT=5051` in `.env`. |
| "Claude rejected the API key (401)" | The key was copied wrongly or deleted. Paste it again, or create a new key. |
| "Your credit balance is too low" / 400 error from Claude | Add credits at console.anthropic.com → Billing. |
| Local model card shows "Ollama not running" | Open the Ollama app, then reload the page. |
| Mac: "cannot be opened because it is from an unidentified developer" | Right-click the file → **Open** → **Open**. |

To start completely fresh, delete the `.venv` folder inside `RAG_Studio` and run the start file again.

---

## 5. What's inside

| File | What it is |
|---|---|
| `app.py` | The web server: parsing, chunking, TF-IDF embedding, vector store, IVF index, retrieval, evaluation |
| `generation.py` | Augmentation (filter, de-duplicate, token budget, ordering, templates) and generation (Claude, Ollama, offline), plus the grounding check |
| `presets.py` | The example knowledge bases and test questions from the course |
| `static/index.html` | The whole user interface |
| `start_windows.bat`, `start_mac.command`, `start_linux.sh` | One-click launchers (set up on first run) |
| `.env.example` | Template for your settings; the launcher copies it to `.env` |
| `requirements.txt` | Python packages the app needs |

Advanced: you can also run it by hand with `python -m venv .venv`, `.venv/bin/pip install -r requirements.txt` (Windows: `.venv\Scripts\pip`), then `.venv/bin/python app.py`. Set `RAG_MODEL` in `.env` to change the default Claude model.

---

# Feature guide

### Search your documents

The search bar under the header searches every uploaded document as you type:

- **Best-matching passages:** indexed chunks ranked by cosine similarity, the same retriever the RAG pipeline uses, with scores and matched words highlighted.
- **Exact matches in documents:** the exact phrase, or else any of the words, found in the raw text of each document, with hit counts and snippets. This part works before indexing.

Click a result to open the full document with every match highlighted, scrolled to the one you clicked. **Ask for an answer →** sends the same text through the full pipeline in the Query lab.

### Augmentation and generation

The **Augment & Generate** tab controls the last two stages.

**Augmentation** turns the retrieved chunks into the prompt, in this order: drop chunks below the similarity threshold, remove near-duplicates and words that overlap between neighbouring chunks, fit a context token budget (truncating or dropping what doesn't fit), order the chunks (relevance, reverse, "sandwich" against lost-in-the-middle, or document order), label them `[Source n]`, and fill a prompt template (course grounded prompt, strict cite-every-sentence, concise, evidence-first, or your own). The Query lab shows each step, which chunks were kept or dropped and why, and how the prompt's tokens split between instructions, context and question.

**Generation** can use:

| Provider | Needs | Notes |
|---|---|---|
| Claude | Your own API key: pasted into the tab (optionally remembered in `.env`), or `ANTHROPIC_API_KEY` in `.env` | Opus 5.5 by default; Sonnet 5.5 and Haiku 5.5 selectable; effort setting; cost per answer shown |
| Local model | [Ollama](https://ollama.com) running, plus a model (the tab can download a small one) | Free and private, runs on this Mac |
| Offline extractive | nothing | Quotes the best-matching source sentences; not a real LLM |

**No-context guard** (on by default): when no chunk survives augmentation, the app replies "I don't have that information" without calling the model, so a small model can't answer from memory. Turn it off to show what an ungrounded model does.

**Auto** picks Claude, then a local model, then offline. If the chosen provider fails, the answer falls back to offline and says why. Every answer shows time to first token, total time, tokens in/out, tokens per second, cost (Claude), and a **grounding check**: how many answer sentences are supported by the sources, which sources were cited, any citations to sources that weren't in the prompt, and whether the model abstained. **Compare providers** sends the same prompt to every available provider side by side.

### What you can see

| Tab | Shows |
|---|---|
| **Live indexing** | SSE event log of every load / chunk / vector / upsert, chunk tiles appearing, stage timing waterfall (compute only, the replay delay is excluded), chunk-size histogram |
| **Chunks** | Every chunk with its overlap highlighted, document map of chunk spans, size and redundancy statistics |
| **Embeddings** | Matrix shape, sparsity, IDF tables, term-weight heatmap, per-vector top terms |
| **Vector space** | PCA 2-D map (by document or IVF cluster), the query plotted with lines to its top-K, chunk-to-chunk cosine heatmap |
| **Index & DB** | Vector store records and metadata, dense vs CSR memory, IVF cluster sizes and themes, inverted-index (postings) explorer |
| **Query lab** | Query vector terms and out-of-vocabulary words, flat vs IVF search, a score for every chunk against the threshold, retrieval vs generation diagnosis, augmented prompt, streamed answer with clickable citations, latency history |
| **Evaluation** | Recall@1/3/5 and MRR over labelled questions, with an experiment history so configs can be compared |
| **Learn** | Concepts, misconceptions and a cheatsheet from the M2 material |

Presets: the `rag_simple.py` support docs plus the five mini use cases (interview prep,
campus FAQ, study buddy, e-commerce support, code docs), each with the course's
chunk size / top-K / persona and a labelled evaluation set.

Upload formats: PDF, DOCX, TXT, MD, HTML, CSV, JSON (up to 25 MB each). Everything is held in memory;
restarting the server clears it.

### Things to try (straight from the exercises)

1. Load **Company Support Docs**, ask "How long do I have to return something?" and watch the
   word-level TF-IDF miss "returns" (score 0). Switch the embedder to **char n-grams**, re-index, ask again.
2. Ask "How do I get my money back?" Both TF-IDF variants miss it. That's the case for neural embeddings.
3. Set overlap to 0 and watch the warning; compare Recall@K with 15.
4. Change top-K from 1 to 4 and see how the prompt grows (token estimate).
5. Use the score chart to find the threshold that separates relevant from irrelevant chunks in your data.
