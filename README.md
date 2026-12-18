# Invest Telangana Global Summit 2026 — Hybrid RAG

A small end-to-end RAG application implementing:
1. PDF ingestion and fixed-size overlapping chunking.
2. Hybrid retrieval: BM25 + TF-IDF ranking fused with Reciprocal Rank Fusion (RRF).
3. Streamlit chat interface with retrieved source chunks and page numbers.
4. Gemini answer generation grounded only in retrieved context.

## 1. Setup (Windows PowerShell)

```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

Copy `.env.example` to `.env` and add your Gemini API key:

```env
GEMINI_API_KEY=your_real_key
GEMINI_MODEL=gemini-2.5-flash
```

## 2. Run

```powershell
streamlit run app.py
```

On the first run, click **Download report and build index**. The app downloads
`Invest Telangana Global Summit 2026 Report.pdf` from the supplied GitHub repository,
extracts page text, creates fixed chunks and persists them in `vector_store/chunks.json`.

## 3. How the implementation works

- **Ingestion:** PyMuPDF extracts text page by page.
- **Fixed chunking:** 900-character chunks with 150-character overlap. Each chunk stores
  its source PDF, page number and chunk ID.
- **BM25:** finds exact terms and keyword matches.
- **TF-IDF:** provides a second lexical ranking using unigrams and bigrams. This is a
  lightweight vector-space similarity method, not a neural embedding model.
- **Hybrid fusion:** Reciprocal Rank Fusion combines both ranked lists.
- **Generation:** Gemini receives only the top retrieved chunks and is instructed to
  cite page numbers and avoid unsupported claims.

## 4. Project structure

```text
invest_telangana_rag/
├── app.py
├── rag/
│   ├── config.py
│   ├── ingest.py
│   ├── retrieval.py
│   └── pipeline.py
├── data/
├── vector_store/
├── requirements.txt
├── .env.example
└── README.md
```

## 5. Notes

- If the PDF changes, delete `vector_store/chunks.json` and rebuild the index.
- If the PDF is scanned/image-only, OCR must be added; this version expects selectable text.
- For a stronger production retriever, replace TF-IDF with dense embeddings and a vector
  database, while retaining BM25 and RRF.
- Never commit `.env` or share your API key.
