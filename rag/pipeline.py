import json
import time
from pathlib import Path

from google import genai
from google.genai import errors

from rag.config import INDEX_DIR, GEMINI_MODEL, TOP_K
from rag.ingest import build_documents
from rag.retrieval import HybridRetriever


class RAGPipeline:

    def __init__(self):

        # Initialize document storage
        self.documents = []

        # Initialize retriever
        self.retriever = None

        # Index file location
        self.index_file = INDEX_DIR / "chunks.json"

        # Load existing index
        self._load_index()

        # Initialize Gemini client
        self.client = None

        try:
            self.client = genai.Client()

        except Exception as e:
            print(f"Gemini initialization error: {e}")

    # ----------------------------------
    # LOAD EXISTING DOCUMENT INDEX
    # ----------------------------------

    def _load_index(self):

        if self.index_file.exists():

            self.documents = json.loads(
                self.index_file.read_text(encoding="utf-8")
            )

            self.retriever = HybridRetriever(self.documents)

    # ----------------------------------
    # CHECK INDEX STATUS
    # ----------------------------------

    def is_ready(self):

        return self.retriever is not None

    # ----------------------------------
    # DOCUMENT INGESTION
    # ----------------------------------

    def ingest(self):

        print("Starting document ingestion...")

        self.documents = build_documents()

        INDEX_DIR.mkdir(
            parents=True,
            exist_ok=True
        )

        self.index_file.write_text(
            json.dumps(
                self.documents,
                ensure_ascii=False,
                indent=2
            ),
            encoding="utf-8"
        )

        # Initialize hybrid retriever
        self.retriever = HybridRetriever(self.documents)

        print("Document ingestion completed!")

    # ----------------------------------
    # HYBRID RETRIEVAL + RAG GENERATION
    # ----------------------------------

    def ask(self, question):

        if not self.is_ready():

            raise RuntimeError(
                "Index is missing. Build the index first."
            )

        # STEP 1: Retrieve relevant chunks

        results = self.retriever.search(
            question,
            top_k=TOP_K
        )

        # STEP 2: Prepare context

        context = "\n\n".join(
            f"[Page {r['page']}] {r['text']}"
            for r in results
        )

        # STEP 3: Prepare prompt

        prompt = f"""
You are an AI assistant answering questions about
the Invest Telangana Global Summit 2026 report.

Instructions:

1. Answer using ONLY the provided context.
2. Do not invent information.
3. If information is unavailable, clearly say
   that the report does not provide enough information.
4. Give simple and understandable answers.
5. Mention the relevant PDF page numbers.

CONTEXT:

{context}

QUESTION:

{question}

ANSWER:
"""

        # STEP 4: Check Gemini client

        if self.client is None:

            return (
                "Gemini API is not initialized. "
                "Please check your API key."
            ), results

        # STEP 5: Generate answer with retry mechanism

        answer = None

        for attempt in range(3):

            try:

                response = self.client.models.generate_content(
                    model=GEMINI_MODEL,
                    contents=prompt
                )

                answer = response.text

                if answer:
                    break

            except errors.ServerError as e:

                if e.code == 503:

                    print(
                        f"Gemini temporarily unavailable. "
                        f"Retry {attempt + 1}/3"
                    )

                    if attempt < 2:

                        wait_time = 5 * (attempt + 1)

                        print(
                            f"Waiting {wait_time} seconds..."
                        )

                        time.sleep(wait_time)

                    else:

                        answer = (
                            "Gemini is temporarily unavailable "
                            "due to high demand. Your document "
                            "retrieval was successful. Please "
                            "try again later."
                        )

                else:

                    raise

            except Exception as e:

                print(f"Generation error: {e}")

                answer = (
                    "An error occurred while generating "
                    "the answer. Please try again."
                )

                break

        # STEP 6: Return answer and sources

        if not answer:

            answer = (
                "Unable to generate an answer. "
                "Please try again."
            )

        return answer, results
