import os
import re
import json
import time
import hashlib
import logging
import argparse
from pathlib import Path
from collections import Counter

import fitz
import pytesseract
import chromadb

from PIL import Image
from dotenv import load_dotenv
from openai import OpenAI, APIError, APITimeoutError, RateLimitError

from sentence_transformers import SentenceTransformer, CrossEncoder
from langchain_text_splitters import RecursiveCharacterTextSplitter

try:
    from langdetect import detect, DetectorFactory
    DetectorFactory.seed = 0
    LANGDETECT_AVAILABLE = True
except ImportError:
    LANGDETECT_AVAILABLE = False

try:
    import tiktoken
    TIKTOKEN_AVAILABLE = True
except ImportError:
    TIKTOKEN_AVAILABLE = False

load_dotenv()

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(message)s"
)
logger = logging.getLogger("rag_app")

# ---------------------------------------------------------------------------
# Config (overridable via .env)
# ---------------------------------------------------------------------------
DATA_DIR = os.getenv("DATA_DIR", "data")
CHROMA_DIR = os.getenv("CHROMA_DIR", "chroma_db")
COLLECTION_NAME = os.getenv("COLLECTION_NAME", "pdf_rag")
EMBED_MODEL = os.getenv("EMBED_MODEL", "BAAI/bge-small-en-v1.5")
RERANK_MODEL = os.getenv("RERANK_MODEL", "cross-encoder/ms-marco-MiniLM-L-6-v2")
LLM_MODEL = os.getenv("LLM_MODEL", "gpt-4.1-mini")

CHUNK_SIZE_TOKENS = int(os.getenv("CHUNK_SIZE_TOKENS", "800"))
CHUNK_OVERLAP_TOKENS = int(os.getenv("CHUNK_OVERLAP_TOKENS", "150"))

EMBED_BATCH_SIZE = int(os.getenv("EMBED_BATCH_SIZE", "64"))
CHROMA_WRITE_BATCH_SIZE = int(os.getenv("CHROMA_WRITE_BATCH_SIZE", "500"))

TOP_K_RETRIEVE = int(os.getenv("TOP_K_RETRIEVE", "15"))
TOP_N_RERANK = int(os.getenv("TOP_N_RERANK", "5"))

# BGE models are asymmetric: queries need an instruction prefix, passages don't.
BGE_QUERY_PREFIX = "Represent this sentence for searching relevant passages: "

OPENAI_MAX_RETRIES = int(os.getenv("OPENAI_MAX_RETRIES", "3"))
OPENAI_RETRY_BASE_DELAY = float(os.getenv("OPENAI_RETRY_BASE_DELAY", "1.5"))

# ---------------------------------------------------------------------------
# Lazy global singletons
# ---------------------------------------------------------------------------
_openai_client = None
_embedder = None
_reranker = None
_chroma_client = None
_collection = None
_splitter = None


def get_openai_client():
    global _openai_client
    if _openai_client is None:
        api_key = os.getenv("OPENAI_API_KEY")
        if not api_key:
            raise RuntimeError(
                "OPENAI_API_KEY is not set. Add it to your .env file before "
                "running queries."
            )
        _openai_client = OpenAI(api_key=api_key)
    return _openai_client


def get_embedder():
    global _embedder
    if _embedder is None:
        logger.info(f"Loading embedding model: {EMBED_MODEL}")
        _embedder = SentenceTransformer(EMBED_MODEL)
    return _embedder


def get_reranker():
    global _reranker
    if _reranker is None:
        logger.info(f"Loading reranker model: {RERANK_MODEL}")
        _reranker = CrossEncoder(RERANK_MODEL)
    return _reranker


def get_collection():
    global _chroma_client, _collection
    if _collection is None:
        _chroma_client = chromadb.PersistentClient(path=CHROMA_DIR)
        # Explicit cosine space -- the Chroma default is L2, which is the
        # wrong metric for normalized sentence-transformer embeddings.
        _collection = _chroma_client.get_or_create_collection(
            COLLECTION_NAME,
            metadata={"hnsw:space": "cosine"}
        )
    return _collection


def _token_len(text):
    """Token-accurate length function for the splitter, falling back to a
    chars/4 approximation if tiktoken isn't installed."""
    if TIKTOKEN_AVAILABLE:
        enc = tiktoken.get_encoding("cl100k_base")
        return len(enc.encode(text))
    return max(1, len(text) // 4)


def get_splitter():
    global _splitter
    if _splitter is None:
        _splitter = RecursiveCharacterTextSplitter(
            chunk_size=CHUNK_SIZE_TOKENS,
            chunk_overlap=CHUNK_OVERLAP_TOKENS,
            length_function=_token_len,
        )
    return _splitter


# ---------------------------------------------------------------------------
# Text cleaning: header/footer removal + normalization
# ---------------------------------------------------------------------------
def detect_repeated_lines(pages_text, min_repeat_ratio=0.4, max_line_len=120):
    """Find lines (e.g. running headers/footers) that repeat across many
    pages of the same document, so they can be stripped out."""
    line_counts = Counter()
    total_pages = len(pages_text)

    for text in pages_text:
        lines = {ln.strip() for ln in text.splitlines() if 0 < len(ln.strip()) <= max_line_len}
        for ln in lines:
            line_counts[ln] += 1

    threshold = max(2, int(total_pages * min_repeat_ratio))
    return {ln for ln, count in line_counts.items() if count >= threshold}


def clean_page_text(text, boilerplate_lines):
    lines = text.splitlines()
    kept = [ln for ln in lines if ln.strip() not in boilerplate_lines]
    text = " ".join(kept)
    # Normalize whitespace
    text = re.sub(r"\s+", " ", text).strip()
    return text


def detect_language(text):
    if not LANGDETECT_AVAILABLE or not text.strip():
        return "unknown"
    try:
        return detect(text[:2000])
    except Exception:
        return "unknown"


# ---------------------------------------------------------------------------
# Ingestion
# ---------------------------------------------------------------------------
def file_hash(path):
    h = hashlib.md5()
    with open(path, "rb") as f:
        while True:
            chunk = f.read(8192)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest()


def extract_pdf(pdf_path):
    """Extract + OCR-fallback + clean + chunk a single PDF. Returns a list
    of chunk dicts. Any failure on a single PDF is logged and skipped
    rather than crashing the whole ingestion run."""
    try:
        doc = fitz.open(pdf_path)
    except Exception as e:
        logger.error(f"Could not open {pdf_path}: {e}")
        return []

    raw_pages = []
    for page_num in range(len(doc)):
        try:
            page = doc[page_num]
            text = page.get_text("text")

            if len(text.strip()) < 30:
                # Likely a scanned page -- fall back to OCR.
                pix = page.get_pixmap(matrix=fitz.Matrix(2, 2))
                img = Image.frombytes("RGB", [pix.width, pix.height], pix.samples)
                text = pytesseract.image_to_string(img)
        except Exception as e:
            logger.warning(f"Failed to extract page {page_num + 1} of {pdf_path}: {e}")
            text = ""

        raw_pages.append(text)

    boilerplate = detect_repeated_lines(raw_pages)
    splitter = get_splitter()

    docs = []
    for page_num, raw_text in enumerate(raw_pages):
        text = clean_page_text(raw_text, boilerplate)

        if not text.strip():
            continue

        language = detect_language(text)
        chunks = splitter.split_text(text)

        for idx, chunk in enumerate(chunks):
            docs.append({
                "text": chunk,
                "pdf_name": Path(pdf_path).name,
                "page": page_num + 1,
                "chunk_id": idx,
                "language": language,
            })

    return docs


def already_indexed(pdf_hash):
    try:
        res = get_collection().get(where={"pdf_hash": pdf_hash})
        return len(res["ids"]) > 0
    except Exception:
        return False


def _batched(items, batch_size):
    for i in range(0, len(items), batch_size):
        yield items[i:i + batch_size]


def index_pdfs():
    pdfs = list(Path(DATA_DIR).glob("*.pdf"))

    if not pdfs:
        logger.warning(f"No PDFs found in '{DATA_DIR}'. Nothing to index.")
        return

    collection = get_collection()
    embedder = get_embedder()

    for pdf in pdfs:
        try:
            pdf_hash = file_hash(pdf)
        except Exception as e:
            logger.error(f"Could not hash {pdf}: {e}")
            continue

        if already_indexed(pdf_hash):
            logger.info(f"Skipping (already indexed): {pdf.name}")
            continue

        logger.info(f"Indexing: {pdf.name}")
        t0 = time.time()

        docs = extract_pdf(str(pdf))
        if not docs:
            logger.warning(f"No extractable content in {pdf.name}, skipping.")
            continue

        texts = [d["text"] for d in docs]

        # Batched embedding -- encoding one chunk at a time does not scale
        # to multi-thousand-chunk corpora.
        embeddings = embedder.encode(
            texts,
            batch_size=EMBED_BATCH_SIZE,
            show_progress_bar=False,
            convert_to_numpy=True,
        ).tolist()

        ids = [f"{pdf_hash}_{i}" for i in range(len(docs))]
        metadatas = [
            {
                "pdf_name": d["pdf_name"],
                "page": d["page"],
                "chunk_id": d["chunk_id"],
                "pdf_hash": pdf_hash,
                "language": d["language"],
            }
            for d in docs
        ]

        # Batched writes -- Chroma backends reject very large single-call
        # add() batches.
        for id_batch, emb_batch, meta_batch, doc_batch in zip(
            _batched(ids, CHROMA_WRITE_BATCH_SIZE),
            _batched(embeddings, CHROMA_WRITE_BATCH_SIZE),
            _batched(metadatas, CHROMA_WRITE_BATCH_SIZE),
            _batched(texts, CHROMA_WRITE_BATCH_SIZE),
        ):
            collection.add(
                ids=id_batch,
                embeddings=emb_batch,
                metadatas=meta_batch,
                documents=doc_batch,
            )

        elapsed = time.time() - t0
        logger.info(f"Stored {len(ids)} chunks from {pdf.name} in {elapsed:.1f}s")


# ---------------------------------------------------------------------------
# Retrieval + reranking
# ---------------------------------------------------------------------------
def retrieve(query, top_k=TOP_K_RETRIEVE):
    embedder = get_embedder()
    q_emb = embedder.encode(BGE_QUERY_PREFIX + query).tolist()

    results = get_collection().query(
        query_embeddings=[q_emb],
        n_results=top_k
    )

    docs = []
    if not results["documents"] or not results["documents"][0]:
        return docs

    distances = results.get("distances", [[None] * len(results["documents"][0])])[0]

    for doc, meta, dist in zip(results["documents"][0], results["metadatas"][0], distances):
        docs.append({
            "text": doc,
            "meta": meta,
            "distance": dist,
        })

    return docs


def rerank(query, docs, top_n=TOP_N_RERANK):
    if not docs:
        return []

    reranker = get_reranker()
    pairs = [[query, d["text"]] for d in docs]
    scores = reranker.predict(pairs)

    ranked = sorted(
        zip(scores, docs),
        key=lambda x: x[0],
        reverse=True
    )

    out = []
    for score, d in ranked[:top_n]:
        d = dict(d)
        d["rerank_score"] = float(score)
        out.append(d)
    return out


# ---------------------------------------------------------------------------
# Generation
# ---------------------------------------------------------------------------
def _call_llm_with_retry(messages):
    client = get_openai_client()
    last_err = None

    for attempt in range(1, OPENAI_MAX_RETRIES + 1):
        try:
            return client.chat.completions.create(
                model=LLM_MODEL,
                messages=messages,
                temperature=0,
                timeout=30,
            )
        except (RateLimitError, APITimeoutError, APIError) as e:
            last_err = e
            wait = OPENAI_RETRY_BASE_DELAY * (2 ** (attempt - 1))
            logger.warning(
                f"OpenAI call failed (attempt {attempt}/{OPENAI_MAX_RETRIES}): {e}. "
                f"Retrying in {wait:.1f}s..."
            )
            time.sleep(wait)

    raise RuntimeError(f"OpenAI call failed after {OPENAI_MAX_RETRIES} attempts: {last_err}")


def answer_query(query):
    """Runs the full retrieve -> rerank -> generate pipeline and returns the
    answer, sources, and a latency breakdown (target: 2-5s end to end)."""
    timings = {}
    t_start = time.time()

    t0 = time.time()
    retrieved = retrieve(query)
    timings["retrieval_s"] = round(time.time() - t0, 3)

    if not retrieved:
        timings["rerank_s"] = 0.0
        timings["generation_s"] = 0.0
        timings["total_s"] = round(time.time() - t_start, 3)
        return {
            "answer": "No indexed documents matched this query. Has the corpus been indexed yet?",
            "sources": [],
            "timings": timings,
        }

    t0 = time.time()
    ranked = rerank(query, retrieved)
    timings["rerank_s"] = round(time.time() - t0, 3)

    context = ""
    sources = []

    for d in ranked:
        meta = d["meta"]
        context += f"\n[{meta['pdf_name']} - Page {meta['page']}]\n"
        context += d["text"] + "\n"
        sources.append(f"{meta['pdf_name']} (Page {meta['page']})")

    prompt = f"""You are a PDF RAG assistant.

Use ONLY the supplied context. If information is unavailable in the context,
say so explicitly rather than guessing.

Context:
{context}

Question:
{query}

Return:
1. Answer
2. Short source summary
"""

    t0 = time.time()
    try:
        response = _call_llm_with_retry([
            {"role": "system", "content": "Answer using retrieved documents only. Cite page numbers."},
            {"role": "user", "content": prompt}
        ])
        answer = response.choices[0].message.content
    except Exception as e:
        logger.error(f"Generation failed: {e}")
        answer = (
            "Sorry, I couldn't generate an answer right now (the language model "
            "call failed). The retrieved sources are listed below."
        )
    timings["generation_s"] = round(time.time() - t0, 3)
    timings["total_s"] = round(time.time() - t_start, 3)

    return {
        "answer": answer,
        "sources": sorted(set(sources)),
        "timings": timings,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--index", action="store_true")
    parser.add_argument("--query", type=str)

    args = parser.parse_args()

    if args.index:
        index_pdfs()

    if args.query:
        result = answer_query(args.query)
        print(json.dumps(result, indent=2))
