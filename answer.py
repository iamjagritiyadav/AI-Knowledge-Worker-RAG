
__import__('pysqlite3')
import sys
sys.modules['sqlite3'] = sys.modules.pop('pysqlite3')
import warnings
warnings.filterwarnings("ignore") 

from pathlib import Path
import streamlit as st
from dotenv import load_dotenv
from chromadb import PersistentClient
import os
from types import SimpleNamespace
from google import genai
from google.genai import types

@st.cache_resource
def get_client(key):
    return genai.Client(api_key=key, vertexai=False, http_options=types.HttpOptions(api_version="v1beta", timeout=15000, retry_options=types.HttpRetryOptions(attempts=1)))

def client():
    key = os.environ.get("GEMINI_API_KEY")
    if not key:
        raise RuntimeError("GEMINI_API_KEY is missing")
    return get_client(key)

@st.cache_data(ttl=600)
def available_models(key):
    return [(m.name.removeprefix("models/"), list(m.supported_actions or [])) for m in get_client(key).models.list() if m.name]

def completion(model, messages, response_format=None):
    candidates = list(dict.fromkeys([os.getenv("GEMINI_MODEL") or "gemini-3.5-flash-lite", "gemini-3.8-flash"]))
    system = "\n".join(m["content"] for m in messages if m["role"] == "system")
    contents = [types.Content(role="model" if m["role"] == "assistant" else "user", parts=[types.Part.from_text(text=m["content"])]) for m in messages if m["role"] != "system"]
    config = {"system_instruction": system} if system else {}
    if response_format:
        config.update(response_mime_type="application/json", response_schema=response_format)
    else:
        config["response_modalities"] = ["TEXT"]
    failures = []
    for candidate in candidates[:4]:
        try:
            response = client().models.generate_content(model=candidate, contents=contents, config=types.GenerateContentConfig(**config))
            if response.text:
                return SimpleNamespace(choices=[SimpleNamespace(message=SimpleNamespace(content=response.text))])
            failures.append(f"{candidate}: empty response")
        except Exception as exc:
            code = getattr(exc, "code", None)
            failures.append(f"{candidate}: HTTP {code or 'unknown'}")
            if code not in (404, 500, 503):
                break
    raise RuntimeError("Gemini generation failed: " + "; ".join(failures))
    return SimpleNamespace(choices=[SimpleNamespace(message=SimpleNamespace(content=response.text))])

def embedding(model, input):
    response = client().models.embed_content(model=model.removeprefix("gemini/"), contents=input)
    return {"data": [{"embedding": e.values} for e in response.embeddings]}

from pydantic import BaseModel, Field
from tenacity import retry, wait_exponential, stop_after_attempt

load_dotenv(override=False)

# --- CONFIGURATION ---
MODEL = "gemini/gemini-3.5-flash-lite" 
EMBEDDING_MODEL = "gemini/gemini-embedding-001"

# FIX: Ensure this matches ingest.py exactly (Current folder, not parent)
DB_NAME = str(Path(__file__).parent / "preprocessed_db")
collection_name = "docs_gemini_embedding_001"
wait = wait_exponential(multiplier=1, min=10, max=240)

# Initialize Chroma
import shutil
import tempfile
import threading

@st.cache_resource
def runtime_database():
    # Keep repository artifacts untouched; SQLite needs writable files and directory.
    target = Path(tempfile.mkdtemp(prefix="insure-rag-")) / "db"
    shutil.copytree(DB_NAME, target)
    for p in target.rglob("*"):
        p.chmod(p.stat().st_mode | (0o700 if p.is_dir() else 0o600))
    target.chmod(0o700)
    db = PersistentClient(path=str(target))
    return db, db.get_or_create_collection(collection_name), threading.RLock()


@st.cache_resource(show_spinner="Preparing updated knowledge index (first run only)...")
def prepare_index():
    chroma, collection, index_lock = runtime_database()
    with index_lock:
        return _prepare_index(chroma, collection)

def _prepare_index(chroma, collection):
    # Re-embed existing saved passages, never mix embedding spaces.
    old = chroma.get_collection("docs")
    total = old.count()
    if not total:
        raise RuntimeError("Original knowledge index is empty")
    for offset in range(0, total, 32):
        batch = old.get(limit=32, offset=offset, include=["documents", "metadatas"])
        ids = batch["ids"]
        existing = set(collection.get(ids=ids, include=[])["ids"])
        missing = [i for i, id_ in enumerate(ids) if id_ not in existing]
        if not missing:
            continue
        texts = [batch["documents"][i] for i in missing]
        response = embedding(model=EMBEDDING_MODEL, input=texts)
        collection.upsert(ids=[ids[i] for i in missing], documents=texts,
                          metadatas=[batch["metadatas"][i] for i in missing],
                          embeddings=[item["embedding"] for item in response["data"]])
    if collection.count() != total:
        raise RuntimeError("Knowledge index migration incomplete")
    return True

RETRIEVAL_K = 20
FINAL_K = 10

SYSTEM_PROMPT = """
You are a knowledgeable, friendly assistant representing the company Insurellm.
Use the following context to answer the user's question accurately.
If you don't know the answer based on the context, say so.

Context:
{context}
"""

class Result(BaseModel):
    page_content: str
    metadata: dict

class RankOrder(BaseModel):
    order: list[int] = Field(
        description="The order of relevance of chunks, from most relevant to least relevant, by chunk id number"
    )

@retry(wait=wait, stop=stop_after_attempt(2), reraise=True)
def rerank(question, chunks):
    system_prompt = "You are a document re-ranker. Rank chunks by relevance to the question. Reply with ranked IDs only."
    
    user_prompt = f"Question: {question}\n\nChunks to rank:\n"
    for index, chunk in enumerate(chunks):
        user_prompt += f"# CHUNK ID {index + 1}: {chunk.page_content[:200]}...\n\n"
    
    try:
        response = completion(
            model=MODEL, 
            messages=[
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt}
            ],
            response_format=RankOrder
        )
        order = RankOrder.model_validate_json(response.choices[0].message.content).order
        return [chunks[i - 1] for i in order if 1 <= i <= len(chunks)]
    except Exception as e:
        # If reranking fails, just return the top chunks as-is
        return chunks[:5]

@retry(wait=wait, stop=stop_after_attempt(2), reraise=True)
def rewrite_query(question, history=[]):
    message = f"Conversation History: {history}\nUser Question: {question}\n\nRewrite this into a single, optimized search query for a technical knowledge base. Output ONLY the query."
    
    try:
        response = completion(
            model=MODEL, 
            messages=[{"role": "user", "content": message}]
        )
        return response.choices[0].message.content
    except:
        return question

@st.cache_resource(show_spinner="Building local search index...")
def local_index():
    from sklearn.feature_extraction.text import TfidfVectorizer
    root = Path(__file__).parent / "knowledge-base"
    chunks = []
    for path in sorted(root.rglob("*.md")):
        content = path.read_text(encoding="utf-8", errors="replace")
        for offset in range(0, len(content), 1200):
            passage = content[max(0, offset-200):offset+1200].strip()
            if passage:
                chunks.append(Result(page_content=passage, metadata={"source": str(path.relative_to(root))}))
    if not chunks:
        db, _, lock = runtime_database()
        with lock:
            old = db.get_collection("docs")
            for offset in range(0, old.count(), 128):
                batch = old.get(limit=128, offset=offset, include=["documents", "metadatas"])
                chunks.extend(Result(page_content=d, metadata=m or {}) for d,m in zip(batch["documents"],batch["metadatas"]) if d)
    if not chunks:
        raise RuntimeError("Knowledge base is empty")
    vectorizer = TfidfVectorizer(stop_words="english", ngram_range=(1,2), sublinear_tf=True)
    matrix = vectorizer.fit_transform([c.metadata.get("source","") + " " + c.page_content for c in chunks])
    return chunks, vectorizer, matrix

def fetch_context_unranked(question):
    chunks, vectorizer, matrix = local_index()
    scores = (matrix @ vectorizer.transform([question]).T).toarray().ravel()
    return [chunks[i] for i in scores.argsort()[::-1][:RETRIEVAL_K] if scores[i] > 0]

def fetch_context(original_question):
    return fetch_context_unranked(original_question)[:FINAL_K]

def answer_question(question: str, history: list[dict] = []):
    # --- 1. THE CHIT-CHAT ROUTER (NEW) ---
    # Detects if input is just a greeting to skip the database search
    greetings = ["hi", "hello", "hey", "greetings", "good morning", "good afternoon", "thanks", "thank you", "sup"]
    
    # Simple check: if the user's input is just a greeting word
    if question.strip().lower().rstrip("!.?") in greetings:
        return "Hello! I am the Insure LLM Assistant. Ask me about the insurance knowledge base, policies, or company information.", []

    # --- 2. THE REAL RAG LOGIC (EXISTING) ---
    chunks = fetch_context(question)
    
    if not chunks:
        # Fallback if DB search fails
        return "I'm sorry, I couldn't find specific details in the knowledge base. Could you rephrase your question about Insurellm?", []

    context_text = "\n\n".join(
        f"Source: {c.metadata.get('source', 'Unknown')}\nContent: {c.page_content}" for c in chunks
    )
    
    messages = [
        {"role": "system", "content": SYSTEM_PROMPT.format(context=context_text)},
        *history,
        {"role": "user", "content": question}
    ]
    
    try:
        response = completion(model=MODEL, messages=messages)
        return response.choices[0].message.content, chunks
    except Exception:
        excerpts = "\n\n".join("**Source: " + str(c.metadata.get("source", "Unknown")) + "**\n\n" + c.page_content[:800] for c in chunks[:3])
        return "Gemini generation is currently unavailable. Below are matching source excerpts from local search, not an AI-generated answer.\n\n" + excerpts, chunks[:3]