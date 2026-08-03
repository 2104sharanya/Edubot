"""
Streamlit application for PDF-based Retrieval-Augmented Generation (RAG)
using HuggingFace + Gemini + LangChain.

✅ FAISS-based vector DB
✅ Multiple PDFs (cumulative)
✅ Sidebar + 2-column UI
✅ PDF preview & chat history
✅ Summarization-based RAG (combine + reframe answers)
✅ Context-aware chat & vague-question handling
✅ Structured numbered output for 'types' queries
"""

import os
import sys
from pathlib import Path

# Add project root to path for imports
project_root = Path(__file__).parent.parent.parent
sys.path.insert(0, str(project_root))
import streamlit as st
import logging
import tempfile
import shutil
import pdfplumber
import warnings
from typing import List, Any, Optional
from datetime import datetime
from dotenv import load_dotenv
from langchain_google_genai import ChatGoogleGenerativeAI
import re
from langchain.schema import HumanMessage, SystemMessage
from PIL import Image
import io
from pydantic import BaseModel
import google.generativeai as genai_legacy
from langchain_mcp_adapters.client import MultiServerMCPClient
from langchain_mcp_adapters.tools import load_mcp_tools
import asyncio
import base64
from audio_recorder_streamlit import audio_recorder
from src.core.audio import transcribe_audio, text_to_speech, AudioStateManager, GoogleTTS
from docx import Document as DocxDocument

# MongoDB for persistent chat history
from pymongo.mongo_client import MongoClient
from pymongo.server_api import ServerApi
from bson.objectid import ObjectId


# ----------------- Suppress Warnings -----------------
warnings.filterwarnings("ignore", category=UserWarning)

# ----------------- Config -----------------
MAX_PDFS = 5

# 1️⃣ Streamlit page config
st.set_page_config(
    page_title="📄 AI PDF Chat Assistant",
    page_icon="🤖",
    layout="wide",
    initial_sidebar_state="expanded",
)

# 2️⃣ Load .env
load_dotenv()
GOOGLE_API_KEY = os.getenv("GOOGLE_API_KEY")
if not GOOGLE_API_KEY:
    st.error("❌ GOOGLE_API_KEY not found! Set it in .env or Streamlit Secrets.")
else:
    st.sidebar.success("✅ GOOGLE_API_KEY loaded.")

# ----------------- Imports for LangChain & HuggingFace -----------------
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_community.llms import HuggingFacePipeline
from langchain_community.vectorstores import FAISS
from langchain.schema import Document
from transformers import pipeline, BitsAndBytesConfig
import torch

# ----------------- Logging -----------------
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(levelname)s - %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
    force=True,
)
logger = logging.getLogger(__name__)

# ---- add near the top (globals) ----
from collections import deque
MCP_DEBUG_MAX = 6
if "mcp_debug" not in st.session_state:
        st.session_state["mcp_debug"] = deque(maxlen=MCP_DEBUG_MAX)

# ----------------- MongoDB Connection -----------------
MONGODB_URI = os.getenv("MONGODB_URI")

@st.cache_resource
def get_mongodb_client():
    """Initialize MongoDB client (cached)"""
    if not MONGODB_URI:
        return None
    try:
        client = MongoClient(MONGODB_URI, server_api=ServerApi('1'))
        client.admin.command('ping')
        logger.info("Successfully connected to MongoDB!")
        return client
    except Exception as e:
        logger.error(f"MongoDB connection failed: {e}")
        return None

def get_db():
    """Get database instance"""
    client = get_mongodb_client()
    if client is not None:
        return client["PDFBotDB"]
    return None

def is_mongodb_enabled():
    """Check if MongoDB is configured and connected"""
    return get_db() is not None

# ----------------- Chat History MongoDB Functions -----------------
def save_chat_to_mongodb(chat_id: str, chat_data: dict, chat_type: str = "pdf") -> bool:
    """Save chat to MongoDB"""
    db = get_db()
    if db is None:
        return False

    try:
        chats = db["chats"]
        # Convert chat_data for storage (exclude non-serializable items)
        store_data = {
            "chat_id": chat_id,
            "chat_type": chat_type,
            "messages": chat_data.get("messages", []),
            "updated_at": datetime.now(),
        }

        # Upsert: update if exists, insert if not
        chats.update_one(
            {"chat_id": chat_id},
            {"$set": store_data},
            upsert=True
        )
        return True
    except Exception as e:
        logger.error(f"Failed to save chat to MongoDB: {e}")
        return False

def load_chat_from_mongodb(chat_id: str) -> dict:
    """Load a specific chat from MongoDB"""
    db = get_db()
    if db is None:
        return None

    try:
        chats = db["chats"]
        chat = chats.find_one({"chat_id": chat_id})
        if chat:
            return {
                "messages": chat.get("messages", []),
                "vector_db": None,  # Will be rebuilt when PDFs are uploaded
                "file_uploads": [],
                "pdf_pages": [],
            }
        return None
    except Exception as e:
        logger.error(f"Failed to load chat from MongoDB: {e}")
        return None

def load_all_chats_from_mongodb(chat_type: str = "pdf") -> dict:
    """Load all chat IDs and basic info from MongoDB"""
    db = get_db()
    if db is None:
        return {}

    try:
        chats = db["chats"]
        all_chats = {}
        # Filter by chat_type, also include chats without chat_type field for backward compatibility
        query = {"$or": [{"chat_type": chat_type}, {"chat_type": {"$exists": False}}]} if chat_type == "pdf" else {"chat_type": chat_type}
        for chat in chats.find(query).sort("updated_at", -1):
            chat_id = chat.get("chat_id")
            if chat_id:
                all_chats[chat_id] = {
                    "messages": chat.get("messages", []),
                    "vector_db": None,
                    "file_uploads": [],
                    "pdf_pages": [],
                }
        return all_chats
    except Exception as e:
        logger.error(f"Failed to load chats from MongoDB: {e}")
        return {}

def delete_chat_from_mongodb(chat_id: str) -> bool:
    """Delete a chat from MongoDB"""
    db = get_db()
    if db is None:
        return False

    try:
        chats = db["chats"]
        chats.delete_one({"chat_id": chat_id})
        return True
    except Exception as e:
        logger.error(f"Failed to delete chat from MongoDB: {e}")
        return False

def sync_chats_to_session():
    """Load chats from MongoDB into session state on startup"""
    if not is_mongodb_enabled():
        return

    if "chats_loaded_from_db" not in st.session_state:
        db_chats = load_all_chats_from_mongodb(chat_type="pdf")
        if db_chats:
            # Merge with any existing session chats
            for chat_id, chat_data in db_chats.items():
                if chat_id not in st.session_state.get("chats", {}):
                    if "chats" not in st.session_state:
                        st.session_state["chats"] = {}
                    st.session_state["chats"][chat_id] = chat_data
        st.session_state["chats_loaded_from_db"] = True

def sync_diagram_chats_to_session():
    """Load diagram chats from MongoDB into session state on startup"""
    if not is_mongodb_enabled():
        return

    if "diagram_chats_loaded_from_db" not in st.session_state:
        db_chats = load_all_chats_from_mongodb(chat_type="diagram")
        if db_chats:
            # Merge with any existing session diagram chats
            for chat_id, chat_data in db_chats.items():
                if chat_id not in st.session_state.get("diagram_chats", {}):
                    if "diagram_chats" not in st.session_state:
                        st.session_state["diagram_chats"] = {}
                    st.session_state["diagram_chats"][chat_id] = chat_data
        st.session_state["diagram_chats_loaded_from_db"] = True

# ----------------- Utility Functions ----------------- 
# --- Put near your other utils ---
def _csv_to_args(s: str) -> list[str]:
    """
    Split a comma-separated args string into a list, trimming spaces.
    Example: '-y,@playwright/mcp,--stdio' -> ['-y', '@playwright/mcp', '--stdio']
    """
    if not s:
        return []
    return [part.strip() for part in s.split(",") if part.strip()]

def _parse_mcp_lines(s: str) -> list[dict]:
            """
            Parse textarea lines like: label|command|comma-separated-args
            Example:
            playwright|npx|-y,@executeautomation/playwright-mcp-server,--stdio
            ddg|npx|duckduckgo-mcp-server,--stdio
            """
            servers = []
            for raw in (s or "").splitlines():
                line = raw.strip()
                if not line or line.startswith("#"):
                    continue
                parts = line.split("|")
                label = (parts[0].strip() if len(parts) > 0 else "") or "mcp"
                cmd   =  parts[1].strip() if len(parts) > 1 else ""
                args_csv = parts[2].strip() if len(parts) > 2 else ""
                if not cmd:
                    continue
                args = _csv_to_args(args_csv)
                key = _derive_mcp_server_key(cmd, args)
                servers.append({"label": label, "command": cmd, "args": args, "key": key})
            return servers

def _derive_mcp_server_key(command: str, args: list[str]) -> str:
    """Create a stable, unique key for the configured MCP server."""
    base = (os.path.basename(command or "mcp") or "mcp").replace(".", "_").replace("-", "_")
    h = abs(hash((command or "") + " " + " ".join(args or []))) % 10_000_000
    return f"mcp_{base}_{h}"


def _looks_like_url(s: str) -> bool:
    return bool(re.match(r"^https?://", (s or "").strip(), re.I))

def _extract_urls(text: str) -> list[str]:
    if not text:
        return []
    urls = re.findall(r"https?://[^\s)>\]]+", text, flags=re.I)
    seen, out = set(), []
    for u in urls:
        if u not in seen:
            seen.add(u); out.append(u)
    return out

def _run_async(coro):
    """Safe asyncio runner for Streamlit."""
    try:
        return asyncio.run(coro)
    except RuntimeError:
        loop = asyncio.get_event_loop()
        return loop.run_until_complete(coro)

def _set_sidebar_mcp_status(label: str, ok: bool, extra: str = ""):
    box = st.sidebar.success if ok else st.sidebar.warning
    msg = f"{label}: {'OK' if ok else 'Check'}"
    if extra:
        msg += f" — {extra}"
    box(msg)

def estimate_limits(selected_model: str):
    """
    Return conservative word/row limits based on model family to avoid truncation.
    """
    m = (selected_model or "").lower()
    if "gemini-2.5-pro" in m:
        return dict(word_limit=1000, compare_rows=10)
    if "gemini-2.5-flash" in m or "gemini-2.0-flash" in m:
        return dict(word_limit=1000, compare_rows=12)
    if "flash-lite" in m:
        return dict(word_limit=850, compare_rows=10)
    # Small HF models (512 tokens default in your pipeline)
    return dict(word_limit=1000, compare_rows=12)

# --- add with other utils ---
def _strip_urls(text: str) -> str:
    if not text:
        return ""
    return re.sub(r"https?://[^\s)>\]]+", " ", text).strip()


def extract_compare_items(question: str) -> list[str]:
    """Robustly pull compare items: 'difference between tcp, udp, sctp' / 'tcp vs udp vs sctp'."""
    import re
    q = (question or "").lower().strip()
    m = re.search(r"\bbetween\b(.+)", q)
    span = m.group(1) if m else q
    span = re.sub(r"^(difference[s]?|differentiate|compare|contrast)\s*", "", span).strip()
    span = re.sub(r"\bvs\.?\b", ",", span)
    span = span.replace("/", ",").replace("|", ",").replace(";", ",").strip(" ?.!:")
    parts = []
    for chunk in re.split(r",", span):
        chunk = chunk.strip()
        if not chunk:
            continue
        if " and " in f" {chunk} ":
            parts.extend([s.strip() for s in chunk.split(" and ") if s.strip()])
        else:
            parts.append(chunk)
    seen, items = set(), []
    for p in parts:
        if p and p not in {"difference","differences","compare","contrast","versus","vs"} and p not in seen:
            seen.add(p); items.append(p)
    return items[:6]

def _keywords_from_urls(urls: list[str]) -> str:
    if not urls:
        return ""
    import urllib.parse as _u
    parts = []
    for u in urls:
        try:
            path = _u.urlparse(u).path or ""
            last = [p for p in path.split("/") if p][-1:]  # last non-empty segment
            if last:
                parts.append(last[0].replace("-", " ").replace("_", " "))
        except Exception:
            pass
    return " ".join(p for p in parts if p)


def looks_truncated(md: str) -> bool:
    """
    Heuristics: header-only, table-only head, bullets-only headings, dangling pipes.
    """
    if not md or len(md.strip()) < 12:
        return True
    text = md.strip()

    # Only a heading?
    import re
    if re.fullmatch(r"(#+ .+|\*\*.+\*\*)", text):
        return True

    # Table head present but no meaningful body (<=1 data row)
    if "|" in text:
        lines = [l.strip() for l in text.splitlines() if l.strip()]
        head_lines = [l for l in lines if l.startswith("|")]
        body_rows = [l for l in head_lines if l.count("|") >= 2 and not set(l) <= {"|", "-", " "} ]
        if len(body_rows) <= 2:  # title + separator but no data
            return True

        # dangling last line ends with pipe => likely cut
        if lines[-1].endswith("|"):
            return True

    # Many headings, almost no prose
    if text.count("\n") <= 3 and any(h in text for h in ["#", "##", "###"]):
        return True

    return False

def extract_text_from_docx(file_path: str) -> List[tuple]:
    """Extract text from a Word document, returning list of (text, page_num) tuples.
    Since DOCX doesn't have pages, we treat each paragraph as a unit and group them."""
    doc = DocxDocument(file_path)
    paragraphs = []
    current_text = []
    current_page = 1
    char_count = 0

    for para in doc.paragraphs:
        text = para.text.strip()
        if text:
            current_text.append(text)
            char_count += len(text)
            # Approximate page breaks every ~3000 characters
            if char_count > 3000:
                paragraphs.append(("\n".join(current_text), current_page))
                current_text = []
                char_count = 0
                current_page += 1

    # Don't forget the last page
    if current_text:
        paragraphs.append(("\n".join(current_text), current_page))

    return paragraphs if paragraphs else [("", 1)]


def extract_text_from_txt(file_path: str) -> List[tuple]:
    """Extract text from a TXT file, returning list of (text, page_num) tuples."""
    with open(file_path, 'r', encoding='utf-8', errors='ignore') as f:
        content = f.read()

    # Split into approximate "pages" of ~3000 characters
    pages = []
    page_size = 3000
    page_num = 1

    for i in range(0, len(content), page_size):
        chunk = content[i:i + page_size]
        if chunk.strip():
            pages.append((chunk, page_num))
            page_num += 1

    return pages if pages else [("", 1)]


def create_vector_db(file_uploads: List[Any]) -> FAISS:
    all_chunks = []
    for file_idx, file_upload in enumerate(file_uploads, start=1):
        temp_dir = tempfile.mkdtemp()
        path = os.path.join(temp_dir, file_upload.name)
        with open(path, "wb") as f:
            f.write(file_upload.getvalue())

        file_ext = file_upload.name.lower().split('.')[-1]

        try:
            if file_ext == 'pdf':
                # Handle PDF files
                with pdfplumber.open(path) as pdf:
                    for i, page in enumerate(pdf.pages):
                        text = page.extract_text()
                        if not text:
                            continue
                        doc = Document(
                            page_content=text,
                            metadata={
                                "source": file_upload.name,
                                "page": i + 1,
                                "file_index": file_idx,
                                "file_type": "pdf"
                            }
                        )
                        splitter = RecursiveCharacterTextSplitter(chunk_size=2000, chunk_overlap=200)
                        chunks = splitter.split_documents([doc])
                        all_chunks.extend(chunks)

            elif file_ext in ['docx', 'doc']:
                # Handle Word documents
                logger.info(f"Processing Word document: {file_upload.name}")
                if file_ext == 'doc':
                    logger.warning(f"Older .doc format detected for {file_upload.name}. May have issues - convert to .docx for best results.")
                pages = extract_text_from_docx(path)
                logger.info(f"Extracted {len(pages)} pages from {file_upload.name}")
                doc_chunks_count = 0
                for text, page_num in pages:
                    if not text:
                        logger.warning(f"Empty page {page_num} in {file_upload.name}")
                        continue
                    logger.debug(f"Page {page_num}: {len(text)} chars")
                    doc = Document(
                        page_content=text,
                        metadata={
                            "source": file_upload.name,
                            "page": page_num,
                            "file_index": file_idx,
                            "file_type": "docx"
                        }
                    )
                    splitter = RecursiveCharacterTextSplitter(chunk_size=2000, chunk_overlap=200)
                    chunks = splitter.split_documents([doc])
                    all_chunks.extend(chunks)
                    doc_chunks_count += len(chunks)
                logger.info(f"Created {doc_chunks_count} chunks from {file_upload.name}")

            elif file_ext == 'txt':
                # Handle text files
                pages = extract_text_from_txt(path)
                for text, page_num in pages:
                    if not text:
                        continue
                    doc = Document(
                        page_content=text,
                        metadata={
                            "source": file_upload.name,
                            "page": page_num,
                            "file_index": file_idx,
                            "file_type": "txt"
                        }
                    )
                    splitter = RecursiveCharacterTextSplitter(chunk_size=2000, chunk_overlap=200)
                    chunks = splitter.split_documents([doc])
                    all_chunks.extend(chunks)
            else:
                logger.warning(f"Unsupported file type: {file_ext}")

        except Exception as e:
            logger.error(f"Error processing {file_upload.name}: {e}")
            raise
        finally:
            shutil.rmtree(temp_dir)

    embeddings = HuggingFaceEmbeddings(
        model_name="sentence-transformers/all-MiniLM-L6-v2",
        model_kwargs={"device": "cpu"}
    )
    return FAISS.from_documents(all_chunks, embeddings)

@st.cache_resource
def get_hf_pipeline(model_name: str):
    quantization_config = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_compute_dtype=torch.float16,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_use_double_quant=True,
    )
    device = 0 if torch.cuda.is_available() else -1
    task = "text2text-generation" if "t5" in model_name.lower() or "bart" in model_name.lower() else "text-generation"

    pipe = pipeline(
        task,
        model=model_name,
        tokenizer=model_name,
        max_new_tokens=512,
        device=device,
        trust_remote_code=True,
        quantization_config=quantization_config if device != -1 else None,
    )
    return HuggingFacePipeline(pipeline=pipe)


@st.cache_resource
def get_gemini_llm(model_name: str = "gemini-2.0-flash-001"):
    if not GOOGLE_API_KEY:
        raise ValueError("❌ GOOGLE_API_KEY not found.")
    return ChatGoogleGenerativeAI(
        model=model_name,
        temperature=0,
        max_output_tokens=8192,
        google_api_key=GOOGLE_API_KEY,
        credentials=None
    )

def is_compare_query(q: str) -> bool:
    ql = q.lower()
    keys = ["difference", "differences", "differentiate", "compare", "contrast", "versus", "vs", "vs."]
    return any(k in ql for k in keys)

def format_numbered_list(text: str) -> str:
    lines = [line.strip() for line in text.split("\n") if line.strip()]
    formatted = []
    count = 1
    for line in lines:
        if not line[0].isdigit():
            formatted.append(f"{count}. {line}")
            count += 1
        else:
            formatted.append(line)
    return "\n".join(formatted)

def is_comparison_question(question: str) -> bool:
    comparison_keywords = ["difference", "differences", "compare", "versus", "vs", "contrast"]
    return any(k in question.lower() for k in comparison_keywords)


def is_followup_about_previous(question: str) -> bool:
    """Detect if question is about previous answer/question in chat history."""
    ql = question.lower()

    # If question contains a URL, it's NOT a follow-up (it's a new request)
    if "http://" in ql or "https://" in ql or "www." in ql:
        return False

    # Keywords that indicate reference to previous conversation
    previous_refs = [
        "previous answer", "previous response", "previous question",
        "last answer", "last response", "last question",
        "above answer", "above response", "your answer", "your response",
        "that answer", "that response",
        "earlier answer", "earlier response",
        "the content", "previous content", "the above",
    ]

    # Action words that ONLY apply when combined with previous refs or very short questions
    action_words = [
        "shorten", "reduce", "decrease", "condense",
        "expand", "elaborate", "more detail",
        "simplify", "rephrase", "rewrite", "reformat",
    ]

    has_previous_ref = any(ref in ql for ref in previous_refs)
    has_action = any(action in ql for action in action_words)

    # Return true ONLY if:
    # 1. Has explicit reference to previous answer/response, OR
    # 2. Has action word AND is a very short question (< 10 words) with no new content indicators
    if has_previous_ref:
        return True
    if has_action and len(ql.split()) < 10:
        return True
    return False


def split_prompt_into_tasks(prompt: str, llm=None) -> list[str]:
    """
    Use LLM to segment a compound prompt into distinct sub-questions/tasks.
    """
    if not llm:
        return [prompt]

    system = "You are a task splitter. Extract distinct questions from the user input. Output JSON array of strings only."
    human = f"User prompt: {prompt}"
    try:
        res = llm.invoke([SystemMessage(content=system), HumanMessage(content=human)])
        tasks = _safe_json_list(res.content)
        return tasks if tasks else [prompt]
    except Exception:
        return [prompt]


def summarize_chunk(chunk_text: str, llm) -> str:
    """
    Summarizes a single chunk of text into a concise, non-repetitive summary.
    """
    prompt = f"""
You are an intelligent assistant. Summarize the following text concisely,
focusing on the main points. Use bullet points if appropriate.

Text:
{chunk_text}
"""
    try:
        return llm.invoke(prompt).content.strip()
    except Exception:
        return chunk_text[:200]  # fallback

def get_relevant_chunks(vector_db: FAISS, question: str, k: int = 8, max_chars: int = 8000):
    """
    Retrieve top-k by similarity, lightly dedupe, and trim to a char budget.
    Returns a list of dicts with text and metadata.
    """
    if vector_db is None:
        return []

    # pull top-k (cap by db size)
    num_docs = len(vector_db.index_to_docstore_id)
    k = min(k, max(8, min(12, num_docs)))  # keep it small; we’ll stuff
    hits = vector_db.similarity_search_with_score(question, k=k)

    # simple near-duplicate filter by hashing normalized lines
    seen = set()
    cleaned = []
    for doc, score in hits:
        text = (doc.page_content or "").strip()
        if not text:
            continue
        key = re.sub(r"\W+", " ", text.lower())[:200]
        if key in seen:
            continue
        seen.add(key)
        cleaned.append({
            "text": text,
            "source": doc.metadata.get("source", "PDF"),
            "page": doc.metadata.get("page", None),
            "pdf_index": doc.metadata.get("pdf_index"), 
            "score": score
        })

    # trim to a max character budget (keep strongest first)
    cleaned.sort(key=lambda x: x["score"])  # lower score = closer
    acc, out = 0, []
    for c in cleaned:
        if acc + len(c["text"]) > max_chars:
            break
        out.append(c)
        acc += len(c["text"])
    return out

def is_examples_query(q: str) -> bool:
    ql = q.lower()
    keys = ["example", "examples", "case study", "case studies", "instances", "illustrate", "list examples"]
    return any(k in ql for k in keys)


def make_context_block(passages):
    """
    Build a context section the LLM can cite from, using PDF index IDs.
    Adds section markers to help LLM give equal attention to all parts.
    """
    if not passages:
        return ""

    blocks = []
    total = len(passages)

    for i, p in enumerate(passages):
        pdf_index = p.get("pdf_index")
        src = p.get("source", "PDF")
        page = p.get("page")
        pdf_index = pdf_index if pdf_index is not None else "?"
        tag = f"[{pdf_index} - {src}" + (f" p.{page}]" if page else "]")
        text = (p.get("text") or "").strip()
        if text:
            # Add section markers for beginning/middle/end
            if i == 0:
                blocks.append(f"--- BEGINNING OF CONTENT ---\n{tag}\n{text}\n")
            elif i == total - 1:
                blocks.append(f"--- END OF CONTENT (EQUALLY IMPORTANT) ---\n{tag}\n{text}\n")
            elif i == total // 2:
                blocks.append(f"--- MIDDLE OF CONTENT ---\n{tag}\n{text}\n")
            else:
                blocks.append(f"{tag}\n{text}\n")
    return "\n".join(blocks)

def format_chat_history(chat_history: List[dict], max_turns: int = 5) -> str:
    """Format recent chat history for context with clear numbering"""
    if not chat_history:
        return ""

    # Get last N turns (excluding the current question which will be added separately)
    recent = chat_history[-(max_turns * 2):]  # Each turn has user + assistant

    if not recent:
        return ""

    formatted = []
    question_num = 0
    total_questions = sum(1 for msg in recent if msg.get("role") == "user")

    for msg in recent:
        role = msg.get("role", "")
        content = msg.get("content", "")
        if role == "user":
            question_num += 1
            # Mark the most recent question clearly
            if question_num == total_questions:
                formatted.append(f"[PREVIOUS/MOST RECENT Question #{question_num}] User: {content}")
            else:
                formatted.append(f"[Question #{question_num}] User: {content}")
        elif role == "assistant":
            # Truncate long assistant responses
            truncated = content[:500] + "..." if len(content) > 500 else content
            formatted.append(f"[Answer #{question_num}] Assistant: {truncated}")

    if formatted:
        return "Chat history (in chronological order, oldest first):\n" + "\n".join(formatted) + "\n\n"
    return ""

def build_messages(
    question: str,
    context_block: str,
    mode: str = "default",
    word_limit: int = 400,
    compare_rows: int = 8,
    short_mode: bool = False,
    compare_items: Optional[list[str]] = None,
    chat_history: Optional[List[dict]] = None,
):
    force_table = (mode == "compare")

    base_rules = [
        "Answer STRICTLY from the provided passages. Do NOT add extra sections or topics not asked for.",
        "STAY ON TOPIC: Only answer what was asked. Do not add 'bonus' sections, related concepts, or additional information unless explicitly requested.",
        "Heavily PARAPHRASE and synthesize; do not repeat sentences verbatim.",
        "If a fact is missing in the passages, say so explicitly; do not hallucinate.",
        "CRITICAL: If content is extensive, SUMMARIZE to cover ALL points rather than giving detailed explanations that get cut off.",
        "NEVER cut off mid-answer. If you have many points, give brief 1-2 line summaries for each to ensure completeness.",
        "Adapt response length to query type - concise for lists/classify, detailed only when explicitly asked to explain.",
    ]

    if mode == "list":
        mode_rules = [
            "Provide a CONCISE bulleted or numbered list.",
            "Keep each item to 1-2 lines maximum.",
            "For classify/categorize queries: List category name with a ONE sentence definition only.",
            "NO elaboration, NO examples, NO extra sections - just the list.",
            "Cover ALL items/categories mentioned in the content - completeness over detail.",
            "Maximum ~250 words total. If many items, use shorter descriptions.",
        ]
    elif mode == "explain":
        mode_rules = [
            "Provide a DETAILED and ELABORATE explanation.",
            "For each point: give definition + how it works + examples + significance.",
            "Use proper structure with headings/subheadings for each major topic.",
            "Be thorough - explain concepts fully, not just surface-level descriptions.",
            "If explaining multiple items, give substantial coverage (3-5 sentences each minimum).",
            "Aim for ~600-1000 words - be comprehensive. User wants DETAIL.",
            "Do NOT add unrelated bonus sections, but DO elaborate fully on what was asked.",
        ]
    elif mode == "examples":
        mode_rules = [
            ("Produce a concise bulleted list of examples with 1–2 sentences each."
             if short_mode else
             "Produce a bulleted list of as many distinct examples as supported (aim for 8–15 if available), with 1–3 sentences each."),
            "For each example: **bold the example name** and paraphrase the key point(s)."
        ]
    elif mode == "compare":
        rows = max(4 if short_mode else compare_rows, 4)
        mode_rules = [
            "OUTPUT ONLY a complete Markdown table (no preamble).",
            "The first column is 'Feature'; add one column per compared item.",
            "Columns must correspond EXACTLY to the provided item list and order, if given.",
            "Do not stop early; the table must include the header, separator, and all rows."
        ]
    elif mode == "types":
        mode_rules = [
            ("List fewer types (3–5). For each: a 1-sentence definition and 1–2 example bullets."
             if short_mode else
             "The user asked about TYPES/CATEGORIES related to the query. Structure the answer by type. For each type: provide a 1–2 sentence definition and multiple example bullets."),
            "For each example, **bold the name** and write 1–3 sentences drawn from the passages (paraphrase)."
        ]
    else:
        mode_rules = [
            "Infer the user's intent from the question (define, explain, list, steps, pros/cons, summarize).",
            "Match response length to query complexity - simple questions get brief answers.",
            "If there's extensive content, provide a SUMMARY that covers all major topics rather than cutting off.",
            "Use numbered/bulleted structure for clarity.",
            "Aim for ~200-400 words - enough to be helpful without being overwhelming.",
            "NEVER cut off mid-sentence or leave content incomplete. If space is limited, summarize remaining points.",
        ]
    # Optional clause the model sees for comparisons
    compare_clause = (
        "\n\nThis query appears to be a comparison. Produce ONLY a Markdown table. "
        "Include a first column 'Feature' and one column per item. Keep rows concise."
        if force_table else ""
    )

    # Explicit list of columns to lock the table when comparing 3+ items
    items_clause = ""
    if mode == "compare" and compare_items:
        items_clause = (
            "\n\nColumns (use EXACTLY these, in order):\n| "
            + " | ".join(compare_items)
            + " |"
        )

    # Format chat history for context
    history_block = format_chat_history(chat_history) if chat_history else ""

    system = SystemMessage(content="\n".join(base_rules + mode_rules))

    # Add reminder for equal coverage after context
    coverage_reminder = "\n\n[REMINDER: Cover ALL sections above equally - beginning, middle, AND end. Do not neglect later content.]"

    human = HumanMessage(content=(
        f"{history_block}"
        f"Current user question:\n{question}\n\n"
        "Context passages (for your reference only; do not include citations in the output):\n"
        f"{context_block}"
        f"{coverage_reminder}"
        f"{compare_clause}"
        f"{items_clause}"
    ))
    return [system, human]

def build_sources_legend(passages) -> str:
    """Return a legend mapping [PDF ID] to the PDF filename."""
    mapping = {}
    for p in passages:
        idx = p.get("pdf_index")
        name = p.get("source", "PDF")
        if idx is not None:
            mapping[idx] = name
    if not mapping:
        return ""
    lines = ["\n\n**Sources**"]
    for k in sorted(mapping.keys()):
        lines.append(f"[{k}] {mapping[k]}")
    return "\n".join(lines)

def is_types_query(q: str) -> bool:
    ql = q.lower()
    keys = ["type", "types", "kinds", "categories", "classification", "classify", "classifications"]
    return any(k in ql for k in keys)

def is_list_query(q: str) -> bool:
    """Detect if user wants a simple list (concise, no elaboration)"""
    ql = q.lower()
    # Check for explicit list keywords at the start or as main verb
    list_patterns = ["list ", "list the", "give me a list", "provide a list", "enumerate", "name the", "what are the", "mention ", "classify", "classification of", "categorize", "categories of"]
    return any(ql.startswith(p) or p in ql for p in list_patterns)

def is_explain_query(q: str) -> bool:
    """Detect if user wants detailed explanation"""
    ql = q.lower()
    explain_patterns = [
        "explain", "elaborate", "describe in detail", "tell me about",
        "in detail", "detailed", "in depth", "thoroughly", "comprehensive",
        "how does", "why does", "what does", "discuss", "describe"
    ]
    return any(p in ql for p in explain_patterns)

import json
from collections import defaultdict

def _safe_json_list(s: str):
    try:
        data = json.loads(s)
        return data if isinstance(data, list) else []
    except Exception:
        # Try to extract the first JSON array substring
        import re
        m = re.search(r"\[.*\]", s, flags=re.S)
        if m:
            try:
                data = json.loads(m.group(0))
                return data if isinstance(data, list) else []
            except Exception:
                return []
        return []

def dedupe_passages(passages):
    seen = set()
    out = []
    for p in passages:
        key = re.sub(r"\W+", " ", (p.get("text","") or "").lower())[:220]
        if key in seen or not p.get("text"):
            continue
        seen.add(key)
        out.append(p)
    return out

def merge_trim_cap(passages, max_chars: int = 120000, per_pdf_cap: int = 10, per_source_cap: int = 1):
    """
    Sort by score (lower is better), diversify across sources, then trim to a total char budget.
    - per_pdf_cap: cap within the same PDF (for uploaded docs)
    - per_source_cap: cap within the same 'source' (e.g., MCP:notion, MCP:playwright)
    """
    from collections import defaultdict

    passages = [p for p in passages if p.get("text")]
    passages.sort(key=lambda x: x.get("score", 1e9))

    counts_pdf = defaultdict(int)
    counts_src = defaultdict(int)
    bag = []

    for p in passages:
        idx = p.get("pdf_index")
        src = p.get("source") or "unknown"

        # Enforce per-source cap (prevents MCP:Notion flooding everything)
        if counts_src[src] >= per_source_cap:
            continue

        # For uploaded PDFs, also respect per-PDF cap (for variety across PDFs)
        if idx is not None and counts_pdf[idx] >= per_pdf_cap:
            continue

        bag.append(p)
        counts_src[src] += 1
        if idx is not None:
            counts_pdf[idx] += 1

    acc, final = 0, []
    for p in bag:
        t = p["text"]
        if acc + len(t) > max_chars:
            break
        final.append(p)
        acc += len(t)

    return final

def extract_example_names_from_context(context_block: str, llm, max_items: int = 18):
    """
    Ask the LLM to propose example names it sees in the context.
    Returns a list of strings (example names).
    """
    prompt = f"""
        Extract example names of key entities, events, items, cases, methods, or terms
        that are relevant to the user's question and appear in the context.
        Return ONLY a JSON array of strings (no commentary). Max {max_items} items.
        Context:
        {context_block}
    """

    try:
        res = llm.invoke(prompt)
        text = getattr(res, "content", "") or str(res)
        items = _safe_json_list(text)
        # keep unique, non-empty, shortish names
        out, seen = [], set()
        for s in items:
            if isinstance(s, str):
                n = s.strip()
                if n and n.lower() not in seen and len(n) < 120:
                    out.append(n)
                    seen.add(n.lower())
        return out[:max_items]
    except Exception:
        return []

def expand_context_for_types(question: str, vector_db: FAISS, llm, base_k=12, base_max_chars=12000) -> list:
    """
    1) Get base relevant passages.
    2) From base context, extract candidate example names via a tiny LLM call.
    3) For each example, run secondary retrieval to pull description-rich snippets.
    4) Merge, dedupe, diversify per PDF, and trim.
    """
    base = get_relevant_chunks(vector_db, question, k=base_k, max_chars=base_max_chars)
    if not base:
        return []

    # DISABLED extra LLM call to save API quota - just use base retrieval
    # To re-enable: set ENABLE_TYPES_EXPANSION = True
    ENABLE_TYPES_EXPANSION = False
    if not ENABLE_TYPES_EXPANSION:
        return base

    ctx = make_context_block(base)
    example_names = extract_example_names_from_context(ctx, llm, max_items=18)

    # Secondary retrieval for each example
    added = []
    for name in example_names:
        try:
            hits = vector_db.similarity_search_with_score(name, k=2)
        except Exception:
            hits = []
        for doc, score in hits:
            text = (doc.page_content or "").strip()
            if not text:
                continue
            added.append({
                "text": text,
                "source": doc.metadata.get("source", "PDF"),
                "page": doc.metadata.get("page"),
                "pdf_index": doc.metadata.get("pdf_index"),
                "score": score,
            })

    merged = dedupe_passages(base + added)
    merged = merge_trim_cap(merged, max_chars=60000, per_pdf_cap=10)
    return merged

def _serialize_tool_catalog(tools) -> list[dict]:
    """
    Serialize tools for the planner WITHOUT guessing names/args.
    Include a minimal JSON schema for args when available.
    """
    cat = []
    for t in tools:
        entry = {
            "name": t.name,
            "description": getattr(t, "description", "") or "",
        }
        # Try to expose argument schema exactly, so LLM knows required keys/types
        schema = None
        args_schema = getattr(t, "args_schema", None)
        if args_schema is not None:
            # Pydantic v2
            get_json_schema = getattr(args_schema, "model_json_schema", None)
            # Pydantic v1
            get_schema = getattr(args_schema, "schema", None)
            try:
                if callable(get_json_schema):
                    schema = get_json_schema()
                elif callable(get_schema):
                    schema = get_schema()
            except Exception:
                schema = None
        if schema:
            entry["args_schema"] = schema  # <- LLM will see exact arg names/types/required
        cat.append(entry)
    return cat

def _llm_plan_tools(question: str, tool_catalog: list[dict], llm, urls: list[str]) -> list[dict]:
    import json as _json, json, ast, re
    sys = (
        "You are a planner. OUTPUT MUST BE VALID JSON and nothing else.\n"
        "Pick ONLY from the tools listed below. Use args EXACTLY as in args_schema.\n"
        "If the query involves Notion, first use 'notion-search' to find pages, then use 'notion-fetch' to retrieve their full contents.\n"
        "If no tool fits, output an empty JSON array [].\n"
        "If candidate_urls is empty, DO NOT use any 'browser_*' tools or navigate to external sites.\n"
        "Only use browser_* tools when a URL was explicitly provided by the user.\n"
        "For Notion tools: never pass external web URLs to notion-fetch. Only use Notion page/database URLs or UUIDs."
        "When in doubt with Notion, start with notion-search using the user's query text (without URLs)."
        "Format: a JSON array of objects: [{\"tool\":\"<exact>\",\"args\":{...}}]\n"
        "Do NOT include any explanation, commentary, or code fences.\n"
        "\n"
        "Example (good):\n"
        "[{\"tool\":\"browser_navigate\",\"args\":{\"url\":\"https://example.com\"}}]\n"
        "Example (bad — will be rejected):\n"
        "I will navigate...\\n[{\"tool\":...}]"
    )
    user = _json.dumps({
        "user_request": question,
        "candidate_urls": urls,
        "available_tools": tool_catalog,
    }, ensure_ascii=False)

    def _strip_code_fences(s: str) -> str:
        s = (s or "").strip()
        if s.startswith("```"): s = "\n".join(s.splitlines()[1:])
        if s.endswith("```"):  s = "\n".join(s.splitlines()[:-1])
        return s.strip()

    def _extract_json_array(s: str) -> str | None:
        # find first top-level [...] block
        start = s.find("[")
        if start < 0: return None
        depth = 0
        for i, ch in enumerate(s[start:], start=start):
            if ch == "[": depth += 1
            elif ch == "]":
                depth -= 1
                if depth == 0:
                    return s[start:i+1]
        return None

    def _parse_plan(text: str):
        # 1) try direct JSON
        try:
            return json.loads(text)
        except Exception:
            pass
        # 2) try extracting the array
        arr = _extract_json_array(text)
        if arr:
            try:
                return json.loads(arr)
            except Exception:
                # 3) last resort: many models emit Python-literals; try ast.literal_eval safely
                try:
                    py_obj = ast.literal_eval(arr)
                    return py_obj
                except Exception:
                    pass
        return None

    # ---- call LLM
    msgs = [SystemMessage(content=sys), HumanMessage(content=user)]
    print("🔎 [Planner] Question:", question)
    print("🔎 [Planner] Candidate URLs:", urls)
    print("🔎 [Planner] Available tools:", [t.get("name") for t in tool_catalog])

    res = llm.invoke(msgs)
    raw = getattr(res, "content", None) or str(res) or ""
    print("📝 [Planner] Raw LLM output:\n", raw)

    cleaned_text = _strip_code_fences(raw)
    steps = _parse_plan(cleaned_text)

    if steps is None:
        start = cleaned_text.find("[")
        end   = cleaned_text.rfind("]")
        if start != -1 and end != -1 and end > start:
            try:
                steps = json.loads(cleaned_text[start:end+1])
            except Exception:
                steps = None

    # If still nothing AND this catalog is Notion, force a safe default plan
    is_notion_catalog = any((t.get("name","") or "").startswith("notion-") for t in tool_catalog)
    if steps is None and is_notion_catalog:
        try:
            user_obj = json.loads(user)
            fallback_q = (user_obj.get("user_request") or "").strip()
        except Exception:
            fallback_q = ""
        steps = [{
            "tool": "notion-search",
            "args": {"query": _strip_urls(fallback_q) or fallback_q, "query_type": "internal"}
        }]

    if isinstance(steps, list):
        cleaned = []
        for s in steps:
            if isinstance(s, dict) and isinstance(s.get("tool"), str) and isinstance(s.get("args", {}), dict):
                cleaned.append({"tool": s["tool"], "args": s.get("args", {})})
        print("✅ [Planner] Parsed plan:", cleaned)
        return cleaned[:5]

    print("❌ [Planner] Could not parse planner output as JSON/array.")
    return []

async def _execute_mcp_plan(connection, steps: list[dict]) -> list[str]:
    import json as _json, re
    texts = []
    # Pass connection directly so tools create sessions on-the-fly for each invocation
    tools = await load_mcp_tools(None, connection=connection)
    name_map = {t.name: t for t in tools}

    def _coerce_to_text(obj) -> str:
        """
        Recursively extract *all* human-readable text from a Notion-like JSON structure.
        """
        import re
        if obj is None:
            return ""

        # Direct string
        if isinstance(obj, str):
            return obj.strip()

        # Rich_text arrays
        if isinstance(obj, list):
            parts = []
            for x in obj:
                s = _coerce_to_text(x)
                if s:
                    parts.append(s)
            return " ".join(parts)

        # Dicts
        if isinstance(obj, dict):
            # Notion 'plain_text' or 'text' node
            if "plain_text" in obj:
                return str(obj.get("plain_text") or "").strip()
            if "text" in obj and isinstance(obj["text"], dict):
                return _coerce_to_text(obj["text"])

            # Block types (paragraph, heading_1, bulleted_list_item, etc.)
            for k in ("paragraph", "heading_1", "heading_2", "heading_3",
                    "bulleted_list_item", "numbered_list_item", "quote",
                    "to_do", "toggle", "callout", "synced_block", "child_page"):
                if k in obj:
                    return _coerce_to_text(obj[k])

            # Generic deep scan
            out = []
            for v in obj.values():
                s = _coerce_to_text(v)
                if s:
                    out.append(s)
            text = " ".join(out)
            # collapse excessive whitespace
            text = re.sub(r"\s{2,}", " ", text)
            return text.strip()
        
        return ""

    def _maybe_json(s):
        if not isinstance(s, str): return None
        s = s.strip()
        # try direct JSON
        try:
            return _json.loads(s)
        except Exception:
            pass
        # try to extract first {...} or [...] block
        start = s.find("{")
        if start < 0:
            start = s.find("[")
        if start >= 0:
            depth = 0
            for i, ch in enumerate(s[start:], start=start):
                if ch in "[{": depth += 1
                elif ch in "]}":
                    depth -= 1
                    if depth == 0:
                        try:
                            return _json.loads(s[start:i+1])
                        except Exception:
                            return None
        return None

    async def _notion_fetch_top(out_obj, limit=3):
        """Given notion-search result (dict or parsed), fetch top N pages' full content."""
        logger.info(f"_notion_fetch_top called with: {type(out_obj)}, keys={out_obj.keys() if isinstance(out_obj, dict) else 'N/A'}")
        if not isinstance(out_obj, dict):
            logger.warning(f"_notion_fetch_top: out_obj is not dict, it's {type(out_obj)}")
            return []
        results = out_obj.get("results") or out_obj.get("data") or out_obj.get("pages") or []
        logger.info(f"_notion_fetch_top: found {len(results)} results")
        fetched_texts = []
        # Try multiple possible tool names for fetching
        notion_fetch = name_map.get("notion-fetch") or name_map.get("notion_fetch") or name_map.get("fetch") or name_map.get("get_page") or name_map.get("notion-get-page")
        logger.info(f"_notion_fetch_top: available tools={list(name_map.keys())}, notion_fetch={notion_fetch}")
        if not notion_fetch or not results:
            return []

        # support multiple shapes
        def _extract_id(r):
            for k in ("id", "page_id", "uuid", "pageId", "pageID"):
                v = r.get(k)
                if isinstance(v, str) and v:
                    return v
            # nested
            if "page" in r and isinstance(r["page"], dict):
                for k in ("id", "page_id", "uuid"):
                    v = r["page"].get(k)
                    if isinstance(v, str) and v:
                        return v
            return None

        count = 0
        for r in results:
            if count >= limit: break
            pid = _extract_id(r) or (r.get("url") or "").split("-")[-1]  # last resort: from pretty URL
            if not pid: 
                continue
            try:
                full = await notion_fetch.ainvoke({"id": pid})
                # collect generous text
                print(f"✅ fetched page {pid}, size={len(str(full))}")

                if isinstance(full, str):
                    fetched_texts.append(full[:60000])
                elif isinstance(full, dict):
                    fetched_texts.append(_coerce_to_text(full)[:60000])
                    if "blocks" in full:
                        blocks_text = _coerce_to_text(full["blocks"])
                        if blocks_text and len(blocks_text) > len(_coerce_to_text(full)):
                            fetched_texts.append(blocks_text[:60000])
                elif isinstance(full, list):
                    fetched_texts.append(_coerce_to_text(full)[:60000])
                
                count += 1
            except Exception:
                continue
        return fetched_texts

    # ---- execute tools ----
    for step in steps:
        tool_name = step.get("tool")
        tool = name_map.get(tool_name)
        if not tool:
            logger.warning(f"MCP tool '{tool_name}' not found in available tools")
            continue

        args = step.get("args", {}) or {}
        try:
            logger.info(f"Executing MCP tool: {tool_name} with args: {args}")
            out = await tool.ainvoke(args)
            logger.info(f"MCP tool {tool_name} returned type={type(out).__name__}, len={len(str(out))} chars")
        except Exception as e:
            logger.error(f"MCP tool {tool_name} failed: {e}")
            continue

        # Handle tuple results (content, artifacts) from MCP tools
        if isinstance(out, tuple) and len(out) >= 1:
            logger.info(f"MCP tool returned tuple, extracting first element")
            out = out[0]

        # Handle list of strings
        if isinstance(out, list) and all(isinstance(x, str) for x in out):
            out = "\n".join(out)

        # Clean & keep long
        if isinstance(out, str):
            out_text = out
            parsed = _maybe_json(out_text)
        else:
            out_text = _coerce_to_text(out)
            parsed = out if isinstance(out, dict) else None

        logger.info(f"MCP tool {tool_name} processed: out_text_len={len(out_text)}, parsed={parsed is not None}")

        # Notion: if this was a search, auto-follow with fetch on top N results
        is_notion_search = step.get("tool") in ("notion-search", "notion_search", "search", "notion-query")
        if is_notion_search:
            logger.info(f"Notion search detected, raw output type: {type(out)}, text preview: {str(out)[:500]}")
            fetched = await _notion_fetch_top(parsed or _maybe_json(out_text) or {}, limit=5)
            logger.info(f"Notion fetch returned {len(fetched)} text chunks")
            texts.extend(f for f in fetched if f)

        # Add the original output too (sometimes contains useful metadata/snippets)
        if out_text:
            if "<" in out_text and ">" in out_text and len(out_text) > 60:
                out_text = re.sub(r"(?is)<(script|style)[^>]*>.*?</\1>", " ", out_text)
                out_text = re.sub(r"(?s)<[^>]+>", " ", out_text)
                out_text = re.sub(r"\s{2,}", " ", out_text)
            texts.append(out_text.strip()[:60000])
        # ---- After collecting all texts from all tool steps ----
    
    total_chars = sum(len(t) for t in texts)
    logger.info(f"🧩 Notion fetched {len(texts)} chunks, total chars: {total_chars}")
    if texts:
        # Merge all fetched text chunks into one large string (for richer context)
        joined = "\n\n".join(texts)
        return [joined[:30000]]  # cap to 60k chars for safety
    return texts

def _is_string_like(schema_node: dict) -> bool:
    if not isinstance(schema_node, dict):
        return False
    t = schema_node.get("type")
    if t == "string":
        return True
    if isinstance(t, list) and "string" in t:
        return True
    # allow unions
    for k in ("anyOf", "oneOf", "allOf"):
        if any(_is_string_like(x) for x in schema_node.get(k, []) if isinstance(x, dict)):
            return True
    return False

async def _mcp_enrich_async(question: str, client: MultiServerMCPClient, llm=None) -> list[dict]:
    """
    Query multiple MCP servers in configured order.
    Strategy:
      - 'First hit': stop at the first server that yields text.
      - 'Merge across servers': accumulate texts from all servers.
    """
    results = []
    servers = st.session_state.get("mcp_servers") or []
    if not servers:
        return results

    merge_mode = (st.session_state.get("mcp_strategy") == "Merge across servers")

    for s in servers:
        try:
            # Build connection config for this server
            connection = {
                "transport": "stdio",
                "command": s["command"],
                "args": s["args"]
            }
            # Load tools with connection - they'll create sessions on-the-fly
            tools = await load_mcp_tools(None, connection=connection)
            catalog = _serialize_tool_catalog(tools)

            available = {t.name for t in tools}
            is_notion_server = any(name.startswith("notion-") for name in available)

            if is_notion_server:
                # Notion should search your workspace, not fetch arbitrary web URLs
                server_question = _strip_urls(question) or question
                server_urls = []  # do NOT feed web URLs to Notion planner
                if merge_mode:
                    if len(server_question.split()) <= 2:  # e.g., "Summarize", "Explain"
                        hint = _keywords_from_urls(_extract_urls(question))
                        if hint:
                            server_question = (server_question + " " + hint).strip()
            else:
                server_question = question
                server_urls = _extract_urls(question)
            plan = _llm_plan_tools(server_question, catalog, llm, server_urls)
            def _norm(x): return (x or "").strip().lower()
            by_norm = { _norm(name): name for name in available }
            plan_filtered = []
            for step in plan:
                if isinstance(step, dict) and isinstance(step.get("args", {}), dict):
                    n = _norm(step.get("tool"))
                    if n in by_norm:
                        plan_filtered.append({"tool": by_norm[n], "args": step["args"]})

            if not server_urls:
                plan_filtered = [
                    st for st in plan_filtered
                    if not (st.get("tool", "").startswith("browser_"))
                ]
            is_playwright_server = any(name.startswith("browser_") for name in available)
            if is_playwright_server:
                has_nav = any(st.get("tool") == "browser_navigate" for st in plan_filtered)
                has_text_fetch = any(st.get("tool") in {"browser_evaluate", "browser_snapshot"} for st in plan_filtered)
                if has_nav and not has_text_fetch:
                    # document.body.innerText is the most robust quick grab
                    plan_filtered.append({
                        "tool": "browser_evaluate",
                        "args": {"expression": "document.body.innerText"}
                    })
            # ---- ensure Notion plans fetch content after search ----
            is_notion_server = any(name.startswith("notion-") for name in available)

            if is_notion_server:
                import re as _re

                def _bad_fetch(st):
                    if st.get("tool") != "notion-fetch":
                        return False
                    vid = (st.get("args", {}) or {}).get("id", "")
                    if not isinstance(vid, str) or not vid:
                        return True
                    # Accept Notion URLs or UUID-like ids
                    if "notion.so" in vid:
                        return False
                    if _re.fullmatch(r"[0-9a-fA-F\-]{32,36}", vid):
                        return False
                    return True

                needs_search = (
                    not plan_filtered
                    or any(_bad_fetch(st) for st in plan_filtered)
                    or not any(st.get("tool") == "notion-search" for st in plan_filtered)
                )

                if needs_search:
                    plan_filtered = [{
                        "tool": "notion-search",
                        "args": {"query": server_question, "query_type": "internal"}
                    }]
            texts = []
            if plan_filtered:
                try:
                    texts = await _execute_mcp_plan(connection, plan_filtered)
                    server_chars = sum(len(t) for t in (texts or []))
                    logger.info(f"[MCP:{s['label']}] plan_used={plan_filtered} chars={server_chars}")
                except Exception:
                    texts = []
            st.session_state["mcp_debug"].appendleft({
                "server_label": s["label"],
                "urls": _extract_urls(question),
                "tool_names": sorted(list(available)),
                "plan": plan,
                "plan_used": plan_filtered,
                "ok_text_len": sum(len(t) for t in texts) if texts else 0,
            })
            if texts:
                joined = "\n\n".join(texts)[:60000]
                is_browser_server = any(name.startswith("browser_") for name in available)
                has_url_in_query = bool(_extract_urls(question))
                priority_score = -1.0 if (is_browser_server and has_url_in_query) else 0.0

                results.append({
                    "text": joined,
                    "source": f"MCP:{s['label']}",   # used as a "source" key later
                    "page": None,
                    "pdf_index": None,
                    "score": priority_score
                })
                if not merge_mode:
                    # First-hit strategy: stop at first server that produced text
                    break
        except Exception:
            # swallow individual server failures and try next
            continue

    return results

def mcp_enrich(question: str, llm=None) -> list[dict]:
    client: MultiServerMCPClient | None = st.session_state.get("mcp_client")
    if not client:
        return []
    try:
        return _run_async(_mcp_enrich_async(question, client, llm)) or []
    except Exception:
        return []
# ---------------- Agentic RAG Controller ----------------
AGENT_MAX_STEPS = 1  # Reduced from 3 to save API quota (set to 2-3 for better quality if quota allows)


def _handle_followup_question(question: str, previous_answer: str, llm, chat_history: List[dict]) -> str:
    """Handle follow-up questions that reference the previous answer."""
    from langchain_core.messages import SystemMessage, HumanMessage

    # Build a focused prompt for follow-up questions
    system_prompt = """You are a helpful assistant. The user is asking you to modify or work with your previous response.

IMPORTANT RULES:
1. Work ONLY with the "Previous Answer" content provided below.
2. Do NOT introduce new topics or information not in the previous answer.
3. Follow the user's instruction exactly (summarize, shorten, expand, rephrase, etc.).
4. When shortening/reducing: Keep ALL subtopics but make each one more concise.
5. Maintain the same structure and cover the same topics as the original.
6. Give EQUAL attention to ALL parts - beginning, middle, AND end of the content."""

    # Format recent chat history for context
    history_block = format_chat_history(chat_history) if chat_history else ""

    human_content = f"""{history_block}
Previous Answer (THIS is what you must work with):
---
{previous_answer}
---

User's instruction: {question}

Respond by following the user's instruction applied to the Previous Answer above. Cover ALL topics from the previous answer."""

    msgs = [
        SystemMessage(content=system_prompt),
        HumanMessage(content=human_content)
    ]

    try:
        res = llm.invoke(msgs)
        txt = getattr(res, "content", None) or (str(res) if res else "")
        return txt.strip() if txt and txt.strip() else "I couldn't process that request."
    except Exception as e:
        return f"⚠️ Error: {e}"


def process_question(question: str, vector_db: Optional[FAISS], llm, chat_history: List[dict]) -> str:
    # --- Check for follow-up questions about previous answer ---
    if is_followup_about_previous(question) and chat_history:
        # Get the last assistant response from chat history
        last_assistant_msg = None
        for msg in reversed(chat_history):
            if msg.get("role") == "assistant":
                last_assistant_msg = msg.get("content", "")
                break

        if last_assistant_msg:
            # Use the previous answer as the content to work with
            return _handle_followup_question(question, last_assistant_msg, llm, chat_history)

    # --- Determine source routing based on query ---
    # Priority: 1) "from notion" → Notion MCP only
    #           2) URL in query → Playwright MCP only
    #           3) Default → PDFs only

    query_lower = question.lower()
    query_has_urls = bool(_extract_urls(question))
    wants_notion = any(phrase in query_lower for phrase in ["from notion", "in notion", "notion notebook", "my notion", "notion notes"])

    mcp_enabled = st.session_state.get("use_mcp") and st.session_state.get("mcp_client")

    pre_passages = []
    passages = []
    source_info = {"documents": 0, "mcp": 0, "doc_sources": set()}
    mode = "default"
    compare_items = None

    if wants_notion and mcp_enabled:
        # Route 1: Notion only
        logger.info("Query mentions Notion - using Notion MCP only")
        # Detect mode for MCP queries
        if is_list_query(question):
            mode = "list"
        elif is_explain_query(question):
            mode = "explain"
        try:
            pre_passages = mcp_enrich(question, llm)
            if pre_passages:
                logger.info(f"Notion MCP returned {len(pre_passages)} passages with {sum(len(p.get('text', '')) for p in pre_passages)} chars")
                passages = pre_passages
                source_info["mcp"] = len(pre_passages)
            else:
                return "I couldn't find relevant information in your Notion workspace. Try rephrasing your question."
        except Exception as e:
            logger.error(f"Notion MCP failed: {e}")
            return f"Failed to search Notion: {e}"

    elif query_has_urls and mcp_enabled:
        # Route 2: URL detected - use Playwright MCP only
        logger.info("URL detected in query - using Playwright MCP only")
        # Detect mode for MCP queries
        if is_list_query(question):
            mode = "list"
        elif is_explain_query(question):
            mode = "explain"
        try:
            pre_passages = mcp_enrich(question, llm)
            if pre_passages:
                logger.info(f"Playwright MCP returned {len(pre_passages)} passages with {sum(len(p.get('text', '')) for p in pre_passages)} chars")
                passages = pre_passages
                source_info["mcp"] = len(pre_passages)
            else:
                return "I couldn't fetch readable text from that URL (site may block headless browsers or require login). Try a different link."
        except Exception as e:
            logger.error(f"Playwright MCP failed: {e}")
            return f"Failed to fetch URL: {e}"

    else:
        # Route 3: Default - search PDFs only
        logger.info("Default routing - searching PDFs only")
        if vector_db is None:
            return "🤔 No documents uploaded for this chat. Upload a PDF or ask about a URL/Notion."

        # --- Detect mode & initial retrieval from PDFs
        if is_compare_query(question):
            mode = "compare"
            passages = get_relevant_chunks(vector_db, question, k=20, max_chars=40000)
            compare_items = extract_compare_items(question)
        elif is_list_query(question):
            mode = "list"
            passages = get_relevant_chunks(vector_db, question, k=15, max_chars=30000)
            compare_items = None
        elif is_explain_query(question):
            mode = "explain"
            passages = get_relevant_chunks(vector_db, question, k=25, max_chars=50000)
            compare_items = None
        elif is_examples_query(question):
            mode = "examples"
            passages = get_relevant_chunks(vector_db, question, k=22, max_chars=45000)
            compare_items = None
        elif is_types_query(question):
            mode = "types"
            passages = expand_context_for_types(question, vector_db, llm, base_k=18, base_max_chars=45000)
            compare_items = None
        else:
            mode = "default"
            passages = get_relevant_chunks(vector_db, question, k=20, max_chars=40000)
            compare_items = None

        if passages:
            doc_char_count = sum(len(p.get("text", "")) for p in passages)
            source_info["documents"] = len(passages)
            source_info["doc_sources"] = set(p.get("source", "Unknown") for p in passages)
            logger.info(f"Retrieved {len(passages)} passages from documents ({doc_char_count} chars)")
        else:
            return "I couldn't find relevant information in the uploaded PDFs."

    # Log source summary
    if source_info["documents"] > 0:
        logger.info(f"Sources used: {source_info['documents']} document passages from {source_info['doc_sources']}")
    if source_info["mcp"] > 0:
        logger.info(f"MCP passages used: {source_info['mcp']}")
    short_mode = False
    answer = ""
    for step in range(AGENT_MAX_STEPS):
        context_block = make_context_block(passages)
        msgs, _limits = build_messages_agentic(question, context_block, mode, short_mode, compare_items, chat_history)
        try:
            res = llm.invoke(msgs)
            txt = getattr(res, "content", None) or (str(res) if res else "")
            answer = txt.strip() if txt and txt.strip() else ""
        except Exception:
            flat = msgs[0].content + "\n\n" + msgs[1].content
            try:
                res = llm.invoke(flat); txt = getattr(res, "content", None) or (str(res) if res else "")
                answer = txt.strip() if txt and txt.strip() else ""
            except Exception as e:
                return f"⚠️ Error: {e}"

        # --- Quick truncation guard
        if looks_truncated(answer) and (step==0) and not short_mode:
            short_mode = False
            # continue

        # --- Check: coverage & grounding (DISABLED to save API quota)
        # To re-enable: set ENABLE_COVERAGE_CHECK = True
        ENABLE_COVERAGE_CHECK = False
        if ENABLE_COVERAGE_CHECK:
            check = coverage_check(question, context_block, answer, mode, llm)
            need_more = check.get("need_more_retrieval_terms", []) or []
            answered_all = bool(check.get("answered_all", False))
        else:
            # Skip coverage check - return first answer directly
            return (answer if answer else "I couldn't produce an answer.")

        # if OK or we are already short, break
        if answered_all or not need_more:
            return (answer if answer else "I couldn't produce an answer.")

        # --- Fix: expand retrieval using validator hints
        added = []
        for term in need_more[:4]:
            try:
                hits = vector_db.similarity_search_with_score(term, k=2)
            except Exception:
                hits = []
            for doc, score in hits:
                text = (doc.page_content or "").strip()
                if not text:
                    continue
                added.append({
                    "text": text,
                    "source": doc.metadata.get("source", "PDF"),
                    "page": doc.metadata.get("page"),
                    "pdf_index": doc.metadata.get("pdf_index"),
                    "score": score,
                })
        # Also consult MCP again (post-validator) if enabled
        if st.session_state.get("use_mcp") and st.session_state.get("mcp_client"):
            try:
                # Try enriching using the suggested retrieval terms (join to a single query).
                mcp_snippets = mcp_enrich(" ".join(need_more) or question,llm)
                added.extend(mcp_snippets)
            except Exception:
                pass
        # Merge, dedupe, and try again
        passages = merge_trim_cap(dedupe_passages(passages + added), max_chars=16000, per_pdf_cap=6)
        # If we already ran short_mode once, keep it on
        if looks_truncated(answer):
            short_mode = True
    # Final fallback (very rare)
    if not answer:
        return "I couldn’t produce an answer."
    return answer 

def extract_all_pages_as_images(file_uploads: List[Any]) -> List[Any]:
    """Extract page images from PDFs and text previews from other file types."""
    doc_pages = []
    for file_upload in file_uploads:
        file_ext = file_upload.name.lower().split('.')[-1]

        if file_ext == 'pdf':
            # Handle PDF files - extract page images
            try:
                with pdfplumber.open(file_upload) as pdf:
                    for i, page in enumerate(pdf.pages):
                        try:
                            doc_pages.append({
                                "image": page.to_image().original,
                                "source": file_upload.name,
                                "page": i + 1,
                                "type": "image"
                            })
                        except Exception:
                            continue
            except Exception:
                pass

        elif file_ext in ['docx', 'doc']:
            # Handle Word documents - show text preview
            try:
                temp_dir = tempfile.mkdtemp()
                path = os.path.join(temp_dir, file_upload.name)
                with open(path, "wb") as f:
                    f.write(file_upload.getvalue())
                doc = DocxDocument(path)
                preview_text = "\n".join([p.text for p in doc.paragraphs[:20] if p.text.strip()])
                if len(preview_text) > 1000:
                    preview_text = preview_text[:1000] + "..."
                doc_pages.append({
                    "text": preview_text,
                    "source": file_upload.name,
                    "page": "Preview",
                    "type": "text"
                })
                shutil.rmtree(temp_dir)
            except Exception:
                pass

        elif file_ext == 'txt':
            # Handle text files - show text preview
            try:
                content = file_upload.getvalue().decode('utf-8', errors='ignore')
                preview_text = content[:1000] + "..." if len(content) > 1000 else content
                doc_pages.append({
                    "text": preview_text,
                    "source": file_upload.name,
                    "page": "Preview",
                    "type": "text"
                })
            except Exception:
                pass

    return doc_pages


def coverage_check(question: str, context_block: str, draft: str, mode: str, llm) -> dict:
    """
    Ask LLM to validate: Did we answer all parts? Are citations grounded?
    Return JSON with: answered_all(bool), missing_points[list[str]], need_more_retrieval_terms[list[str]]
    """
    prompt = f"""
You are a strict validator. Read the USER QUESTION, CONTEXT PASSAGES, and a DRAFT ANSWER.
- Verify the draft only uses information supported by the CONTEXT .
- Check whether ALL sub-questions are answered.
- If missing or weak, propose up to 5 retrieval terms (keywords, entities, headings) to search again.
Respond ONLY as compact JSON with keys:
  "answered_all": true/false,
  "missing_points": [strings],
  "need_more_retrieval_terms": [strings]
USER QUESTION:
{question}
CONTEXT PASSAGES:
{context_block}
DRAFT ANSWER:
{draft}
"""
    try:
        res = llm.invoke(prompt)
        txt = getattr(res, "content", "") or str(res)
    except Exception:
        return {"answered_all": True, "missing_points": [], "need_more_retrieval_terms": []}

    try:
        data = _safe_json_list(txt)  # if the model returned a top-level array erroneously
        if isinstance(data, list):
            return {"answered_all": False, "missing_points": data[:3], "need_more_retrieval_terms": data[:5]}
        import json as _json
        obj = _json.loads(txt)
        return {
            "answered_all": bool(obj.get("answered_all", False)),
            "missing_points": obj.get("missing_points", [])[:5],
            "need_more_retrieval_terms": obj.get("need_more_retrieval_terms", [])[:5],
        }
    except Exception:
        return {"answered_all": True, "missing_points": [], "need_more_retrieval_terms": []}


def build_messages_agentic(question, context_block, mode, short_mode, compare_items=None, chat_history=None):
    limits = estimate_limits(st.session_state.get("selected_model", ""))
    return build_messages(
        question, context_block, mode=mode,
        word_limit=limits["word_limit"],
        compare_rows=limits["compare_rows"],
        short_mode=short_mode,
        compare_items=compare_items,
        chat_history=chat_history,
    ), limits

# ----------------- Diagram Bot -----------------
class DiagramAnalysis(BaseModel):
    """Structured output for diagram analysis"""
    title: str
    main_components: List[str]
    relationships: List[str]
    key_insights: List[str]
    answer: str


def analyze_diagram(image_bytes: bytes, query: str, model_name: str = None) -> dict:
    """Analyze diagram using Gemini Vision"""
    api_key = os.environ.get("GOOGLE_API_KEY")
    if not api_key:
        raise ValueError("GOOGLE_API_KEY not set")

    genai_legacy.configure(api_key=api_key)

    # Use the provided model or default to a vision-capable model
    if not model_name or "gemini" not in model_name.lower():
        model_name = "gemini-2.5-flash"

    model = genai_legacy.GenerativeModel(model_name)

    system_prompt = """You are an expert diagram and image analyzer.
    Analyze the image and provide a structured response in the following JSON format:
    {
        "title": "Brief title describing what this diagram/image shows",
        "main_components": ["component1", "component2", ...],
        "relationships": ["relationship1", "relationship2", ...],
        "key_insights": ["insight1", "insight2", ...],
        "answer": "Direct answer to the user's question"
    }
    Focus on clarity, accuracy, and educational value.
    IMPORTANT: Return ONLY valid JSON, no other text."""

    # Create image part from bytes
    image_part = {
        "mime_type": "image/jpeg",
        "data": image_bytes
    }

    response = model.generate_content(
        [
            system_prompt,
            image_part,
            f"Query: {query}\n\nAnalyze this image and answer the query. Return JSON only."
        ]
    )

    # Parse JSON response
    import json
    response_text = response.text.strip()
    # Remove markdown code blocks if present
    if response_text.startswith("```json"):
        response_text = response_text[7:]
    if response_text.startswith("```"):
        response_text = response_text[3:]
    if response_text.endswith("```"):
        response_text = response_text[:-3]

    return json.loads(response_text.strip())


def show_diagram_section():
    """Show diagram analysis section with chat history"""

    # Initialize diagram chat state
    if "diagram_chats" not in st.session_state:
        st.session_state["diagram_chats"] = {}
    if "active_diagram_chat" not in st.session_state:
        st.session_state["active_diagram_chat"] = None

    # Sync diagram chats from MongoDB on startup
    sync_diagram_chats_to_session()

    # Main content area
    st.header("🖼️ Diagram Analysis Bot")
    st.info("Upload an image and ask questions about it. Works with diagrams, charts, flowcharts, screenshots, and any visual content.")

    # Get active diagram chat
    active = st.session_state.get("active_diagram_chat")

    if active is None:
        st.warning("Start a new diagram chat from the sidebar or select an existing one.")
        st.markdown("""
        ### How to use:
        1. **Create** a new diagram chat from the sidebar
        2. **Upload** an image (diagram, chart, flowchart, screenshot, etc.)
        3. **Ask** questions about the image
        4. **Get** structured analysis with components, relationships, and insights

        ### Supported formats:
        - JPG, JPEG, PNG, WebP, GIF
        """)
        return

    # Model selection for diagram bot (Gemini models only - vision capable)
    diagram_models = [
        "gemini-2.5-pro",
        "gemini-2.5-flash",
        "gemini-2.5-flash-lite",
        "gemini-2.0-flash-001",
    ]
    if "diagram_selected_model" not in st.session_state:
        st.session_state["diagram_selected_model"] = diagram_models[0]

    selected_diagram_model = st.selectbox(
        "Choose model ↓",
        diagram_models,
        index=diagram_models.index(st.session_state["diagram_selected_model"]) if st.session_state["diagram_selected_model"] in diagram_models else 0,
        key=f"diagram_model_select_{active}"
    )
    st.session_state["diagram_selected_model"] = selected_diagram_model

    # Two-column layout: left for image upload/preview, right for chat
    col1, col2 = st.columns([1, 1.5])

    with col1:
        st.subheader("📷 Image")

        # Image upload
        uploaded_image = st.file_uploader(
            "Upload an image",
            type=['jpg', 'jpeg', 'png', 'webp', 'gif'],
            help="Upload a diagram, chart, or any image you want to analyze",
            key=f"diagram_uploader_{active}"
        )

        # Store uploaded image in session state for the active chat
        if uploaded_image:
            # Store image bytes for persistence within session
            st.session_state["diagram_chats"][active]["current_image"] = uploaded_image
            st.session_state["diagram_chats"][active]["current_image_name"] = uploaded_image.name

        # Display current image
        current_image = st.session_state["diagram_chats"][active].get("current_image")
        if current_image:
            st.image(current_image, caption=st.session_state["diagram_chats"][active].get("current_image_name", "Uploaded Image"), use_container_width=True)

            if st.button("🗑️ Clear Image", key=f"clear_img_{active}"):
                st.session_state["diagram_chats"][active]["current_image"] = None
                st.session_state["diagram_chats"][active]["current_image_name"] = None
                st.rerun()
        else:
            st.markdown("*No image uploaded yet*")

    with col2:
        st.subheader("💬 Chat")

        # Display chat history
        messages = st.session_state["diagram_chats"][active].get("messages", [])
        message_container = st.container()

        for message in messages:
            avatar = "🤖" if message["role"] == "assistant" else "😎"
            with message_container.chat_message(message["role"], avatar=avatar):
                st.markdown(message["content"])

        # Chat input
        query = st.chat_input("Ask about the image...", key=f"diagram_chat_input_{active}")

        if query:
            current_image = st.session_state["diagram_chats"][active].get("current_image")

            if not current_image:
                st.error("Please upload an image first")
                return

            # Add user message to chat
            msg_user = {"role": "user", "content": query, "ts": datetime.now().isoformat()}
            st.session_state["diagram_chats"][active]["messages"].append(msg_user)

            with message_container.chat_message("user", avatar="😎"):
                st.markdown(query)

            with message_container.chat_message("assistant", avatar="🤖"):
                with st.spinner("🔬 Analyzing image..."):
                    try:
                        # Open and process image
                        img = Image.open(current_image)

                        # Convert RGBA to RGB if necessary
                        if img.mode == 'RGBA':
                            background = Image.new('RGB', img.size, (255, 255, 255))
                            background.paste(img, mask=img.split()[3])
                            img = background
                        elif img.mode != 'RGB':
                            img = img.convert('RGB')

                        # Resize if too large (max 1024px on longest side)
                        max_size = 1024
                        if max(img.size) > max_size:
                            ratio = max_size / max(img.size)
                            new_size = tuple(int(dim * ratio) for dim in img.size)
                            img = img.resize(new_size, Image.Resampling.LANCZOS)

                        # Convert to bytes
                        img_byte_arr = io.BytesIO()
                        img.save(img_byte_arr, format='JPEG', quality=85)
                        img_bytes = img_byte_arr.getvalue()

                        # Analyze with Gemini
                        analysis = analyze_diagram(img_bytes, query, st.session_state.get("diagram_selected_model"))

                        # Build response message
                        response_parts = []
                        response_parts.append(f"**Title:** {analysis.get('title', 'N/A')}")

                        if analysis.get('main_components'):
                            response_parts.append("\n**🔧 Main Components:**")
                            for component in analysis.get('main_components', []):
                                response_parts.append(f"• {component}")

                        if analysis.get('relationships'):
                            response_parts.append("\n**🔗 Relationships:**")
                            for relationship in analysis.get('relationships', []):
                                response_parts.append(f"• {relationship}")

                        if analysis.get('key_insights'):
                            response_parts.append("\n**💡 Key Insights:**")
                            for insight in analysis.get('key_insights', []):
                                response_parts.append(f"• {insight}")

                        response_parts.append(f"\n**💬 Answer:** {analysis.get('answer', 'No answer available')}")

                        response = "\n".join(response_parts)
                        st.markdown(response)

                        # Add assistant message to chat
                        msg_assistant = {"role": "assistant", "content": response, "ts": datetime.now().isoformat()}
                        st.session_state["diagram_chats"][active]["messages"].append(msg_assistant)

                        # Save to MongoDB
                        if is_mongodb_enabled():
                            save_chat_to_mongodb(active, st.session_state["diagram_chats"][active], chat_type="diagram")

                    except Exception as e:
                        error_msg = f"Analysis failed: {e}"
                        st.error(error_msg)
                        import traceback
                        with st.expander("Error details"):
                            st.code(traceback.format_exc())

                        # Add error as assistant message
                        msg_assistant = {"role": "assistant", "content": error_msg, "ts": datetime.now().isoformat()}
                        st.session_state["diagram_chats"][active]["messages"].append(msg_assistant)

            # Rename chat if default
            if active.startswith("Diagram - "):
                first_msg = query.strip()
                short = (first_msg[:30] + "...") if len(first_msg) > 30 else first_msg
                new_name = f"🖼️ {short}"
                st.session_state["diagram_chats"][new_name] = st.session_state["diagram_chats"].pop(active)
                st.session_state["active_diagram_chat"] = new_name
                # Update MongoDB: delete old, save new
                if is_mongodb_enabled():
                    delete_chat_from_mongodb(active)
                    save_chat_to_mongodb(new_name, st.session_state["diagram_chats"][new_name], chat_type="diagram")


# ----------------- Main App -----------------
def main() -> None:
    st.markdown("# 📄 AI PDF Chat Assistant")
    st.markdown("#### Your intelligent assistant for document understanding.")

    if "chats" not in st.session_state:
        st.session_state["chats"] = {}
    if "active_chat" not in st.session_state:
        st.session_state["active_chat"] = None
    if "diagram_chats" not in st.session_state:
        st.session_state["diagram_chats"] = {}
    if "active_diagram_chat" not in st.session_state:
        st.session_state["active_diagram_chat"] = None
    if "selected_model" not in st.session_state:
        st.session_state["selected_model"] = None
    if "llm" not in st.session_state:
        st.session_state["llm"] = None

    # Initialize audio state
    AudioStateManager.init_state(st.session_state)

    # Sync chats from MongoDB on startup
    sync_chats_to_session()
    sync_diagram_chats_to_session()

    # Auto-create a default chat if none exists so chat interface is immediately visible
    if not st.session_state["chats"] and st.session_state["active_chat"] is None:
        default_chat_id = "Chat - " + datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        st.session_state["chats"][default_chat_id] = {"messages": [], "vector_db": None, "file_uploads": [], "pdf_pages": []}
        st.session_state["active_chat"] = default_chat_id
        if is_mongodb_enabled():
            save_chat_to_mongodb(default_chat_id, st.session_state["chats"][default_chat_id])

    # ---------------- Sidebar ----------------
    # Navigation mode selector
    st.sidebar.markdown("---")
    st.sidebar.subheader("🧭 Navigation")
    app_mode = st.sidebar.radio(
        "Choose Mode:",
        ["💬 Document Chat", "🖼️ Diagram Bot"],
        index=0 if st.session_state.get("app_mode", "chat") == "chat" else 1,
        key="app_mode_radio",
        horizontal=True
    )
    st.session_state["app_mode"] = "chat" if app_mode == "💬 Document Chat" else "diagram"
    st.sidebar.markdown("---")

    # Show different chat list based on mode
    if st.session_state["app_mode"] == "diagram":
        # Diagram Bot chat history
        st.sidebar.subheader("🖼️ Diagram Chats")
        if st.sidebar.button("➕ New Diagram Chat"):
            chat_id = "Diagram - " + datetime.now().strftime("%Y-%m-%d %H:%M:%S")
            st.session_state["diagram_chats"][chat_id] = {"messages": [], "current_image": None, "current_image_name": None}
            st.session_state["active_diagram_chat"] = chat_id
            # Save new chat to MongoDB
            if is_mongodb_enabled():
                save_chat_to_mongodb(chat_id, st.session_state["diagram_chats"][chat_id], chat_type="diagram")

        for chat_id in list(st.session_state["diagram_chats"].keys())[::-1]:
            col_a, col_b = st.sidebar.columns([8, 1])
            if col_a.button(chat_id, key=f"open_diagram_{chat_id}") and chat_id in st.session_state["diagram_chats"]:
                st.session_state["active_diagram_chat"] = chat_id
            if col_b.button("🗑️", key=f"del_diagram_{chat_id}") and chat_id in st.session_state["diagram_chats"]:
                st.session_state["diagram_chats"].pop(chat_id, None)
                # Delete from MongoDB
                if is_mongodb_enabled():
                    delete_chat_from_mongodb(chat_id)
                if st.session_state.get("active_diagram_chat") == chat_id:
                    st.session_state["active_diagram_chat"] = None
                break

        # Show diagram section and return early
        show_diagram_section()
        return
    else:
        # PDF Chat history
        st.sidebar.subheader("💬 Chats")
        if st.sidebar.button("➕ New Chat"):
            chat_id = "Chat - " + datetime.now().strftime("%Y-%m-%d %H:%M:%S")
            st.session_state["chats"][chat_id] = {"messages": [], "vector_db": None, "file_uploads": [], "pdf_pages": []}
            st.session_state["active_chat"] = chat_id
            # Save new chat to MongoDB
            if is_mongodb_enabled():
                save_chat_to_mongodb(chat_id, st.session_state["chats"][chat_id])

        for chat_id in list(st.session_state["chats"].keys())[::-1]:
            col_a, col_b = st.sidebar.columns([8, 1])
            if col_a.button(chat_id, key=f"open_{chat_id}") and chat_id in st.session_state["chats"]:
                st.session_state["active_chat"] = chat_id
            if col_b.button("🗑️", key=f"del_{chat_id}") and chat_id in st.session_state["chats"]:
                st.session_state["chats"].pop(chat_id, None)
                # Delete from MongoDB
                if is_mongodb_enabled():
                    delete_chat_from_mongodb(chat_id)
                if st.session_state.get("active_chat") == chat_id:
                    st.session_state["active_chat"] = None
                break

    # PDF Chat mode - show two-column layout
    col1, col2 = st.columns([1.5, 2])

    # ---------------- Left Column ----------------
    with col1:
        st.subheader("📂 Documents & Collections")
        active = st.session_state.get("active_chat")
        if active is None:
            st.info("Start a new chat (sidebar) or select an existing chat.")
        else:
            st.markdown(f"*Active chat:* {active}")

        file_uploads = st.file_uploader(
            f"Upload documents (max {MAX_PDFS})",
            type=["pdf", "docx", "doc", "txt"],
            accept_multiple_files=True,
            key=f"uploader_{active}",
            help="Supported formats: PDF, Word (.docx, .doc), Text (.txt)"
        )

        if file_uploads and active:
            existing_uploads = st.session_state["chats"][active].get("file_uploads", [])
            new_uploads = [f for f in file_uploads if f.name not in [e.name for e in existing_uploads]]
            all_uploads = existing_uploads + new_uploads
            if len(all_uploads) > MAX_PDFS:
                st.warning(f"Max {MAX_PDFS} documents allowed. Extras ignored.")
                all_uploads = all_uploads[:MAX_PDFS]

            st.session_state["chats"][active]["file_uploads"] = all_uploads
            with st.spinner("Processing all documents..."):
                try:
                    vector_db = create_vector_db(all_uploads)
                    st.session_state["chats"][active]["vector_db"] = vector_db
                    st.session_state["chats"][active]["pdf_pages"] = extract_all_pages_as_images(all_uploads)
                    # Show detailed processing info
                    num_chunks = len(vector_db.index_to_docstore_id)
                    doc_names = [f.name for f in all_uploads]
                    st.success(f"✅ Processed {len(all_uploads)} document(s): {', '.join(doc_names)}")
                    st.info(f"📊 Created {num_chunks} searchable chunks. Documents are ready for questions.")
                except Exception as e:
                    st.error(f"Error processing documents: {e}")
                    logger.error(f"Document processing failed: {e}", exc_info=True)

        if active and st.session_state["chats"][active].get("pdf_pages"):
            with st.expander("📑 View Documents"):
                zoom = st.slider("Zoom", 100, 1000, 700, 50, key=f"zoom_{active}")
                for page_info in st.session_state["chats"][active]["pdf_pages"]:
                    if page_info.get("type") == "image":
                        # PDF page image
                        st.image(page_info["image"], width=zoom)
                        st.caption(f'{page_info["source"]} - Page {page_info["page"]}')
                    else:
                        # Text preview for DOCX/TXT
                        st.markdown(f"**{page_info['source']}** - {page_info['page']}")
                        st.text_area(
                            label="",
                            value=page_info.get("text", ""),
                            height=200,
                            disabled=True,
                            key=f"preview_{page_info['source']}_{active}"
                        )

        if active and st.button("⚠️ Clear documents for this chat"):
            st.session_state["chats"][active]["vector_db"] = None
            st.session_state["chats"][active]["file_uploads"] = []
            st.session_state["chats"][active]["pdf_pages"] = []
            st.success("Cleared.")

    # ---------------- Right Column ----------------
    with col2:
        st.sidebar.markdown("---")
        st.sidebar.subheader("🧠 Model")

        available_models = [
            "gemini-2.5-pro",
            "gemini-2.5-flash",
            "gemini-2.5-flash-lite",
            "gemini-2.0-flash-001",
            "HuggingFaceH4/zephyr-7b-beta",
            "google/gemma-7b",
            "mistralai/Mistral-7B-Instruct-v0.3"
        ]
        selected_model = st.sidebar.selectbox("Choose model ↓", available_models, index=0)

        if ("llm" not in st.session_state) or (st.session_state.get("selected_model") != selected_model):
            with st.spinner(f"Loading {selected_model}..."):
                try:
                    if "gemini" in selected_model.lower():
                        st.session_state["llm"] = get_gemini_llm(selected_model)
                    else:
                        st.session_state["llm"] = get_hf_pipeline(selected_model)
                    st.session_state["selected_model"] = selected_model
                    st.success(f"{selected_model} loaded.")
                except Exception as e:
                    st.error(f"Failed: {e}")

        # --- Voice Settings ---
        st.sidebar.markdown("---")
        st.sidebar.subheader("🎙️ Voice Settings")

        st.session_state["audio_tts_enabled"] = st.sidebar.toggle(
            "Enable Text-to-Speech",
            value=st.session_state.get("audio_tts_enabled", False),
            help="Convert assistant responses to speech"
        )

        if st.session_state["audio_tts_enabled"]:
            st.session_state["audio_tts_autoplay"] = st.sidebar.checkbox(
                "Auto-play responses",
                value=st.session_state.get("audio_tts_autoplay", False),
                help="Automatically play audio for new responses"
            )

            tts_language = st.sidebar.selectbox(
                "TTS Language",
                options=list(GoogleTTS.LANGUAGES.keys()),
                format_func=lambda x: GoogleTTS.LANGUAGES[x],
                index=list(GoogleTTS.LANGUAGES.keys()).index(
                    st.session_state.get("audio_tts_language", "en")
                ),
                help="Language for text-to-speech output"
            )
            st.session_state["audio_tts_language"] = tts_language

        whisper_model = st.sidebar.selectbox(
            "Whisper Model (STT)",
            options=["tiny", "base", "small", "medium"],
            index=["tiny", "base", "small", "medium"].index(
                st.session_state.get("audio_stt_model", "base")
            ),
            help="Larger models are more accurate but slower"
        )
        st.session_state["audio_stt_model"] = whisper_model

        # --- MCP controls (UI) ---
        # --- MCP controls (UI) ---
        st.sidebar.subheader("🧩 MCP (Model Context Protocol)")

        use_mcp = st.sidebar.toggle(
            "Enable MCP tools",
            value=False,
            help="When ON, every query uses the configured MCP server(s) to enrich context."
        )

        mcp_servers_text = st.sidebar.text_area(
            "MCP servers (one per line: label|command|comma-separated-args)",
            value="",
            height=120,
            help="Example:\nplaywright|npx|-y,@executeautomation/playwright-mcp-server,--stdio\n# ddg|npx|duckduckgo-mcp-server,--stdio"
        )

        # (Re)create client when any setting flips
        client_needs_init = (
            ("mcp_client" not in st.session_state) or
            (st.session_state.get("use_mcp") != use_mcp) or
            (st.session_state.get("mcp_servers_text") != mcp_servers_text)
        )

        if client_needs_init:
            st.session_state["mcp_client"] = None
            st.session_state["mcp_servers"] = []

            if use_mcp:
                try:
                    servers = _parse_mcp_lines(mcp_servers_text)
                    logger.info(f"MCP: Parsed {len(servers)} servers from config")
                    for srv in servers:
                        logger.info(f"MCP: Server '{srv['label']}': cmd={srv['command']}, args={srv['args']}")
                    if not servers:
                        st.sidebar.warning("No valid MCP server lines parsed.")
                    else:
                        cfg = {
                            s["key"]: {
                                "transport": "stdio",
                                "command": s["command"],
                                "args": s["args"]
                            }
                            for s in servers
                        }
                        st.session_state["mcp_client"] = MultiServerMCPClient(cfg)
                        st.session_state["mcp_servers"] = servers

                        # Health check each server, list tools
                        st.sidebar.info(f"🔄 Connecting to {len(servers)} MCP server(s)...")

                        async def _health_all():
                            out = []
                            for s in servers:
                                try:
                                    # Use connection-based tool loading (creates session on-the-fly)
                                    conn = {
                                        "transport": "stdio",
                                        "command": s["command"],
                                        "args": s["args"]
                                    }
                                    logger.info(f"MCP: Connecting to {s['label']} with command={s['command']} args={s['args']}")
                                    tools = await load_mcp_tools(None, connection=conn)
                                    logger.info(f"MCP: {s['label']} returned {len(tools)} tools")
                                    out.append((s, [t.name for t in tools]))
                                except Exception as e:
                                    logger.error(f"MCP: {s['label']} failed: {e}")
                                    out.append((s, f"ERROR: {e}"))
                            return out

                        statuses = _run_async(_health_all())
                        for s, tools_or_err in statuses:
                            if isinstance(tools_or_err, list):
                                _set_sidebar_mcp_status(f"MCP '{s['label']}'", True, f"{len(tools_or_err)} tool(s)")
                                if tools_or_err:
                                    st.sidebar.caption("• " + s["label"] + " → tools: " + ", ".join(tools_or_err[:12]) + (" ..." if len(tools_or_err) > 12 else ""))
                                else:
                                    st.sidebar.warning(f"⚠️ {s['label']}: Connected but no tools found")
                            else:
                                _set_sidebar_mcp_status(f"MCP '{s['label']}'", False, str(tools_or_err))
                        st.sidebar.success("✅ MCP servers initialized.")
                except Exception as e:
                    st.sidebar.error(f"MCP init failed: {e}")
                    st.session_state["mcp_client"] = None
                    st.session_state["mcp_servers"] = []

            st.session_state["use_mcp"] = use_mcp
            st.session_state["mcp_servers_text"] = mcp_servers_text
            st.session_state["mcp_strategy"] = "First hit"  # Fixed strategy, no UI


        with st.sidebar.expander("Available MCP tools", expanded=False):
            if st.session_state.get("mcp_client") and st.session_state.get("use_mcp"):
                try:
                    async def _list_all():
                        rows = []
                        for s in st.session_state.get("mcp_servers", []):
                            # Use connection-based tool loading
                            conn = {
                                "transport": "stdio",
                                "command": s["command"],
                                "args": s["args"]
                            }
                            tools = await load_mcp_tools(None, connection=conn)
                            rows.append((s["label"], [ (t.name, getattr(t,"description","") or "") for t in tools ]))
                        return rows
                    rows = _run_async(_list_all())
                    for label, tools in rows:
                        st.write(f"**{label}**")
                        if tools:
                            for name, desc in tools:
                                st.write(f"- **{name}** — {desc}")
                        else:
                            st.caption("No tools reported.")
                except Exception as e:
                    st.error("Couldn't list tools for one or more servers:")
                    st.exception(e)
            else:
                st.caption("Enable MCP tools to see discovered tools.")

        st.subheader("💬 Chat")
        if st.session_state["active_chat"] is None:
            st.info("Open or create a chat from the sidebar.")
            return

        active = st.session_state["active_chat"]
        messages = st.session_state["chats"][active].get("messages", [])
        message_container = st.container()
        for message in messages:
            avatar = "🤖" if message["role"] == "assistant" else "😎"
            with message_container.chat_message(message["role"], avatar=avatar):
                st.markdown(message["content"])

                # Add TTS play button for assistant messages
                if message["role"] == "assistant" and st.session_state.get("audio_tts_enabled"):
                    msg_ts = message.get("ts", "")
                    play_key = f"play_{msg_ts}"

                    # Check for cached audio
                    cached_audio = AudioStateManager.get_cached_audio(st.session_state, msg_ts)

                    if st.button("🔊 Play", key=play_key):
                        try:
                            if cached_audio:
                                audio_bytes = cached_audio
                            else:
                                with st.spinner("Generating audio..."):
                                    audio_bytes = text_to_speech(
                                        message["content"],
                                        st.session_state.get("audio_tts_language", "en")
                                    )
                                    AudioStateManager.cache_audio(st.session_state, msg_ts, audio_bytes)

                            audio_b64 = base64.b64encode(audio_bytes).decode()
                            st.audio(audio_bytes, format="audio/mp3")
                        except Exception as e:
                            st.warning(f"Could not generate audio: {e}")

        # Voice input section - mic button above chat input
        mic_col1, mic_col2, mic_col3 = st.columns([1, 1, 4])

        with mic_col1:
            audio_bytes = audio_recorder(
                text="",
                recording_color="#e74c3c",
                neutral_color="#6c757d",
                icon_size="2x",
                key=f"audio_recorder_{active}"
            )

        with mic_col2:
            if audio_bytes:
                st.caption("🎤 Recording received")

        # Track processed audio to avoid reprocessing on reruns
        audio_hash = hash(audio_bytes) if audio_bytes else None
        last_audio_hash = st.session_state.get("last_audio_hash")

        transcribed_prompt = None
        if audio_bytes and audio_hash != last_audio_hash:
            st.session_state["last_audio_hash"] = audio_hash
            try:
                with st.spinner("Transcribing..."):
                    transcribed_text = transcribe_audio(
                        audio_bytes,
                        model_size=st.session_state.get("audio_stt_model", "base"),
                        language=None  # Auto-detect
                    )
                    if transcribed_text:
                        st.success(f"🎤 Transcribed: {transcribed_text}")
                        transcribed_prompt = transcribed_text
            except Exception as e:
                st.error(f"Transcription failed: {e}. Please type your question instead.")

        # Chat input (must be at root level, not in columns)
        prompt = st.chat_input("Ask about your documents...or paste a link to summarize…")

        # Use transcribed text if no typed prompt
        if transcribed_prompt and not prompt:
            prompt = transcribed_prompt

        if prompt:
            # Get chat history BEFORE adding current message to avoid confusion
            # when user asks about "previous question"
            chat_history = st.session_state["chats"][active]["messages"].copy()

            msg_user = {"role": "user", "content": prompt, "ts": datetime.now().isoformat()}
            st.session_state["chats"][active]["messages"].append(msg_user)
            with message_container.chat_message("user", avatar="😎"):
                st.markdown(prompt)

            with message_container.chat_message("assistant", avatar="🤖"):
                # Determine spinner message based on query type
                urls_in_prompt = _extract_urls(prompt or "")
                spinner_msg = "Thinking..."

                with st.spinner(spinner_msg):
                    vector_db = st.session_state["chats"][active].get("vector_db")
                    llm = st.session_state.get("llm")

                    try:
                        # 1) Split into tasks
                        tasks = split_prompt_into_tasks(prompt)
                        if len(tasks) > 1 and urls_in_prompt:
                            primary_url = urls_in_prompt[0]
                            tasks = [
                                t if _extract_urls(t) else f"{t}\n\n{primary_url}"
                                for t in tasks
                            ]

                        # 3) Run as before
                        if len(tasks) == 1:
                            response = process_question(tasks[0], vector_db, llm, chat_history)
                        else:
                            responses = []
                            for i, q in enumerate(tasks, start=1):
                                ans = process_question(q, vector_db, llm, chat_history)
                                responses.append(f"### Q{i}. {q}\n\n{ans}")
                            response = "\n\n---\n\n".join(responses)
                    except Exception as e:
                        response = f"Error: {e}"


                    st.markdown(response)
                    msg_assistant = {"role": "assistant", "content": response, "ts": datetime.now().isoformat()}
                    st.session_state["chats"][active]["messages"].append(msg_assistant)

                    # Save chat to MongoDB after new message
                    if is_mongodb_enabled():
                        save_chat_to_mongodb(active, st.session_state["chats"][active])

                    # Generate TTS for new response if enabled
                    if st.session_state.get("audio_tts_enabled"):
                        try:
                            audio_bytes = text_to_speech(
                                response,
                                st.session_state.get("audio_tts_language", "en")
                            )
                            # Cache the audio
                            AudioStateManager.cache_audio(
                                st.session_state,
                                msg_assistant["ts"],
                                audio_bytes
                            )

                            # Display audio player
                            autoplay = st.session_state.get("audio_tts_autoplay", False)
                            if autoplay:
                                # Use HTML audio element with autoplay
                                audio_b64 = base64.b64encode(audio_bytes).decode()
                                st.markdown(
                                    f'<audio autoplay controls src="data:audio/mp3;base64,{audio_b64}"></audio>',
                                    unsafe_allow_html=True
                                )
                            else:
                                st.audio(audio_bytes, format="audio/mp3")
                        except Exception as e:
                            logger.warning(f"TTS generation failed: {e}")

            # Rename chat if default
            if active.startswith("Chat - "):
                first_msg = prompt.strip()
                short = (first_msg[:40] + "...") if len(first_msg) > 40 else first_msg
                new_name = f"{short} — {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}"
                st.session_state["chats"][new_name] = st.session_state["chats"].pop(active)
                st.session_state["active_chat"] = new_name
                # Update MongoDB: delete old, save new
                if is_mongodb_enabled():
                    delete_chat_from_mongodb(active)
                    save_chat_to_mongodb(new_name, st.session_state["chats"][new_name])

if __name__ == "__main__":
    main()
