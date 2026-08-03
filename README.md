# 📄 EduBot - AI PDF RAG Assistant

## 🧠 Introduction

**AI PDF RAG Assistant (EduBot)** is a modular **Retrieval-Augmented Generation (RAG)** system that enables intelligent interaction with documents such as PDFs, Word files, and text files.

Instead of manually searching through large documents, the system:

- Understands context
- Retrieves only relevant content
- Generates accurate, structured answers

---

## 🚀 Features

| Feature | Description |
|---|---|
| 📄 Multi-document Upload | Supports PDF, DOCX, and TXT formats |
| 🔍 Semantic Search | FAISS-powered vector similarity search |
| 🤖 Context-aware RAG | Retrieval-Augmented Generation responses |
| 🧠 Multi-document Reasoning | Cross-document understanding |
| 💬 Chat Interface | Conversational interaction model |
| 🔊 Voice Input | Whisper-based Speech-to-Text |
| 🔊 Voice Output | Google TTS Text-to-Speech |
| 🌐 External Data Access | MCP (Model Context Protocol) support |
| 📊 Structured Outputs | Lists, comparisons, and summaries |

---

## 🏗️ Project Structure

```
ai_pdf_rag/
├── src/
│   ├── app/                  # Streamlit UI Layer
│   │   ├── components/       # Chat UI, Sidebar, PDF Viewer
│   │   └── main.py           # Entry point + UI + RAG logic
│   │
│   └── core/                 # Business Logic Layer
│       ├── audio.py          # Whisper STT + Google TTS
│       ├── document.py       # File parsing & text extraction
│       ├── embeddings.py     # Vector generation
│       ├── llm.py            # Model handling (Gemini/HF)
│       └── rag.py            # RAG pipeline orchestration
│
├── data/                     # Stored PDFs & vector database
├── notebooks/                # Research and experimentation
├── tests/                    # Unit & integration tests
├── temp/                     # Temporary file handling
└── README.md
```

---

## ⚙️ How It Works

### 🔄 RAG Pipeline Flow

```
Document Upload → Text Extraction → Chunking → Embedding Generation
       ↓
Vector Storage (FAISS)
       ↓
User Query → Query Embedding → Similarity Search → Top-K Chunks
       ↓
LLM Response Generation → Validation & Refinement → Final Output
```

| Step | Action | Tool/Method |
|---|---|---|
| 1 | **Document Upload** | PDF, DOCX, or TXT files |
| 2 | **Text Extraction** | pdfplumber, python-docx, etc. |
| 3 | **Chunking** | Split text into smaller segments |
| 4 | **Embedding Generation** | Sentence Transformers |
| 5 | **Vector Storage** | FAISS database |
| 6 | **Query Processing** | Convert query to embedding |
| 7 | **Similarity Search** | Retrieve top-k relevant chunks |
| 8 | **Response Generation** | Gemini / HuggingFace LLM |
| 9 | **Validation** | Improve answer completeness |
| 10 | **Final Output** | UI display + optional audio |

---

## 📦 Installation

### 🔧 Prerequisites

- Python 3.9+
- pip
- MongoDB *(optional)*

---

### 📥 Setup from ZIP File

**Step 1:** Download the project `.zip` file and extract it to your system.

**Step 2:** Open a terminal and navigate to the project folder:

```bash
cd path/to/ai_pdf_rag
```

**Step 3:** Create and activate a virtual environment:

```bash
# Create virtual environment
python -m venv venv

# Activate — macOS/Linux
source venv/bin/activate

# Activate — Windows
venv\Scripts\activate
```

**Step 4:** Install dependencies:

```bash
pip install -r requirements.txt
```

**Step 5:** Configure environment variables by creating a `.env` file:

```env
GEMINI_API_KEY=your_gemini_api_key_here
HUGGINGFACE_API_KEY=your_hf_api_key_here   # optional
MONGODB_URI=your_mongodb_uri_here           # optional
```

**Step 6:** Run the application:

```bash
streamlit run src/app/main.py
```

---

## 🛠️ Tech Stack

| Layer | Technology |
|---|---|
| UI | Streamlit |
| Embeddings | Sentence Transformers |
| Vector DB | FAISS |
| LLM | Gemini / HuggingFace |
| Speech-to-Text | OpenAI Whisper |
| Text-to-Speech | Google TTS |
| PDF Parsing | pdfplumber |
| DOCX Parsing | python-docx |

---

## 📁 Data Flow

```
[User] → [Upload Document] → [Text Extraction] → [Chunking]
                                                       ↓
                                              [Embedding Model]
                                                       ↓
[User Query] → [Query Embedding] → [FAISS Search] → [Top-K Chunks]
                                                       ↓
                                              [LLM (Gemini/HF)]
                                                       ↓
                                          [Structured Answer + TTS]
```

---