# Quick Start Guide

This guide includes recommended setup, environment configuration, running instructions, a separate RAG pipeline flow section, and core module reference for the Ollama PDF RAG chatbot.

## 🧪 Create Virtual Environment (Recommended)

```bash
python -m venv venv
```

## Activate the Virtual Environment

### Windows (PowerShell)

```powershell
.\venv\Scripts\Activate.ps1
```

### Windows (CMD)

```cmd
venv\Scripts\activate
```

### Mac/Linux

```bash
source venv/bin/activate
```

## 📦 Install Dependencies

```bash
pip install -r requirements.txt
```

## 🔐 Environment Variables

Create a `.env` file in the root directory with the following values:

```env
GOOGLE_API_KEY=your_gemini_api_key
MONGODB_URI=your_mongodb_connection_string
```

## ▶️ Running the Chatbot

```bash
streamlit run src/app/main.py
```

## 💡 Example (Windows PowerShell)

```powershell
cd your_project_folder
.\venv\Scripts\Activate.ps1
streamlit run src/app/main.py
```

## 💡 Usage

1. Start the application
2. Upload documents
3. Ask questions in chat
4. (Optional) Use voice input
5. Get accurate, context-aware answers

## 🔄 RAG Pipeline Flow

1. Document upload and text extraction
2. Text chunking and embeddings generation
3. Vector search for relevant chunks
4. Context assembly and prompt creation
5. Answer generation and refinement

## 🧰 Core Modules

- `src/core/document.py`
  - Handles file parsing
  - Supports PDF, DOCX, TXT

- `src/core/embeddings.py`
  - Generates vector embeddings
  - Uses Sentence Transformers

- `src/core/llm.py`
  - Manages LLM interaction
  - Supports Gemini & HuggingFace

- `src/core/rag.py`
  - Core pipeline orchestration
  - Retrieval, context building, answer generation, validation loop

- `src/core/audio.py`
  - Speech-to-Text (Whisper)
  - Text-to-Speech (Google TTS)

## 🛠️ Configuration

Parameter | Description
--- | ---
`MAX_PDFS` | Max number of uploaded files
`chunk_size` | Text chunk size
`top_k` | Number of retrieved chunks
`model_name` | LLM selection

## Next Steps

- Read the [PDF Processing Guide](../user-guide/pdf-processing.md) for advanced usage
- Learn about the [RAG Pipeline](../user-guide/rag-pipeline.md)
- Explore the [Chat Interface](../user-guide/chat-interface.md)
