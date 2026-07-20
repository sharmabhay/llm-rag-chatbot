# llm-rag-chatbot

A Retrieval-Augmented Generation (RAG) chatbot built with Streamlit, LangGraph, and Ollama. Users can upload documents or point to knowledge sources and have the chatbot answer questions related to the healthcare data.

Future developments include creating a personalized Large Language Model (LLM) from scratch.


## Features

- **Document Ingestion**
  - Upload PDFs, text files, or point to URLs
  - Automatic text extraction and chunking
  - Search the web using Tavily

- **Vector Store Retrieval**
  - Embedding-based search (Pinecone, Chroma, etc.)
  - Fast similarity lookup

- **LangChain + LangGraph Orchestration**
  - Chain of retrieval -> context assembly -> generation
  - Graph-based prompt management

- **Interactive Streamlit UI**
  - Chat interface with streaming responses
  - Sidebar for uploading, selecting knowledge sources, and model settings
  - Conversation history persistence

- **Configurable LLM Backend**
  - Support for OpenAI, Google, Meta, and more
  - Temperature, max tokens, and top-k/top-p tuning


## Installation

1. **Clone the repo**
   ```bash
   git clone https://github.com/sharmabhay/llm-rag-chatbot.git
   cd llm-rag-chatbot
   ```

2. **Create & activate a virtualenv**
    ```bash
    python3 -m venv .venv
    source .venv/bin/activate       # macOS/Linux
    source .venv/bin/activate.fish  # WSL with fish
    .venv\Scripts\activate          # Windows
    ```

3. **Install depedencies**
    ```bash
    pip install -r agent/requirements.txt
    ```

4. **Set up environment variables**

    Create a `agent/.env` with the following additional keys using `agent/.env.template` (optional):
    ```
    PINECONE_API_KEY=...
    TAVILY_API_KEY=...
    ```


## Usage

```bash
streamlit run agent/app.py
```
