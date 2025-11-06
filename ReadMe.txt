# DocuMate 📚 — AI Document Assistant

A private, modern chatbot that answers questions about your PDFs/TXT files. Use it **offline with Ollama** or **online with OpenAI** — your choice.

## ✨ Features
- **Document Q&A**: Upload a PDF/TXT and ask questions grounded in its content (FAISS retriever).
- **Modern UI** (Streamlit): Clean chat interface with avatars and persistent history.
- **Voice I/O**: Optional speech-to-text and text-to-speech.
- **Pluggable Models**: Runs on local **Ollama** (e.g., `llama3.2:3b`, `mistral:7b`) or **OpenAI** (`gpt-4o-mini`, etc.).
- **Custom Persona**: Tune DocuMate’s tone via a system prompt.

## 🧱 Tech
- Python, Streamlit
- LangChain, FAISS
- Ollama / OpenAI
- PyPDFLoader, TextLoader
- SpeechRecognition, pyttsx3

## 🚀 Quickstart

```bash
# 1) Install dependencies
pip install -r requirements.txt

# 2) Run the UI
streamlit run UIChat.py
