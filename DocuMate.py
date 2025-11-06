import os
import json
from datetime import datetime
import streamlit as st

# LLM / Embeddings (OpenAI or Ollama)
from langchain_core.messages import HumanMessage, AIMessage, SystemMessage
from langchain_core.chat_history import InMemoryChatMessageHistory
from langchain_community.document_loaders import PyPDFLoader, TextLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.vectorstores import FAISS

from langchain_ollama import ChatOllama, OllamaEmbeddings
from langchain_openai import ChatOpenAI, OpenAIEmbeddings

import speech_recognition as sr
import pyttsx3

# ===== Brand & Constants =====
APP_NAME = "DocuMate 📚"
HISTORY_DIR = "chat_history"
UPLOAD_DIR = "uploaded_doc"
os.makedirs(HISTORY_DIR, exist_ok=True)
os.makedirs(UPLOAD_DIR, exist_ok=True)

# ===== Basic Persistence =====
def session_id() -> str:
    return "chat1"  # keep simple; could be user/session based

def history_path() -> str:
    return os.path.join(HISTORY_DIR, f"{session_id()}.json")

def load_history():
    path = history_path()
    if os.path.exists(path):
        with open(path, "r", encoding="utf-8") as f:
            return json.load(f)
    return []

def save_history(messages):
    path = history_path()
    with open(path, "w", encoding="utf-8") as f:
        json.dump(
            [{"type": m.type, "content": m.content} for m in messages],
            f,
            ensure_ascii=False,
            indent=2,
        )

# ===== Voice I/O =====
engine = pyttsx3.init()
engine.setProperty("rate", 175)

def speak(text: str):
    engine.say(text)
    engine.runAndWait()

def recognize_speech() -> str:
    recognizer = sr.Recognizer()
    with sr.Microphone() as source:
        st.info("🎤 Listening...")
        audio = recognizer.listen(source)
    try:
        return recognizer.recognize_google(audio)
    except sr.UnknownValueError:
        st.warning("Could not understand audio.")
    except sr.RequestError as e:
        st.error(f"Speech recognition error: {e}")
    return ""

# ===== Page Setup =====
st.set_page_config(
    page_title=f"{APP_NAME} — AI Document Assistant",
    page_icon="📚",
    layout="wide",
)
st.title(APP_NAME)
st.caption("Your smart document assistant — private, fast, and customizable.")

# ===== Sidebar: Settings =====
with st.sidebar:
    st.header("⚙️ Settings")
    provider = st.selectbox("Model Provider", ["Ollama (local)", "OpenAI (cloud)"])
    if provider == "OpenAI (cloud)":
        default_model = "gpt-4o-mini"
        st.info("Make sure your OPENAI_API_KEY is set in environment variables.")
    else:
        default_model = "llama3.2:3b"
        st.caption("Ollama models run locally. Example: llama3.2:3b, mistral:7b, qwen2.5:7b")

    model_name = st.text_input("Chat Model", value=default_model)
    embed_hint = "text-embedding-3-small" if provider == "OpenAI (cloud)" else model_name
    embed_model = st.text_input("Embedding Model", value=embed_hint)

    st.divider()
    st.subheader("🤖 Bot Personality")
    system_prompt = st.text_area(
        "System prompt",
        value=(
            "You are DocuMate, a helpful, concise assistant. "
            "Always use plain English, reason clearly from the provided context, "
            "and say 'I don’t know' if the answer is not in the document."
        ),
        height=120,
    )

    st.divider()
    use_voice_input = st.checkbox("🎙️ Voice input", value=False)
    use_voice_output = st.checkbox("🔊 Voice output", value=False)

    st.divider()
    if st.button("🧹 Clear chat"):
        st.session_state.clear()
        try:
            os.remove(history_path())
        except FileNotFoundError:
            pass
        st.rerun()

# ===== Initialise Session State =====
if "chat_history" not in st.session_state:
    st.session_state.chat_history = InMemoryChatMessageHistory()
    st.session_state.messages = []
    for msg in load_history():
        if msg["type"] == "human":
            st.session_state.chat_history.add_user_message(msg["content"])
            st.session_state.messages.append(HumanMessage(content=msg["content"]))
        elif msg["type"] == "ai":
            st.session_state.chat_history.add_ai_message(msg["content"])
            st.session_state.messages.append(AIMessage(content=msg["content"]))

# ===== LLM Factory =====
def get_llm_and_embed():
    if provider == "OpenAI (cloud)":
        llm = ChatOpenAI(model=model_name, temperature=0)
        embeddings = OpenAIEmbeddings(model=embed_model)
    else:
        llm = ChatOllama(model=model_name, temperature=0)
        embeddings = OllamaEmbeddings(model=embed_model)
    return llm, embeddings

llm, embeddings = get_llm_and_embed()
retriever = None

# ===== Document Upload & Index =====
uploaded_file = st.file_uploader("📄 Upload a PDF or .txt file", type=["pdf", "txt"])
if uploaded_file is not None:
    saved_path = os.path.join(UPLOAD_DIR, f"{datetime.utcnow().timestamp()}_{uploaded_file.name}")
    with open(saved_path, "wb") as f:
        f.write(uploaded_file.read())

    loader = PyPDFLoader(saved_path) if uploaded_file.name.lower().endswith(".pdf") else TextLoader(saved_path, encoding="utf-8")
    docs = loader.load()

    splitter = RecursiveCharacterTextSplitter(chunk_size=500, chunk_overlap=60)
    chunks = splitter.split_documents(docs)

    db = FAISS.from_documents(chunks, embeddings)
    retriever = db.as_retriever()
    st.success("Document indexed. Ask away!")

# ===== Render History =====
for msg in st.session_state.messages:
    if isinstance(msg, HumanMessage):
        st.chat_message("user", avatar="👤").write(msg.content)
    else:
        st.chat_message("assistant", avatar="📘").write(msg.content)

# ===== Chat Input =====
user_input = None
if use_voice_input:
    if st.button("🎙️ Speak"):
        user_input = recognize_speech()
else:
    user_input = st.chat_input("Ask DocuMate anything...")

if user_input:
    st.chat_message("user", avatar="👤").write(user_input)
    st.session_state.chat_history.add_user_message(user_input)

    # Build context from retriever if available
    if retriever:
        context_docs = retriever.invoke(user_input)
        context_text = "\n\n".join([doc.page_content for doc in context_docs[:3]])
        prompt_input = f"Context:\n{context_text}\n\nQuestion: {user_input}"
    else:
        prompt_input = user_input

    # Compose message list with a SystemMessage (not stored in history)
    messages_for_llm = [SystemMessage(content=system_prompt)] + st.session_state.chat_history.messages + [HumanMessage(content=prompt_input)]

    response = llm.invoke(messages_for_llm)

    st.session_state.chat_history.add_ai_message(response.content)
    st.session_state.messages.append(HumanMessage(content=user_input))
    st.session_state.messages.append(AIMessage(content=response.content))
    save_history(st.session_state.messages)

    st.chat_message("assistant", avatar="📘").write(response.content)

    if use_voice_output:
        speak(response.content)
