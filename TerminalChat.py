import os
from langchain_core.messages import HumanMessage, SystemMessage
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder
from langchain_core.runnables import RunnableWithMessageHistory
from langchain_core.chat_history import InMemoryChatMessageHistory

from langchain_ollama import ChatOllama
from langchain_openai import ChatOpenAI

PROVIDER = os.getenv("DOCUMATE_PROVIDER", "OLLAMA").upper()  # OLLAMA or OPENAI
MODEL = os.getenv("DOCUMATE_MODEL", "llama3.2:3b") if PROVIDER == "OLLAMA" else os.getenv("DOCUMATE_MODEL", "gpt-4o-mini")

def make_llm():
    if PROVIDER == "OPENAI":
        return ChatOpenAI(model=MODEL, temperature=0)
    return ChatOllama(model=MODEL, temperature=0)

llm = make_llm()

system_message = SystemMessage(
    content=(
        "You are DocuMate, a helpful, witty, and concise assistant. "
        "Use plain English and be brief. If you lack context, say you don't know."
    )
)

prompt = ChatPromptTemplate.from_messages([
    system_message,
    MessagesPlaceholder(variable_name="history"),
    ("human", "{input}")
])

session_histories = {}

def get_session_history(session_id: str):
    if session_id not in session_histories:
        session_histories[session_id] = InMemoryChatMessageHistory()
    return session_histories[session_id]

chatbot = RunnableWithMessageHistory(
    prompt | llm,
    get_session_history=get_session_history,
    input_messages_key="input",
    history_messages_key="history"
)

print("📚 DocuMate — Terminal Chat (type 'exit' to quit)\n")

while True:
    user_input = input("You: ")
    if user_input.strip().lower() in {"exit", "quit"}:
        break
    response = chatbot.invoke({"input": user_input}, config={"configurable": {"session_id": "chat1"}})
    print("DocuMate:", response.content, "\n")
