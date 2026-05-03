import streamlit as st
from ingestion import process_pdf
from retriever import store_chunks, retrieve
from chat import chat_with_llm
from groq import Groq
from config import GROQ_API_KEY

client = Groq(api_key=GROQ_API_KEY)

st.set_page_config(page_title="AI App", layout="wide")

st.title("AI App (Chat + RAG)")

# Mode selection
mode = st.sidebar.selectbox("Choose Mode", ["Chat", "RAG"])


# ---------------- CHAT MODE ----------------
if mode == "Chat":
    st.header("Chat Mode (Adarsh Intelligence (AI))")

    user_input = st.text_input("Ask Anything")

    if user_input:
        response = chat_with_llm(user_input)
        st.write(response)


# ---------------- RAG MODE ----------------
elif mode == "RAG":
    st.header("RAG Mode (ChromaDB + Jina + Groq)")

    uploaded_file = st.file_uploader("Upload PDF", type="pdf")

    if uploaded_file:
        chunks = process_pdf(uploaded_file)
        store_chunks(chunks)
        st.success("Stored in ChromaDB.")

    query = st.text_input("Ask a question")

    if query:
        docs = retrieve(query)
        context = "\n\n".join(docs)

        response = client.chat.completions.create(
            model="llama-3.3-70b-versatile",
            messages=[
                {"role": "system", "content": "Answer only from context"},
                {"role": "user", "content": f"{context}\n\nQuestion: {query}"}
            ]
        )

        answer = response.choices[0].message.content

        st.write(answer)