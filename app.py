import os
import tempfile

import streamlit as st
from dotenv import load_dotenv

from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_chroma import Chroma
from langchain_mistralai import ChatMistralAI
from langchain_core.prompts import ChatPromptTemplate

load_dotenv()

st.set_page_config(page_title="Chat with your PDF", page_icon="📄", layout="wide")

# ---------------------------------------------------------------------------
# Config
# ---------------------------------------------------------------------------
EMBED_MODEL = "sentence-transformers/all-MiniLM-L6-v2"
CHUNK_SIZE = 1000
CHUNK_OVERLAP = 200

SYSTEM_PROMPT = """You are a helpful AI assistant.
Use only the provided context to answer the question.
If the answer is not present in the context,
say: "I could not find the answer in the document."
"""

PROMPT = ChatPromptTemplate.from_messages(
    [
        ("system", SYSTEM_PROMPT),
        ("human", "Context:\n{context}\nQuestion:\n{question}"),
    ]
)


# ---------------------------------------------------------------------------
# Cached / helper functions
# ---------------------------------------------------------------------------
@st.cache_resource(show_spinner=False)
def get_embeddings():
    return HuggingFaceEmbeddings(model_name=EMBED_MODEL)


def build_vectorstore(pdf_path: str, persist_directory: str):
    """Load a PDF, split it into chunks, and build a Chroma vector store."""
    loader = PyPDFLoader(pdf_path)
    docs = loader.load()

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=CHUNK_SIZE,
        chunk_overlap=CHUNK_OVERLAP,
    )
    chunks = splitter.split_documents(docs)

    vectorstore = Chroma.from_documents(
        documents=chunks,
        embedding=get_embeddings(),
        persist_directory=persist_directory,
    )
    return vectorstore, len(docs), len(chunks)


def answer_question(retriever, question: str):
    """Retrieve relevant chunks and ask Mistral to answer using only that context."""
    docs = retriever.invoke(question)
    context = "\n\n".join(doc.page_content for doc in docs)
    final_prompt = PROMPT.invoke({"context": context, "question": question})

    # Fresh client per call, mirrors the original main.py workaround
    llm = ChatMistralAI(model="mistral-medium-latest")
    response = llm.invoke(final_prompt)
    return response.content, docs


def render_sources(docs):
    with st.expander("Sources"):
        for i, doc in enumerate(docs, 1):
            page = doc.metadata.get("page", "N/A")
            st.markdown(f"**Chunk {i} (page {page}):**")
            preview = doc.page_content[:500]
            st.text(preview + ("..." if len(doc.page_content) > 500 else ""))


# ---------------------------------------------------------------------------
# Session state
# ---------------------------------------------------------------------------
defaults = {
    "messages": [],
    "vectorstore": None,
    "retriever": None,
    "doc_name": None,
}
for key, value in defaults.items():
    if key not in st.session_state:
        st.session_state[key] = value


# ---------------------------------------------------------------------------
# Sidebar — document upload & settings
# ---------------------------------------------------------------------------
with st.sidebar:
    st.title("📄 Document Setup")

    key_from_env = bool(os.environ.get("MISTRAL_API_KEY"))
    mistral_key = st.text_input(
        "Mistral API Key",
        type="password",
        value="",
        placeholder="Using key from .env" if key_from_env else "sk-...",
        help="Leave blank to use MISTRAL_API_KEY from your .env file. "
             "Never pre-filled, even if a key is already set.",
    )
    # Only override the env var if the user actually typed something.
    if mistral_key:
        os.environ["MISTRAL_API_KEY"] = mistral_key

    st.divider()

    uploaded_file = st.file_uploader("Upload your own PDF / book", type=["pdf"])

    with st.expander("Retrieval settings", expanded=False):
        k = st.slider("Chunks to retrieve (k)", 1, 10, 4)
        fetch_k = st.slider("MMR fetch_k", k, 20, max(10, k))
        lambda_mult = st.slider("MMR diversity (lambda)", 0.0, 1.0, 0.5)

    process_btn = st.button("🔄 Process Document", type="primary", use_container_width=True)

    if process_btn:
        if not uploaded_file:
            st.warning("Please upload a PDF first.")
        else:
            with st.spinner("Reading, chunking and embedding the PDF..."):
                tmp_dir = tempfile.mkdtemp()
                pdf_path = os.path.join(tmp_dir, uploaded_file.name)
                with open(pdf_path, "wb") as f:
                    f.write(uploaded_file.getbuffer())

                persist_dir = tempfile.mkdtemp(prefix="chroma_")
                try:
                    vectorstore, n_pages, n_chunks = build_vectorstore(pdf_path, persist_dir)
                    st.session_state.vectorstore = vectorstore
                    st.session_state.doc_name = uploaded_file.name
                    st.session_state.messages = []
                    st.success(f"Processed '{uploaded_file.name}': {n_pages} pages → {n_chunks} chunks")
                except Exception as e:
                    st.error(f"Failed to process document: {e}")

    if st.session_state.vectorstore is not None:
        st.session_state.retriever = st.session_state.vectorstore.as_retriever(
            search_type="mmr",
            search_kwargs={"k": k, "fetch_k": fetch_k, "lambda_mult": lambda_mult},
        )
        st.info(f"Active document: **{st.session_state.doc_name}**")

    st.divider()
    if st.button("🗑️ Clear chat", use_container_width=True):
        st.session_state.messages = []
        st.rerun()


# ---------------------------------------------------------------------------
# Main area — chat
# ---------------------------------------------------------------------------
st.title("💬 Chat with your PDF")
st.caption("Upload a PDF in the sidebar, click **Process Document**, then ask questions below.")

if st.session_state.retriever is None:
    st.info("👈 Upload and process a PDF to get started.")
else:
    for msg in st.session_state.messages:
        with st.chat_message(msg["role"]):
            st.markdown(msg["content"])
            if msg["role"] == "assistant" and msg.get("sources"):
                render_sources(msg["sources"])

    query = st.chat_input("Ask something about the document...")
    if query:
        st.session_state.messages.append({"role": "user", "content": query})
        with st.chat_message("user"):
            st.markdown(query)

        with st.chat_message("assistant"):
            if not os.environ.get("MISTRAL_API_KEY"):
                st.error("Please enter your Mistral API key in the sidebar.")
            else:
                with st.spinner("Thinking..."):
                    try:
                        answer, sources = answer_question(st.session_state.retriever, query)
                        st.markdown(answer)
                        render_sources(sources)
                        st.session_state.messages.append(
                            {"role": "assistant", "content": answer, "sources": sources}
                        )
                    except Exception as e:
                        error_msg = f"An error occurred while generating a response: {e}"
                        st.error(error_msg)
                        st.session_state.messages.append({"role": "assistant", "content": error_msg})