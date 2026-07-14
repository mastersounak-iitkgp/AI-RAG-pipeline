from dotenv import load_dotenv
# Use the standalone langchain-chroma package instead of langchain_community
from langchain_chroma import Chroma
from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_huggingface import HuggingFaceEmbeddings

# Load environment variables
load_dotenv()

# 1. Load PDF
data = PyPDFLoader("document loaders/deeplearning.pdf")
docs = data.load()

# 2. Splitting into chunks
splitter = RecursiveCharacterTextSplitter(
    chunk_size=1000,
    chunk_overlap=200
)
chunks = splitter.split_documents(docs) 

# 3. Generating embeddings
# (This will now run smoothly after updating sentence-transformers)
embeddings = HuggingFaceEmbeddings(
    model_name="sentence-transformers/all-MiniLM-L6-v2",
)

# 4. Creating vector store
vectorstore = Chroma.from_documents(
    documents=chunks,
    embedding=embeddings,
    persist_directory="Chroma_db"
)

print("Vector store created successfully in 'Chroma_db'!")