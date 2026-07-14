from dotenv import load_dotenv
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_community.vectorstores import Chroma
from langchain_mistralai import ChatMistralAI
from langchain_core.prompts import ChatPromptTemplate

load_dotenv()

# 1. Initialize embeddings and vector store
embedding_model = HuggingFaceEmbeddings(model_name="sentence-transformers/all-MiniLM-L6-v2")
vectorstore = Chroma(
    persist_directory="chroma_db",
    embedding_function=embedding_model
)

# 2. Create retriever
retriever = vectorstore.as_retriever(
    search_type="mmr",
    search_kwargs={
        "k": 4,
        "fetch_k": 10,
        "lambda_mult": 0.5
    }
)

# 3. Define Prompt Template (cleaned up typos)
prompt = ChatPromptTemplate.from_messages(
    [
        (
            "system",
            """You are a helpful AI assistant.
            Use only the provided context to answer the question.
            If the answer is not present in the context,
            say: "I could not find the answer in the document."
            """
        ),
        (
            "human",
            """Context:
            {context}
            Question:
            {question}"""
        )
    ]
)

print("RAG system created")
print("Press 0 to exit")

# 4. Interactive Chat Loop
while True:
    query = input("\nYou: ")
    if query == "0":
        break
        
    # Retrieve documents
    docs = retriever.invoke(query)
    context = "\n\n".join([doc.page_content for doc in docs])
    
    # Format prompt
    final_prompt = prompt.invoke({
        "context": context,
        "question": query 
    })
     
    # FIX: Initialize the LLM inside the loop to avoid the closed client bug
    llm = ChatMistralAI(model="mistral-medium-latest")
    
    try:
        response = llm.invoke(final_prompt)
        print(f"\nAI: {response.content}")
    except Exception as e:
        print(f"\nAn error occurred while generating a response: {e}")