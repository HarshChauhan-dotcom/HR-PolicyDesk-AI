import os
from langchain_community.document_loaders import TextLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_community.vectorstores import Chroma

# 1. Load the policy files
print("Loading documents...")
documents = []
policy_folder = "./policies"

for file in os.listdir(policy_folder):
    if file.endswith(".txt"):
        file_path = os.path.join(policy_folder, file)
        # Extract the company name from the filename (e.g., 'infosys' from 'infosys.txt')
        company_name = file.split(".")[0].upper() 
        
        loader = TextLoader(file_path)
        loaded_docs = loader.load()
        
        # Inject metadata so the database knows which company this text belongs to
        for doc in loaded_docs:
            doc.metadata = {"company": company_name}
            documents.extend(loaded_docs)

# 2. Split text into small chunks
print("Splitting text into chunks...")
text_splitter = RecursiveCharacterTextSplitter(chunk_size=400, chunk_overlap=50)
chunks = text_splitter.split_documents(documents)

# 3. Initialize the free Hugging Face Semantic Embedding model
print("Downloading embedding model (this may take a minute the first time)...")
embeddings = HuggingFaceEmbeddings(model_name="sentence-transformers/all-MiniLM-L6-v2")

# 4. Create and save the Vector Database locally
print("Storing embeddings in local ChromaDB...")
db_folder = "./chroma_db"
vector_db = Chroma.from_documents(chunks, embeddings, persist_directory=db_folder)

print("Success! Your semantic vector database is built and saved in the './chroma_db' folder.")