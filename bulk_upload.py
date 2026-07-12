import os
from supabase import create_client
from langchain_community.vectorstores import SupabaseVectorStore
from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_core.documents import Document
from pypdf import PdfReader

# --- CONFIGURATION KEYS ---
SUPABASE_URL = "https://uiwdauevziyivuzcgpah.supabase.co"
SUPABASE_SERVICE_KEY = "sb_secret_gkVSSKbBtW7zvqkrLE-6cw_wBi2dUug" 
FOLDER_PATH = "./policies" # The folder where you put all your PDFs/TXTs

def main():
    print("🚀 Initializing Cloud Bulk Upload...")
    
    # 1. Connect to AI Embedding Engine & Supabase
    print("⏳ Connecting to Supabase...")
    emb = HuggingFaceEmbeddings(model_name="sentence-transformers/all-MiniLM-L6-v2")
    supabase_client = create_client(SUPABASE_URL, SUPABASE_SERVICE_KEY)
    vector_store = SupabaseVectorStore(
        client=supabase_client,
        embedding=emb,
        table_name="documents",
        query_name="match_documents"
    )
    
    text_splitter = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=150)
    
    # 2. Verify Folder Exists
    if not os.path.exists(FOLDER_PATH):
        print(f"❌ Folder '{FOLDER_PATH}' not found. Please create it and add your files.")
        return

    # 3. Loop Through Every File in the Folder
    for filename in os.listdir(FOLDER_PATH):
        if filename.endswith(".txt") or filename.endswith(".pdf"):
            file_path = os.path.join(FOLDER_PATH, filename)
            print(f"\n📄 Processing: {filename}...")
            
            # Auto-tag the company for the NLP router
            file_name_upper = filename.upper()
            if "INFOSYS" in file_name_upper:
                assigned_company = "INFOSYS"
            elif "TCS" in file_name_upper:
                assigned_company = "TCS"
            elif "HCL" in file_name_upper:
                assigned_company = "HCL"
            elif "AURACORP" in file_name_upper:
                assigned_company = "AURACORP"
            else:
                assigned_company = "UNKNOWN"

            text_content = ""
            try:
                # Extract Text from PDFs or TXTs
                if filename.endswith(".pdf"):
                    pdf_reader = PdfReader(file_path)
                    for page in pdf_reader.pages:
                        if page.extract_text():
                            text_content += page.extract_text() + "\n"
                else:
                    with open(file_path, "r", encoding="utf-8") as f:
                        text_content = f.read()

                # Slice into Semantic Chunks
                chunks = text_splitter.split_text(text_content)
                langchain_docs = []
                
            
                current_source = filename 
                
                for chunk in chunks:
                    langchain_docs.append(Document(
                        page_content=chunk,
                        metadata={
                            "source": current_source, 
                            "company": assigned_company, 
                            "page": "N/A"
                        }
                    ))
                
                # Push to Cloud Database
                vector_store.add_documents(langchain_docs)
                print(f"✅ Successfully ingested {len(langchain_docs)} chunks into the {assigned_company} silo.")
            
            except Exception as e:
                print(f"❌ Error processing {filename}: {e}")

    print("\n🎉 Bulk upload complete! Your Supabase database is now fully loaded.")

if __name__ == "__main__":
    main()