import streamlit as st
import markdown as md  
from supabase import create_client
from langchain_community.vectorstores import SupabaseVectorStore
from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_groq import ChatGroq
from langchain_classic.chains import RetrievalQA
from langchain_core.prompts import PromptTemplate  
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_core.documents import Document
from pypdf import PdfReader # Ensure pip install pypdf is run

st.set_page_config(page_title="PolicyDesk AI", layout="wide")

# Premium Next-Gen AI UI Styling
st.markdown(
    """
    <style>
    .stApp {
        background: radial-gradient(circle at top right, #1e2230 0%, #090a0f 70%);
    }
    [data-testid="stSidebar"] {
        background-color: #07080a !important;
        border-right: 1px solid #1a1d24;
    }
    .stButton>button {
        background-color: rgba(255,255,255,0.02) !important;
        color: #94a3b8 !important;
        border: 1px solid #1a1d24 !important;
        text-align: left !important;
        padding: 10px 14px !important;
        border-radius: 10px !important;
        transition: all 0.2s cubic-bezier(0.4, 0, 0.2, 1);
    }
    .stButton>button:hover {
        background-color: rgba(96, 165, 250, 0.08) !important;
        color: #f1f5f9 !important;
        border-color: rgba(96, 165, 250, 0.3) !important;
        box-shadow: 0 0 12px rgba(96, 165, 250, 0.1);
    }
    .chat-container {
        max-width: 850px;
        margin: 0 auto;
    }
    .status-pill {
        display: inline-flex;
        align-items: center;
        gap: 6px;
        padding: 4px 12px;
        border-radius: 20px;
        font-size: 0.8em;
        font-weight: 500;
        background-color: rgba(255,255,255,0.03);
        border: 1px solid rgba(255,255,255,0.05);
        color: #94a3b8;
    }
    .kb-body ul { margin: 6px 0 6px 18px; padding: 0; }
    .kb-body li { margin-bottom: 4px; color: #e2e8f0; }
    .kb-body strong { color: #f1f5f9; }
    .kb-body h1, .kb-body h2, .kb-body h3 {
        font-size: 1.05em;
        color: #c084fc;
        margin: 0 0 8px 0;
    }
    .kb-body p { margin: 0 0 8px 0; }
    [data-testid="stChatInput"] {
        border-radius: 24px !important;
        border: 1px solid rgba(255,255,255,0.08) !important;
        background-color: rgba(15, 17, 23, 0.75) !important;
        backdrop-filter: blur(16px);
        box-shadow: 0 12px 40px 0 rgba(0, 0, 0, 0.5);
    }
    </style>
    """,
    unsafe_allow_html=True
)

# --- CONFIGURATION KEYS ---
GROQ_API_KEY = "gsk_YOUR_ACTUAL_GROQ_KEY"
SUPABASE_URL = "https://uiwdauevziyivuzcgpah.supabase.co"
SUPABASE_SERVICE_KEY = "PASTE_YOUR_sb_secret_KEY_HERE"

if "chats" not in st.session_state:
    st.session_state.chats = {}
if "curr_chat" not in st.session_state:
    st.session_state.curr_chat = None

# --- CORE ENGINE INSTANTIATION ---
@st.cache_resource
def load_db():
    emb = HuggingFaceEmbeddings(model_name="sentence-transformers/all-MiniLM-L6-v2")
    supabase_client = create_client(SUPABASE_URL, SUPABASE_SERVICE_KEY)
    return SupabaseVectorStore(
        client=supabase_client,
        embedding=emb,
        table_name="documents",
        query_name="match_documents"
    ), supabase_client, emb

db, client_instance, embedding_engine = load_db()

# --- SIDEBAR UTILITY PANEL ---
st.sidebar.write("### 🧭 Navigation")

if st.sidebar.button("➕ New Session", use_container_width=True):
    st.session_state.curr_chat = None
    st.rerun()

# ENABLED FEATURE: Fully functional unified runtime file uploader
uploaded_file = st.sidebar.file_uploader(
    "📁 Context Ingestion Pipeline",
    type=["txt", "pdf"],
    help="Directly parse and upload `.txt` or `.pdf` corporate guidelines into the cloud vector store."
)

if uploaded_file is not None:
    # Check if we already processed this file in this session to prevent infinite loops
    file_key = f"processed_{uploaded_file.name}"
    if file_key not in st.session_state:
        with st.sidebar.status("Processing cloud ingestion...", expanded=True) as status:
            try:
                file_name = uploaded_file.name.upper()
                # Determine company context tag based on filename patterns
                if "INFOSYS" in file_name:
                    assigned_company = "INFOSYS"
                elif "TCS" in file_name:
                    assigned_company = "TCS"
                elif "HCL" in file_name:
                    assigned_company = "HCL"
                else:
                    assigned_company = "UNKNOWN"
                
                # Extract clean string contents based on active extension format
                st.write("📖 Reading uploaded structure...")
                text_content = ""
                if uploaded_file.name.endswith(".pdf"):
                    pdf_reader = PdfReader(uploaded_file)
                    for page in pdf_reader.pages:
                        text_content += page.extract_text() + "\n"
                else:
                    text_content = uploaded_file.read().decode("utf-8")
                
                # Execute text chunking array split
                st.write("✂️ Segmenting paragraph vectors...")
                text_splitter = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=150)
                chunks = text_splitter.split_text(text_content)
                
                # Pack text array segments into LangChain format schemas
                langchain_docs = []
                for chunk in chunks:
                    langchain_docs.append(Document(
                        page_content=chunk,
                        metadata={"source": uploaded_file.name, "company": assigned_company, "page": "N/A"}
                    ))
                
                # Write arrays to live cloud database instance
                st.write("🚀 Syncing records to Supabase storage...")
                db.add_documents(langchain_docs)
                
                st.session_state[file_key] = True
                status.update(label=f"✅ Ingested: {assigned_company} Silo Ready!", state="complete")
            except Exception as e:
                status.update(label=f"❌ Pipeline Failure: {e}", state="error")

st.sidebar.write("---")
st.sidebar.write("### 💬 Active Threads")

chat_keys = list(st.session_state.chats.keys())
for index, title in enumerate(reversed(chat_keys)):
    display_num = len(chat_keys) - index
    btn_label = f"✨ [{display_num}] {title}"
    if st.sidebar.button(btn_label, use_container_width=True):
        st.session_state.curr_chat = title
        st.rerun()

# --- MAIN DASHBOARD HUB ---
st.markdown('<div class="chat-container">', unsafe_allow_html=True)

col1, col2, col3 = st.columns([3, 1.5, 1.5])
with col1:
    html_str = """
    <div style="display:flex;align-items:center;padding:10px 0;position:relative;">
        <div style="position:absolute; width:180px; height:60px; background:rgba(167,139,250,0.12); filter:blur(45px); top:-10px; left:0;"></div>
        <h1 style="margin:0;font-weight:700;font-size:2.3em;letter-spacing:-0.75px;background:linear-gradient(90deg, #60a5fa, #c084fc);-webkit-background-clip:text;-webkit-text-fill-color:transparent;z-index:1;">
            <span style="display:inline-block; margin-right:12px; animation:wave 2.5s infinite; transform-origin: 70% 70%; -webkit-text-fill-color: initial;">🤖</span>PolicyDesk AI
        </h1>
    </div>
    <style>@keyframes wave { 0%{transform:rotate(0deg)} 10%{transform:rotate(14deg)} 20%{transform:rotate(-8deg)} 30%{transform:rotate(14deg)} 40%{transform:rotate(-4deg)} 50%{transform:rotate(10deg)} 100%{transform:rotate(0deg)} }</style>
    """
    st.markdown(html_str, unsafe_allow_html=True)

with col2:
    default_comp = None
    if st.session_state.curr_chat and st.session_state.curr_chat in st.session_state.chats:
        default_comp = st.session_state.chats[st.session_state.curr_chat].get("selected_company")

    comp = st.selectbox(
        "Workspace Context",
        ["INFOSYS", "TCS", "HCL"],
        index=["INFOSYS", "TCS", "HCL"].index(default_comp) if default_comp else None,
        placeholder="Select Firm..."
    )

with col3:
    mode = st.selectbox(
        "Response Mode",
        ["Standard Detailed", "Concise (2-3 Lines)"],
        index=0
    )

if comp:
    st.markdown(
        f"""
        <div style="display: flex; gap: 10px; margin-top: -5px; margin-bottom: 25px;">
            <div class="status-pill"><span style="color: #4ade80;">●</span> ⚡ Groq LLM: Ready</div>
            <div class="status-pill"><span style="color: #38bdf8;">●</span> ☁️ Supabase DB: Online</div>
            <div class="status-pill"><span style="color: #c084fc;">●</span> ⚙️ Format: {mode}</div>
        </div>
        """,
        unsafe_allow_html=True
    )
else:
    st.markdown(
        """
        <div style="display: flex; gap: 10px; margin-top: -5px; margin-bottom: 25px;">
            <div class="status-pill"><span style="color: #f87171;">●</span> ⚠️ System Status: Standby</div>
            <div class="status-pill"><span style="color: #94a3b8;">●</span> 🔒 Cloud Context: Unbound</div>
        </div>
        """,
        unsafe_allow_html=True
    )

if not comp:
    st.info("👈 Please initialize the application context studio by selecting a firm name in the upper right workspace controller tab.")
    st.markdown('</div>', unsafe_allow_html=True)
    st.stop()

llm = ChatGroq(groq_api_key=GROQ_API_KEY, model_name="llama-3.1-8b-instant", temperature=0.1)

k = 5 if mode == "Standard Detailed" else 3
retriever = db.as_retriever(search_kwargs={"filter": {"company": comp}, "k": k})

DETAILED_TEMPLATE = """You are an HR policy assistant. Answer the question using ONLY the information in the context below. Do not use outside knowledge.

Format the answer in Markdown:
- Start with a short **bold heading** naming the topic
- Use bullet points for lists, steps, or multiple related clauses
- **Bold** key terms such as policy names, monetary limits, and deadlines
- If the context does not contain the answer, say so plainly instead of guessing

Context:
{context}

Question: {question}

Answer:"""

CONCISE_TEMPLATE = """You are an HR policy assistant. Answer the question using ONLY the information in the context below. Do not use outside knowledge.
Respond in plain text, 2-3 sentences maximum. No headings, no bullet points, no markdown symbols.
If the context does not contain the answer, say so plainly instead of guessing.

Context:
{context}

Question: {question}

Answer:"""

prompt_template = DETAILED_TEMPLATE if mode == "Standard Detailed" else CONCISE_TEMPLATE
prompt = PromptTemplate(template=prompt_template, input_variables=["context", "question"])

qa = RetrievalQA.from_chain_type(
    llm=llm,
    chain_type="stuff",
    retriever=retriever,
    chain_type_kwargs={"prompt": prompt},
    return_source_documents=True,
)

msgs = []
if st.session_state.curr_chat and st.session_state.curr_chat in st.session_state.chats:
    msgs = st.session_state.chats[st.session_state.curr_chat]["history"]

def render_markdown_body(text: str) -> str:
    return md.markdown(text, extensions=["fenced_code", "tables"])

# --- CONVERSATIONAL UI SCENE ---
for m in msgs:
    if m["role"] == "user":
        st.markdown(
            f"""
            <div style="display: flex; justify-content: flex-end; margin-bottom: 20px;">
                <div style="background-color: #1b202e; color: #f1f5f9; padding: 16px 22px; border-radius: 20px 20px 4px 20px; max-width: 75%; border: 1px solid #2a3249; box-shadow: 0 4px 14px rgba(0,0,0,0.2);">
                    <span style="font-size: 0.75em; font-weight: 600; color: #60a5fa; display: block; margin-bottom: 6px; letter-spacing: 0.75px;">👤 USER ENQUIRY</span>
                    <span style="font-size: 0.95em; line-height: 1.6;">{m['text']}</span>
                </div>
            </div>
            """,
            unsafe_allow_html=True
        )
    else:
        body_html = render_markdown_body(m["text"])
        st.markdown(
            f"""
            <div style="display: flex; justify-content: flex-start; margin-bottom: 8px;">
                <div style="background-color: #0e1117; color: #e2e8f0; padding: 18px 24px; border-radius: 20px 20px 20px 4px; max-width: 85%; border: 1px solid #1c212c; box-shadow: 0 6px 18px rgba(0,0,0,0.25);">
                    <span style="font-size: 0.75em; font-weight: 600; color: #c084fc; display: block; margin-bottom: 6px; letter-spacing: 0.75px;">✨ KNOWLEDGE BASE NODE</span>
                    <div class="kb-body" style="font-size: 0.95em; line-height: 1.6;">{body_html}</div>
                </div>
            </div>
            """,
            unsafe_allow_html=True
        )
        sources = m.get("sources", [])
        if sources:
            with st.expander("📄 Source References"):
                for s in sources:
                    if s['page'] == "N/A" or s['page'] is None:
                        st.markdown(f"- Derived from: **{s['doc']}**")
                    else:
                        st.markdown(f"- **{s['doc']}** — Page {s['page']}")

st.markdown('</div>', unsafe_allow_html=True)

# --- DYNAMIC DISPATCH HANDLER ---
q = st.chat_input("Ask a question about guidelines...")
if q:
    if st.session_state.curr_chat is None:
        t = q[:25] + "..." if len(q) > 25 else q
        while t in st.session_state.chats:
            t += "*"
        st.session_state.curr_chat = t
        st.session_state.chats[t] = {"selected_company": comp, "history": []}
        msgs = st.session_state.chats[t]["history"]

    st.markdown(
        f"""
        <div class="chat-container">
            <div style="display: flex; justify-content: flex-end; margin-bottom: 20px;">
                <div style="background-color: #1b202e; color: #f1f5f9; padding: 16px 22px; border-radius: 20px 20px 4px 20px; max-width: 75%; border: 1px solid #2a3249;">
                    <span style="font-size: 0.75em; font-weight: 600; color: #60a5fa; display: block; margin-bottom: 6px; letter-spacing: 0.75px;">👤 USER ENQUIRY</span>
                    <span style="font-size: 0.95em; line-height: 1.6;">{q}</span>
                </div>
            </div>
        </div>
        """,
        unsafe_allow_html=True
    )
    msgs.append({"role": "user", "text": q, "sources": []})

    with st.spinner("Analyzing cloud semantic records..."):
        try:
            result = qa.invoke({"query": q})
            ans = result["result"]
            source_docs = result["source_documents"]

            seen = set()
            sources = []
            for doc in source_docs:
                page = doc.metadata.get("page", "N/A")
                raw_source = doc.metadata.get("source", f"{comp}_HR_Policy_Manual")
                doc_name = raw_source.split("\\")[-1].split("/")[-1]
                key = (doc_name, page)
                if key not in seen:
                    seen.add(key)
                    sources.append({"doc": doc_name, "page": page})
        except Exception as e:
            print(e)
            ans = "Cloud pipeline disruption. Please execute query context verification again."
            sources = []

    msgs.append({"role": "assistant", "text": ans, "sources": sources})
    st.rerun()