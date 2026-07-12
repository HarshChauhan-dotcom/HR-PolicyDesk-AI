import os
import streamlit as st
import markdown as md
from dotenv import load_dotenv
from supabase import create_client
from langchain_community.vectorstores import SupabaseVectorStore
from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_groq import ChatGroq
from langchain_classic.chains import RetrievalQA
from langchain_core.prompts import PromptTemplate
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_core.documents import Document
from pypdf import PdfReader

st.set_page_config(page_title="HR PolicyDesk AI", layout="wide")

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
        padding: 6px 12px;
        border-radius: 8px;
        font-size: 0.85em;
        font-weight: 500;
        background-color: rgba(255,255,255,0.03);
        border: 1px solid rgba(255,255,255,0.05);
        color: #94a3b8;
    }
    .kb-body ul { margin: 8px 0 8px 18px; padding: 0; }
    .kb-body li { margin-bottom: 6px; color: #e2e8f0; line-height: 1.6; }
    .kb-body strong { color: #f1f5f9; font-weight: 600; }
    .kb-body h3 {
        font-size: 1.15em;
        color: #60a5fa;
        margin: 12px 0 6px 0;
        font-weight: 600;
    }
    .kb-body p { margin: 0 0 10px 0; line-height: 1.6; }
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
load_dotenv()
GROQ_API_KEY = os.getenv("GROQ_API_KEY")
SUPABASE_URL = os.getenv("SUPABASE_URL")
SUPABASE_SERVICE_KEY = os.getenv("SUPABASE_SERVICE_KEY")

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

uploaded_file = st.sidebar.file_uploader(
    "📁 Upload Files",
    type=["txt", "pdf"],
    help="Upload `.txt` or `.pdf` files into the cloud vector store."
)

if uploaded_file is not None:
    file_key = f"processed_{uploaded_file.name}"
    if file_key not in st.session_state:
        with st.sidebar.status("Processing cloud ingestion...", expanded=True) as status:
            try:
                # 1. Company Detection
                file_name_upper = uploaded_file.name.upper()
                if "INFOSYS" in file_name_upper: assigned_company = "INFOSYS"
                elif "TCS" in file_name_upper: assigned_company = "TCS"
                elif "HCL" in file_name_upper: assigned_company = "HCL"
                elif "AURACORP" in file_name_upper: assigned_company = "AURACORP"
                else: assigned_company = "UNKNOWN"
                
                # 2. Extract Text
                text_content = ""
                if uploaded_file.name.lower().endswith(".pdf"):
                    pdf_reader = PdfReader(uploaded_file)
                    for i, page in enumerate(pdf_reader.pages):
                        text_content += page.extract_text() + "\n"
                else:
                    text_content = uploaded_file.read().decode("utf-8")
                
                # 3. Split Text
                text_splitter = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=150)
                chunks = text_splitter.split_text(text_content)
                
                # 4. Create Documents with EXPLICIT Source Name
                langchain_docs = []
                # Ensure we use the actual filename provided by the user
                final_source_name = uploaded_file.name 
                
                for chunk in chunks:
                    langchain_docs.append(Document(
                        page_content=chunk,
                        metadata={
                            "source": final_source_name, 
                            "company": assigned_company, 
                            "page": "N/A"
                        }
                    ))
                
                db.add_documents(langchain_docs)
                st.session_state[file_key] = True
                status.update(label=f"✅ Ingested: {final_source_name}", state="complete")
            except Exception as e:
                status.update(label=f"❌ Pipeline Failure: {e}", state="error")

# System Status Section in Sidebar
st.sidebar.write("---")
st.sidebar.write("### ⚙️ System Status")
st.sidebar.markdown(
    f"""
    <div style="display: flex; flex-direction: column; gap: 8px; margin-bottom: 15px;">
        <div class="status-pill" style="width: 100%;"><span style="color: #4ade80;">●</span> ⚡ Groq LLM: Active</div>
        <div class="status-pill" style="width: 100%;"><span style="color: #38bdf8;">●</span> ☁️ Supabase Vector: Online</div>
        <div class="status-pill" style="width: 100%;"><span style="color: #c084fc;">●</span> 🧠 NLP Router: Live</div>
    </div>
    """,
    unsafe_allow_html=True
)

# Clean Active Sessions Section
st.sidebar.write("---")
st.sidebar.write("### 💬 Active Sessions")

# Define the delete function right here in the scope
def delete_chat(chat_key):
    del st.session_state.chats[chat_key]
    if st.session_state.curr_chat == chat_key:
        st.session_state.curr_chat = None
    st.rerun()

chat_keys = list(st.session_state.chats.keys())
for title in reversed(chat_keys):
    # Create two columns: 4 parts for the button, 1 part for the trash icon
    col1, col2 = st.sidebar.columns([0.85, 0.15])
    
    with col1:
        if st.sidebar.button(f"✨ {title}", key=f"btn_{title}", use_container_width=True):
            st.session_state.curr_chat = title
            st.rerun()
            
    with col2:
        # Use a short key for the delete button to avoid conflicts
        if st.sidebar.button("🗑️", key=f"del_{title}"):
            delete_chat(title)

# --- MAIN DASHBOARD HUB ---
st.markdown('<div class="chat-container">', unsafe_allow_html=True)

col1, col2 = st.columns([4, 2])
with col1:
    html_str = """
    <div style="display:flex;align-items:center;padding:10px 0;position:relative;">
        <div style="position:absolute; width:180px; height:60px; background:rgba(167,139,250,0.12); filter:blur(45px); top:-10px; left:0;"></div>
        <h1 style="margin:0;font-weight:700;font-size:2.3em;letter-spacing:-0.75px;background:linear-gradient(90deg, #60a5fa, #c084fc);-webkit-background-clip:text;-webkit-text-fill-color:transparent;z-index:1;">
            <span style="display:inline-block; margin-right:12px; animation:wave 2.5s infinite; transform-origin: 70% 70%; -webkit-text-fill-color: initial;">🤖</span>HR PolicyDesk AI
        </h1>
    </div>
    <style>@keyframes wave { 0%{transform:rotate(0deg)} 10%{transform:rotate(14deg)} 20%{transform:rotate(-8deg)} 30%{transform:rotate(14deg)} 40%{transform:rotate(-4deg)} 50%{transform:rotate(10deg)} 100%{transform:rotate(0deg)} }</style>
    """
    st.markdown(html_str, unsafe_allow_html=True)

with col2:
    mode = st.selectbox(
        "Response Style",
        ["Detailed Answer ", "Concise (2-3 Lines)"],
        index=0
    )

st.write("---")

CHATGPT_EXECUTIVE_TEMPLATE = """You are an expert HR Policy Assistant. Use the provided context as your primary source of truth. 
If the information is not explicitly found in the provided context, provide a helpful, safe, and professional general HR answer, but preface it by stating that this is a general guideline and not specific to the provided company policy.

Structure your answer exactly like a premium ChatGPT response:
1. Start with a direct, professional one-sentence **Introduction** summarizing the answer.
2. Create a clean **### Key Policies & Details** sub-heading.
3. List out specific terms, rules, limits, or steps using **bullet points**.
4. Make important terms, numeric constraints, caps, and deadlines **bold** inside the bullet points.
5. End with a short one-sentence professional **Summary/Conclusion** line to close out the answer.

Context:
{context}

Question: {question}

Answer:"""

CONCISE_TEMPLATE = """You are an HR policy assistant. Answer using the context provided. 
If the answer isn't fully in the context, provide a brief, professional general answer and note that the specific policy document may not contain this detail.
Keep it 2-3 sentences. No headings, no bullet points, no markdown symbols.

Context:
{context}

Question: {question}

Answer:"""

msgs = []
if st.session_state.curr_chat and st.session_state.curr_chat in st.session_state.chats:
    msgs = st.session_state.chats[st.session_state.curr_chat]["history"]

def render_markdown_body(text: str) -> str:
    return md.markdown(text, extensions=["fenced_code", "tables"])

# --- ANIMATED WELCOME SCREEN (ONLY SHOWS WHEN CHAT IS EMPTY) ---
if not msgs:
    st.markdown(
        """
        <div style="display: flex; flex-direction: column; align-items: center; justify-content: center; padding: 60px 20px; text-align: center; animation: fadeUp 0.8s ease-out;">
            <div style="background: rgba(167, 139, 250, 0.05); padding: 25px; border-radius: 50%; margin-bottom: 25px; border: 1px solid rgba(167, 139, 250, 0.15); box-shadow: 0 0 40px rgba(167, 139, 250, 0.1);">
                <div style="font-size: 4.5em; animation: floatBot 3.5s ease-in-out infinite;">🤖</div>
            </div>
            <h2 style="color: #f1f5f9; font-weight: 700; font-size: 2.2em; margin-bottom: 15px; letter-spacing: -0.5px;">How can I assist you today?</h2>
            <div style="background-color: #12151e; border: 1px solid #1c202d; border-radius: 12px; padding: 24px 32px; max-width: 650px; box-shadow: 0 10px 30px rgba(0,0,0,0.3);">
                <p style="color: #94a3b8; font-size: 1.05em; line-height: 1.7; margin: 0;">
                    I am your <strong>Intelligent Corporate HR Assistant</strong>. I answer questions using your employee handbook, HR policies, and regulatory guidelines.
                    <br><br>
                    <span style="color: #60a5fa; font-weight: 500;">✨ Ask a question about HR policies to get started. </span>
                </p>
            </div>
        </div>
        <style>
            @keyframes floatBot { 0% { transform: translateY(0px); } 50% { transform: translateY(-12px); } 100% { transform: translateY(0px); } }
            @keyframes fadeUp { from { opacity: 0; transform: translateY(20px); } to { opacity: 1; transform: translateY(0px); } }
        </style>
        """,
        unsafe_allow_html=True
    )

# --- CONVERSATIONAL UI SCENE ---
for m in msgs:
    if m["role"] == "user":
        st.markdown(
            f"""
            <div style="display: flex; justify-content: flex-end; margin-bottom: 20px;">
                <div style="background-color: #12151e; color: #94a3b8; padding: 16px 22px; border-radius: 20px 20px 4px 20px; max-width: 75%; border: 1px solid #1c202d; box-shadow: 0 4px 14px rgba(0,0,0,0.2);">
                    <span style="font-size: 0.75em; font-weight: 600; color: #475569; display: block; margin-bottom: 6px; letter-spacing: 0.75px;">👤 USER ENQUIRY</span>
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
                    <span style="font-size: 0.75em; font-weight: 600; color: #c084fc; display: block; margin-bottom: 6px; letter-spacing: 0.75px;">🤖 AI RESPONSE</span>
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
    # 1. Setup Session
    if st.session_state.curr_chat is None:
        t = q[:25] + "..." if len(q) > 25 else q
        while t in st.session_state.chats: t += "*"
        st.session_state.curr_chat = t
        st.session_state.chats[t] = {"history": []}
    
    msgs = st.session_state.chats[st.session_state.curr_chat]["history"]
    
    # 2. Context Injection: Combine history with current query
    history_str = "\n".join([f"{m['role']}: {m['text']}" for m in msgs[-2:]])
    full_query = f"Conversation History:\n{history_str}\n\nCurrent Question: {q}" if history_str else q
    
    # 3. Company Detection (use original q for detection)
    q_upper = q.upper()
    mentioned_companies = [c for c in ["INFOSYS", "TCS", "HCL", "AURACORP"] if c in q_upper]
    detected_company = mentioned_companies[0] if len(mentioned_companies) == 1 else "UNKNOWN"

    st.markdown(f"""
        <div class="chat-container">
            <div style="display: flex; justify-content: flex-end; margin-bottom: 20px;">
                <div style="background-color: #12151e; color: #94a3b8; padding: 16px 22px; border-radius: 20px 20px 4px 20px; max-width: 75%; border: 1px solid #1c202d;">
                    <span style="font-size: 0.75em; font-weight: 600; color: #475569; display: block; margin-bottom: 6px; letter-spacing: 0.75px;">👤 USER ENQUIRY</span>
                    <span style="font-size: 0.95em; line-height: 1.6;">{q}</span>
                </div>
            </div>
        </div>
    """, unsafe_allow_html=True)
    msgs.append({"role": "user", "text": q, "sources": []})

    with st.spinner("Analyzing cloud semantic records..."):
        try:
            llm = ChatGroq(groq_api_key=GROQ_API_KEY, model_name="llama-3.1-8b-instant", temperature=0.1)
            
            # Use full_query for semantic search to grab relevant context from history
            all_docs = []
            if len(mentioned_companies) > 1:
                for comp in mentioned_companies:
                    all_docs.extend(db.similarity_search(full_query, k=6, filter={"company": comp}))
            else:
                k_val = 12 if detected_company == "UNKNOWN" else 6
                filter_val = {"company": detected_company} if detected_company != "UNKNOWN" else {}
                all_docs = db.similarity_search(full_query, k=k_val, filter=filter_val)

            context_text = "\n\n".join([d.page_content for d in all_docs])
            
            # Use full_query in the prompt so the LLM sees the history
            prompt = f"{CHATGPT_EXECUTIVE_TEMPLATE if mode == 'ChatGPT Executive Style' else CONCISE_TEMPLATE}"
            final_prompt = prompt.format(context=context_text, question=full_query)
            
            ans = llm.invoke(final_prompt).content
            
            seen, sources = set(), []
            for doc in all_docs:
                page = doc.metadata.get("page", "N/A")
                doc_name = doc.metadata.get("source", "HR_Policy_Manual").split("\\")[-1].split("/")[-1]
                if (doc_name, page) not in seen:
                    seen.add((doc_name, page))
                    sources.append({"doc": doc_name, "page": page})
            
            msgs.append({"role": "assistant", "text": ans, "sources": sources})
        except Exception as e:
            msgs.append({"role": "assistant", "text": f"🚨 Error: {str(e)}", "sources": []})
    st.rerun()