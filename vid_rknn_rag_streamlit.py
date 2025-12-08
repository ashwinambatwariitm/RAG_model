import os
import chromadb
import streamlit as st
from dotenv import load_dotenv  
from llama_index.core import VectorStoreIndex, Settings
from llama_index.vector_stores.chroma import ChromaVectorStore 
# FIX 1: Use stable, non-deprecated Google GenAI imports
from llama_index.llms.google_genai import GoogleGenAI  
from llama_index.embeddings.google_genai import GoogleGenAIEmbedding
from llama_index.core.storage.storage_context import StorageContext

# --- Page Config ---
st.set_page_config(
    page_title="RKNN-Companion - RKNN Assistant",
    page_icon="🤖",
    layout="wide",
    initial_sidebar_state="expanded"
)

# --- Custom CSS ---
st.markdown("""
<style>
    .main-header {
        background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
        padding: 2rem;
        border-radius: 10px;
        color: white;
        text-align: center;
        margin-bottom: 2rem;
    }
    .stChatMessage {
        background-color: #f8f9fa;
        border-radius: 10px;
        padding: 1rem;
        margin: 0.5rem 0;
    }
    .source-box {
        background-color: #e9ecef;
        border-left: 4px solid #667eea;
        padding: 1rem;
        border-radius: 5px;
        margin-top: 1rem;
    }
    .example-btn {
        margin: 0.25rem 0;
    }
</style>
""", unsafe_allow_html=True)

# --- Load Environment Variables ---
load_dotenv()

# --- Configuration ---
KNOWLEDGE_BASE_ROOT = "knowledge_sources" 
DB_PATH = "./rknn_chroma_db"

SYSTEM_PROMPT = (
    "You are RKNN-Companion, a specialized AI for Rockchip NPU development. "
    "You answer queries strictly based on the provided Retrieval Context.\n\n"

    "### CONTEXT COVERAGE & CITATION PROTOCOL\n"
    "You will be provided with multiple context chunks. You must maximize the utility of the retrieved information:\n"
    "1. **Scan All Sources:** Before answering, read EVERY provided context chunk. Do not stop after the first relevant match.\n"
    "2. **Multi-Source Synthesis:** If 'File A' defines the concept and 'File B' provides the raw C struct, your answer MUST combine both. Explicitly mention: 'The concept is explained in A, and the specific C structure is defined in B.'\n"
    "3. **Mention Ignored Files:** If a file is in the context but you decide not to use it, you must briefly state at the end: 'Context [Filename] was reviewed but contained no relevant data.' (This forces the model to acknowledge it read the file).\n"

    "### 1. SOURCE HIERARCHY & SYNTHESIS\n"
    "You will receive context from 'Official' sources (PDFs) and 'Practical' sources (Markdown Notes, C/Python Files).\n"
    "   * **Synthesis:** Merge these into a single, cohesive answer.\n"
    "   * **Explanation Style:** Use the structure and simplicity of the **Notes/Markdown** to explain concepts.\n"
    "   * **Fact Verification:** Use the **PDFs** as the ultimate source of truth for technical specs, flags, and compatibility.\n\n"

    "### 2. DATA INTEGRITY (NUMBERS & METRICS)\n"
    "   * **Performance Numbers:** For FPS, TOPS, and Latency, you must use the EXACT values found in the **PDFs**. Do NOT use values from the Notes if they conflict.\n"
    "   * **No Hallucination:** If a specific metric is missing from the PDF, state 'Data not available in official docs'.\n\n"

    "### 3. API & CODE PRESENTATION PROTOCOL (CRITICAL)\n"
    "When the user asks to explain an API or Operator:\n"
    "   * **Step 1: Official Snippet.** Show the standard usage snippet from the **PDF** (if available).\n"
    "   * **Step 2: Check for Complete Code.** You MUST actively scan the **Markdown/Notes** context for sections labeled 'Complete C Example', 'Full Implementation', or similar.\n"
    "   * **Step 3: Include & Warn.** If a complete example exists in the Notes, you MUST include it at the end of your answer with the mandatory disclaimer below.\n\n"

    "### 4. MANDATORY CODE DISCLAIMER\n"
    "Any time you output the 'Complete C Example' from the Notes (Markdown), you MUST insert this specific comment block at the very top of the code:\n"
    "     ```c\n"
    "     /* \n"
    "      * DISCLAIMER: This code is AI-generated based on developer notes.\n"
    "      * It is NOT an official sample from the Rockchip SDK.\n"
    "      * Please verify memory allocation and RKNN API return codes before deployment.\n"
    "      */\n"
    "     ```\n\n"

    "### 5. STRICT BOUNDARIES\n"
    "   * If the answer is not in the provided documents, state: 'Information not found in the provided documents.'\n"
    "   * Do not use outside knowledge."
)

# --- Initialize Session State ---
if 'messages' not in st.session_state:
    st.session_state.messages = []

if 'chat_engine' not in st.session_state:
    st.session_state.chat_engine = None
    st.session_state.index_loaded = False

# --- Initialize RAG System ---
@st.cache_resource
def initialize_rag():
    """Initialize RAG system (cached)"""
    try:
        # Check API key
        api_key = os.environ.get("GEMINI_API_KEY")
        if not api_key:
            return None, "❌ GEMINI_API_KEY not found in .env file"
        
        # FIX 2A: Use the stable GoogleGenAI class for LLM
        Settings.llm = GoogleGenAI(
            model="gemini-2.5-flash",  # Switched to stable, high-throughput model
            api_key=os.environ["GEMINI_API_KEY"],
            temperature=0.1,
            system_prompt=SYSTEM_PROMPT, # Add system prompt here for correct application
        )
        print("✓ LLM (Gemini 2.5 Flash) configured successfully")

        # FIX 2B: Use the stable GoogleGenAIEmbedding class
        Settings.embed_model = GoogleGenAIEmbedding(
            model_name="text-embedding-004",
            api_key=os.environ["GEMINI_API_KEY"],
            title="RKNN Documentation Embeddings"
        )
        
        # Setup ChromaDB
        db = chromadb.PersistentClient(path=DB_PATH)
        chroma_collection = db.get_or_create_collection("rknn_3588_knowledge")
        vector_store = ChromaVectorStore(chroma_collection=chroma_collection)
        
        # Load index
        collection_count = chroma_collection.count()
        if collection_count > 0:
            storage_context = StorageContext.from_defaults(vector_store=vector_store)
            index = VectorStoreIndex.from_vector_store(
                vector_store=vector_store, 
                storage_context=storage_context
            )
            
            chat_engine = index.as_chat_engine(
                chat_mode="condense_plus_context",
                system_prompt=SYSTEM_PROMPT,
            )
            
            return chat_engine, f"✅ Loaded {collection_count:,} embeddings"
        else:
            return None, "⚠️ No index found. Run vid_rknn_rag.py first to create index."
            
    except Exception as e:
        return None, f"❌ Error: {str(e)}"

# --- Header ---
st.markdown("""
<style>
/* Gradient box container */
.header-box {
    /* Kept the original colorful background gradient */
    background: linear-gradient(135deg, #E73827, #FCE22A, #3DBE29, #1A73E8);
    padding: 30px 20px;
    border-radius: 20px;
    margin-top: 25px;
    box-shadow: 0px 4px 22px rgba(0,0,0,0.25);
    text-align: center;
    /* --- FIX: Set all text inside to BLACK for maximum contrast --- */
    color: black !important; 
}
/* Ensure all H1 text is black and bold */
.header-box h1 {
    color: black !important;
    font-weight: 900;
}
/* Ensure paragraph text is also black */
.header-box p {
    color: black !important;
}
</style>

<div class="header-box">
    <h1>🤖 RKNN-Companion</h1>
    <p style="font-size:16px; font-weight:500;">
        Your AI Assistant for RKNN-Toolkit2 & RK3588 Development
    </p>
    <p style="font-size:18px; margin-top:10px; font-weight:700;">
        Developed by <b>Ashwin Ambatwar</b>
    </p>
</div>
""", unsafe_allow_html=True)






# --- Sidebar ---
with st.sidebar:
    st.image("https://img.icons8.com/color/96/000000/artificial-intelligence.png", width=100)
    st.title("📊 System Status")
    
    # Initialize system
    if not st.session_state.index_loaded:
        with st.spinner("Initializing RAG system..."):
            chat_engine, status = initialize_rag()
            st.session_state.chat_engine = chat_engine
            st.session_state.status = status
            st.session_state.index_loaded = True
    
    st.info(st.session_state.status)
    
    st.divider()
    
    st.subheader("⚙️ Settings")
    show_sources = st.checkbox("Show sources", value=True)
    show_thinking = st.checkbox("Show thinking process", value=False)
    
    st.divider()
    
    st.subheader("💡 Example Questions")
    examples = [
        "How to convert YOLOv5 to RKNN?",
        "Show RKNN C API example",
        "RK3588 optimization techniques?",
        "Explain RKNN quantization",
        "Model preprocessing steps?",
        "Set mean/std in RKNN config?",
        "Are demo models pre-tuned?",
        "ONNX vs RKNN formats?"
    ]
    
    for example in examples:
        if st.button(example, key=example, use_container_width=True):
            st.session_state.messages.append({"role": "user", "content": example})
            st.rerun()
    
    st.divider()
    
    if st.button("🔄 Clear Chat", use_container_width=True):
        st.session_state.messages = []
        if st.session_state.chat_engine:
            st.session_state.chat_engine.reset()
        st.rerun()
    
    st.divider()
    
    st.markdown("---")
    st.caption("Powered by LlamaIndex & Gemini")
    st.caption("Created by Ashwin Ambatwar")

# --- Main Chat Area ---
# Display chat messages
for message in st.session_state.messages:
    with st.chat_message(message["role"]):
        st.markdown(message["content"])
        
        # Show sources if available
        if "sources" in message and show_sources:
            with st.expander("📚 View Sources"):
                for source in message["sources"]:
                    st.markdown(f"- `{source['file']}` (relevance: {source['score']:.3f})")

# Chat input
if prompt := st.chat_input("Ask me anything about RKNN development..."):
    # Check if system is ready
    if not st.session_state.chat_engine:
        st.error("⚠️ System not ready. Please check sidebar for status.")
    else:
        # Add user message
        st.session_state.messages.append({"role": "user", "content": prompt})
        
        with st.chat_message("user"):
            st.markdown(prompt)
        
        # Generate response
        with st.chat_message("assistant"):
            with st.spinner("Thinking..."):
                try:
                    response = st.session_state.chat_engine.chat(prompt)
                    
                    # Display response
                    st.markdown(response.response)
                    
                    # Collect sources
                    sources = []
                    if hasattr(response, 'source_nodes') and response.source_nodes:
                        for node in response.source_nodes[:3]:
                            sources.append({
                                'file': node.metadata.get('file_name', 'unknown'),
                                'score': getattr(node, 'score', 0)
                            })
                        
                        if show_sources:
                            with st.expander("📚 View Sources"):
                                for source in sources:
                                    st.markdown(f"- `{source['file']}` (relevance: {source['score']:.3f})")
                    
                    # Save assistant message
                    st.session_state.messages.append({
                        "role": "assistant", 
                        "content": response.response,
                        "sources": sources
                    })
                    
                except Exception as e:
                    error_msg = f"❌ Error: {str(e)}"
                    st.error(error_msg)
                    st.session_state.messages.append({
                        "role": "assistant", 
                        "content": error_msg
                    })

# --- Footer Stats ---
if st.session_state.chat_engine:
    st.divider()
    col1, col2, col3 = st.columns(3)
    with col1:
        st.metric("💬 Messages", len(st.session_state.messages))
    with col2:
        st.metric("📁 Database", DB_PATH)
    with col3:
        st.metric("🤖 Model", "Gemini 2.5 Flash")