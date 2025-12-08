import os
import chromadb
import gradio as gr
from dotenv import load_dotenv  
from llama_index.core import VectorStoreIndex, SimpleDirectoryReader, Settings
from llama_index.vector_stores.chroma import ChromaVectorStore 
from llama_index.llms.google_genai import GoogleGenAI  
from llama_index.embeddings.google_genai import GoogleGenAIEmbedding
from llama_index.core.node_parser import SentenceSplitter
from llama_index.core.storage.storage_context import StorageContext

# --- Load Environment Variables ---
load_dotenv() 

# --- CONFIGURATION ---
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

# Check API key
if not os.environ.get("GEMINI_API_KEY"):
    raise ValueError("GEMINI_API_KEY not found in .env file")

# Configure LLM
Settings.llm = GoogleGenAI(
    model="gemini-2.5-flash",
    api_key=os.environ["GEMINI_API_KEY"],
    temperature=0.1,
    system_prompt=SYSTEM_PROMPT,
)
print("✓ LLM (Gemini 2.5 Flash) configured successfully")

# Embeddings
Settings.embed_model = GoogleGenAIEmbedding(
    model_name="text-embedding-004",
    api_key=os.environ["GEMINI_API_KEY"],
    title="RKNN Documentation Embeddings"
)

# --- Setup ChromaDB ---
db = chromadb.PersistentClient(path=DB_PATH)
chroma_collection = db.get_or_create_collection("rknn_3588_knowledge")
vector_store = ChromaVectorStore(chroma_collection=chroma_collection)

# --- Load or Create Index ---
def initialize_index():
    try:
        collection_count = chroma_collection.count()
        if collection_count > 0:
            storage_context = StorageContext.from_defaults(vector_store=vector_store)
            index = VectorStoreIndex.from_vector_store(
                vector_store=vector_store, 
                storage_context=storage_context
            )
            return index, f"✓ Loaded {collection_count} embeddings from database"
        else:
            return None, "⚠️ No index found. Run indexing script first."
    except Exception as e:
        return None, f"❌ Error loading index: {e}"

index, status_msg = initialize_index()
print(status_msg)

if index:
    chat_engine = index.as_chat_engine(
        chat_mode="condense_plus_context",
        system_prompt=SYSTEM_PROMPT,
        verbose=False
    )
else:
    chat_engine = None

# --- Gradio Chat Handler ---
def respond(message, history):
    if not chat_engine:
        return "⚠️ Index not loaded. Please run vid_rknn_rag.py first."

    try:
        response = chat_engine.chat(message)
        answer = response.response

        if hasattr(response, 'source_nodes') and response.source_nodes:
            sources = "\n\n---\n**📚 Sources:**\n"
            for i, node in enumerate(response.source_nodes[:3], 1):
                filename = node.metadata.get('file_name', 'unknown')
                score = getattr(node, 'score', 'N/A')
                sources += f"{i}. `{filename}` (score: {score:.3f})\n"
            answer += sources

        return answer
    except Exception as e:
        return f"❌ Error: {str(e)}"

def reset_chat():
    if chat_engine:
        chat_engine.reset()
    return []

# --- Example Questions ---
examples = [
    "How do I convert a YOLOv5 model to RKNN format?",
    "Show me an example of using the RKNN C API for inference",
    "What are the optimization techniques for RK3588 NPU?",
    "Explain the quantization process in RKNN-Toolkit2",
    "How do I set mean/std values in RKNN config?",
    "Difference between .onnx and .rknn formats?",
]

# --- Gradio 4.x Interface ---
demo = gr.Blocks(
    title="RKNN-Companion - RKNN Assistant",
)

# Apply theme (Gradio 4.x)
demo.theme = gr.themes.Soft(
    primary_hue="blue",
    secondary_hue="slate"
)

# Load custom CSS (Gradio 4.x)
with demo:
    # Inject custom CSS
    gr.HTML("""
        <style>
            .gradio-container { max-width: 1200px !important; }
            #chatbot { height: 600px !important; }
            .header {
                text-align: center;
                padding: 20px;
                background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
                color: white;
                border-radius: 10px;
                margin-bottom: 20px;
            }
        </style>
    """)


with demo:

    gr.HTML("""
        <div class="header">
            <h1>🤖 RKNN-Companion</h1>
            <p>Your AI Assistant for RKNN-Toolkit2 & RK3588 Development</p>
        </div>
    """)

    with gr.Row():
        with gr.Column(scale=3):
            chatbot = gr.Chatbot(
                elem_id="chatbot",
                label="Chat with RKNN-Companion",
                height=600,
            )

            msg = gr.Textbox(
                placeholder="Ask me anything about RKNN...",
                show_label=False,
            )

            submit = gr.Button("Send", variant="primary")
            clear = gr.Button("🔄 Clear Chat")

        with gr.Column(scale=1):
            gr.Markdown("### 📖 Quick Info")
            gr.Markdown(f"""
            **Status:** {status_msg}  
            **Database:** `{DB_PATH}`  
            **Model:** Gemini 2.5 Flash  
            **Documents:** {chroma_collection.count() if index else 0}
            """)

            gr.Markdown("### 💡 Example Questions")
            for q in examples:
                gr.Button(q).click(lambda x=q: x, None, msg)

    # Event Handlers
    submit.click(respond, [msg, chatbot], chatbot).then(lambda: "", None, msg)
    msg.submit(respond, [msg, chatbot], chatbot).then(lambda: "", None, msg)
    clear.click(reset_chat, None, chatbot)

# --- Launch ---
if __name__ == "__main__":
    print("\n" + "="*60)
    print("🚀 Starting RKNN-Companion Web Interface...")
    print("="*60)

    demo.launch(
        server_name="0.0.0.0",
        server_port=7860,
        share=True,
        show_error=True,
        inbrowser=True
    )
