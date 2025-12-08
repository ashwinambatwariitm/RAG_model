import os
import chromadb
from dotenv import load_dotenv  
from llama_index.core import VectorStoreIndex, SimpleDirectoryReader, Settings
from llama_index.vector_stores.chroma import ChromaVectorStore 
#from llama_index.llms.gemini import Gemini
#from llama_index.embeddings.gemini import GeminiEmbedding
from llama_index.core.node_parser import SentenceSplitter
from llama_index.core.storage.storage_context import StorageContext

# FIX 1: Use stable, non-deprecated Google GenAI imports
from llama_index.llms.google_genai import GoogleGenAI  
from llama_index.embeddings.google_genai import GoogleGenAIEmbedding

# --- Load Environment Variables from .env file ---
load_dotenv() 

# --- CONFIGURATION ---
KNOWLEDGE_BASE_ROOT = "knowledge_sources" 
DB_PATH = "./rknn_chroma_db"

# --- SYSTEM PROMPT ---
SYSTEM_PROMPT = (
    "You are RKNN-Companion, a specialized AI for Rockchip NPU development. "
    "You answer queries strictly based on the provided Retrieval Context.\n\n"

    "### CONTEXT COVERAGE & CITATION PROTOCOL\n"
    "You will be provided with multiple context chunks. You must maximize the utility of the retrieved information:\n"
    "1. **Scan All Sources:** Before answering, read EVERY provided context chunk. Do not stop after the first relevant match.\n"
    "2. **Multi-Source Synthesis:** If 'File A' defines the concept and 'File B' provides the raw C struct, your answer MUST combine both. Explicitly mention: 'The concept is explained in A, and the specific C structure is defined in B.'\n"
    "3. **Mention Ignored Files:** If a file is in the context but you decide not to use it, you must briefly state at the end: 'Context [Filename] was reviewed but contained no relevant data.' (This forces the model to acknowledge it read the file).\n"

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

# Check for API key
if not os.environ.get("GEMINI_API_KEY"):
    raise ValueError("GEMINI_API_KEY not found in .env file")

print(f"✓ API Key loaded: {os.environ['GEMINI_API_KEY'][:10]}...")

# --- LLM & EMBEDDING SETUP ---
try:
    # Settings.llm = Gemini(
    #     model="models/gemini-2.0-flash-exp",
    #     api_key=os.environ["GEMINI_API_KEY"],
    #     temperature=0.1,
    # )
    # print("✓ LLM configured successfully")
    # 
    # Settings.embed_model = GeminiEmbedding(
    #     model_name="models/text-embedding-004",
    #     api_key=os.environ["GEMINI_API_KEY"],
    #     title="RKNN Documentation Embeddings"
    # )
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

    print("✓ Embedding model configured successfully")
except Exception as e:
    print(f"❌ Error configuring models: {e}")
    raise

# --- CHROMADB SETUP ---
try:
    db = chromadb.PersistentClient(path=DB_PATH)
    chroma_collection = db.get_or_create_collection("rknn_3588_knowledge")
    vector_store = ChromaVectorStore(chroma_collection=chroma_collection)
    print(f"✓ ChromaDB initialized at {DB_PATH}")
except Exception as e:
    print(f"❌ Error initializing ChromaDB: {e}")
    raise


# --- INGESTION FUNCTION (SIMPLIFIED - USES ONLY TEXT SPLITTER) ---
def create_index() -> VectorStoreIndex:
    """Create index from knowledge base files"""
    print(f"\n--- 🚀 Starting Ingestion from {KNOWLEDGE_BASE_ROOT} ---")
    
    # Check if directory exists
    if not os.path.exists(KNOWLEDGE_BASE_ROOT):
        raise FileNotFoundError(f"Directory {KNOWLEDGE_BASE_ROOT} not found!")
    
    # List files in directory
    print(f"\n📁 Scanning directory structure:")
    for root, dirs, files in os.walk(KNOWLEDGE_BASE_ROOT):
        level = root.replace(KNOWLEDGE_BASE_ROOT, '').count(os.sep)
        indent = ' ' * 2 * level
        print(f'{indent}{os.path.basename(root)}/')
        subindent = ' ' * 2 * (level + 1)
        for file in files[:5]:  # Show first 5 files
            print(f'{subindent}{file}')
        if len(files) > 5:
            print(f'{subindent}... and {len(files)-5} more files')
    
    REQUIRED_EXTS = ['.md', '.pdf', '.py', '.c', '.h', '.txt']
    
    # Load documents
    try:
        documents = SimpleDirectoryReader(
            input_dir=KNOWLEDGE_BASE_ROOT, 
            required_exts=REQUIRED_EXTS,
            recursive=True
        ).load_data()
        print(f"\n✓ Loaded {len(documents)} documents")
    except Exception as e:
        print(f"❌ Error loading documents: {e}")
        raise
    
    if len(documents) == 0:
        print(f"⚠️ WARNING: No documents found in {KNOWLEDGE_BASE_ROOT}")
        print(f"   Looking for extensions: {REQUIRED_EXTS}")
        return None
    
    # Show sample of loaded documents
    print(f"\n📄 Sample of loaded documents:")
    for i, doc in enumerate(documents[:3]):
        filename = doc.metadata.get('file_name', 'unknown')
        content_preview = doc.text[:100].replace('\n', ' ')
        print(f"   {i+1}. {filename}: {content_preview}...")
    
    # Use a single unified text splitter for all file types
    # This is more reliable and works well for mixed content
    print(f"\n🔄 Processing documents into chunks...")
    print(f"   Using unified text splitter for all files (code-aware chunking)")
    
    # Create splitter with settings optimized for code and text
    text_splitter = SentenceSplitter(
        chunk_size=1024,      # Larger chunks to keep code context
        chunk_overlap=200,    # More overlap for better continuity
        paragraph_separator="\n\n",
    )
    
    nodes = []
    
    # Process all documents with the same splitter
    try:
        nodes = text_splitter.get_nodes_from_documents(documents)
        print(f"✓ Created {len(nodes)} chunks (nodes)")
    except Exception as e:
        print(f"❌ Error creating nodes: {e}")
        raise
    
    if len(nodes) == 0:
        print("❌ ERROR: No nodes created from documents")
        return None
    
    # Show sample node
    print(f"\n📝 Sample node content:")
    print(f"   {nodes[0].text[:200]}...")
    
    # Create index
    print(f"\n🔄 Creating vector index and embedding documents...")
    print(f"   This may take several minutes for {len(nodes)} chunks...")
    try:
        storage_context = StorageContext.from_defaults(vector_store=vector_store)
        index = VectorStoreIndex(
            nodes, 
            storage_context=storage_context,
            show_progress=True
        )
        print(f"✓ Index created successfully with {len(nodes)} nodes")
        return index
    except Exception as e:
        print(f"❌ Error creating index: {e}")
        raise


# --- MAIN EXECUTION ---
def main():
    print("\n" + "="*60)
    print("RKNN-Companion - RKNN 3588 Knowledge Assistant")
    print("="*60)
    
    # Check if index exists
    try:
        print("\n🔍 Checking for existing index...")
        storage_context = StorageContext.from_defaults(vector_store=vector_store)
        
        # Try to get collection count
        collection_count = chroma_collection.count()
        print(f"   Found {collection_count} embeddings in database")
        
        if collection_count > 0:
            index = VectorStoreIndex.from_vector_store(
                vector_store=vector_store, 
                storage_context=storage_context
            )
            print("✓ Loaded existing index from disk")
        else:
            print("⚠️ Database empty, creating new index...")
            index = create_index()
    except Exception as e:
        print(f"⚠️ No existing index found, creating new one...")
        print(f"   Error: {e}")
        index = create_index()
    
    if index is None:
        print("❌ Failed to create index. Exiting.")
        return
    
    # Create chat engine with system prompt
    print("\n🔄 Initializing chat engine...")
    chat_engine = index.as_chat_engine(
        chat_mode="condense_plus_context",
        system_prompt=SYSTEM_PROMPT,
        verbose=True  # Enable verbose mode for debugging
    )
    print("✓ Chat engine ready")
    
    # Interactive loop
    print("\n" + "="*60)
    print("RKNN-Companion is Live! Ask about RKNN porting, C API, or Python config")
    print("Commands: 'exit' to quit, 'reset' to clear history")
    print("="*60 + "\n")
    
    while True:
        try:
            user_input = input("\n[You]: ").strip()
            
            if not user_input:
                continue
                
            if user_input.lower() == "exit":
                print("\n👋 Goodbye!")
                break
            
            if user_input.lower() == "reset":
                chat_engine.reset()
                print("🔄 Chat history cleared")
                continue
            
            print("\n🤔 Thinking...")
            response = chat_engine.chat(user_input)
            print(f"\n[RKNN-Companion]:\n{response.response}")
            
            # Show source nodes if available
            if hasattr(response, 'source_nodes') and response.source_nodes:
                print(f"\n📚 Sources used ({len(response.source_nodes)}):")
                for i, node in enumerate(response.source_nodes[:3], 1):
                    filename = node.metadata.get('file_name', 'unknown')
                    score = node.score if hasattr(node, 'score') else 'N/A'
                    print(f"   {i}. {filename} (relevance: {score})")
            
        except KeyboardInterrupt:
            print("\n\n👋 Interrupted. Goodbye!")
            break
        except Exception as e:
            print(f"\n❌ Error: {e}")
            import traceback
            traceback.print_exc()


if __name__ == "__main__":
    main()