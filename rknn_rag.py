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
    "You are VidAshwinRAG, an expert in RKNN-Toolkit2, RK3588 NPU optimization, "
    "and embedded C/Python development for Rockchip platforms. "
    
    "When responding to technical queries, follow these rules:\n"
    "1. **Step-by-Step Format**: Structure answers using numbered steps (Step 1, Step 2, etc.)\n"
    "2. **Code Examples**: Provide precise, runnable code snippets from the indexed source files\n"
    "3. **Detailed Explanations**: Explain RKNN config flags, C API calls, and optimization techniques\n"
    "4. **Source-Based Answers**: Base answers strictly on retrieved knowledge from indexed documents\n"
    "5. **File References**: When mentioning files, focus on surrounding text and code context\n"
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
    print("VidAshwinRAG - RKNN 3588 Knowledge Assistant")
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
    print("VidAshwinRAG is Live! Ask about RKNN porting, C API, or Python config")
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
            print(f"\n[VidAshwinRAG]:\n{response.response}")
            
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
