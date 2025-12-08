import os
import chromadb
from dotenv import load_dotenv  
from llama_index.core import VectorStoreIndex, SimpleDirectoryReader, Settings
from llama_index.vector_stores.chroma import ChromaVectorStore 
# FIX 1: Use stable, non-deprecated Google GenAI imports
from llama_index.llms.google_genai import GoogleGenAI  
from llama_index.embeddings.google_genai import GoogleGenAIEmbedding
from llama_index.core.node_parser import SentenceSplitter
from llama_index.core.storage.storage_context import StorageContext

# --- Load Environment Variables ---
load_dotenv() 

# --- CONFIGURATION ---
DB_PATH = "./rknn_chroma_db"
KNOWLEDGE_BASE_ROOT = "knowledge_sources"

# --- Setup ---
if not os.environ.get("GEMINI_API_KEY"):
    raise ValueError("GEMINI_API_KEY not found in .env file")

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

# Settings.llm = Gemini(
#     model="models/gemini-2.0-flash-exp",
#     api_key=os.environ["GEMINI_API_KEY"],
#     temperature=0.1,
# )
# 
# Settings.embed_model = GeminiEmbedding(
#     model_name="models/text-embedding-004",
#     api_key=os.environ["GEMINI_API_KEY"],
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

db = chromadb.PersistentClient(path=DB_PATH)
chroma_collection = db.get_or_create_collection("rknn_3588_knowledge")
vector_store = ChromaVectorStore(chroma_collection=chroma_collection)

# --- Helper Functions ---
def get_indexed_files():
    """Get all indexed files with metadata"""
    try:
        existing = chroma_collection.get(include=['metadatas'])
        files_info = {}
        
        if existing and existing['metadatas']:
            for metadata in existing['metadatas']:
                filename = metadata.get('file_name', 'unknown')
                if filename not in files_info:
                    files_info[filename] = {
                        'count': 0,
                        'type': os.path.splitext(filename)[1]
                    }
                files_info[filename]['count'] += 1
        
        return files_info
    except Exception as e:
        print(f"❌ Error: {e}")
        return {}

def show_status():
    """Show current index status"""
    print("\n" + "="*60)
    print("📊 Index Status")
    print("="*60)
    
    count = chroma_collection.count()
    print(f"\n✓ Total embeddings: {count:,}")
    print(f"✓ Database location: {DB_PATH}")
    
    if count > 0:
        files_info = get_indexed_files()
        
        # Count by file type
        type_counts = {}
        for filename, info in files_info.items():
            ftype = info['type']
            if ftype not in type_counts:
                type_counts[ftype] = {'files': 0, 'chunks': 0}
            type_counts[ftype]['files'] += 1
            type_counts[ftype]['chunks'] += info['count']
        
        print(f"\n📑 Files by type:")
        for ftype, counts in sorted(type_counts.items()):
            print(f"   {ftype:8s}: {counts['files']:3d} files, {counts['chunks']:5d} chunks")
        
        print(f"\n📄 Total unique files: {len(files_info)}")
        
        # Show sample files
        print(f"\n📝 Sample indexed files:")
        for i, (filename, info) in enumerate(list(files_info.items())[:5], 1):
            print(f"   {i}. {filename} ({info['count']} chunks)")

def find_all_files(root_dir, extensions):
    """Find all files with given extensions"""
    found_files = {}
    
    if not os.path.exists(root_dir):
        return found_files
    
    for dirpath, dirnames, filenames in os.walk(root_dir):
        for filename in filenames:
            ext = os.path.splitext(filename)[1].lower()
            if ext in extensions:
                full_path = os.path.join(dirpath, filename)
                rel_path = os.path.relpath(dirpath, root_dir)
                if ext not in found_files:
                    found_files[ext] = []
                found_files[ext].append({
                    'name': filename,
                    'path': full_path,
                    'folder': rel_path
                })
    
    return found_files

def show_available_files():
    """Show all available files in knowledge base"""
    print("\n" + "="*60)
    print("📂 Available Files in Knowledge Base")
    print("="*60)
    
    extensions = ['.md', '.pdf', '.py', '.c', '.h', '.txt']
    found = find_all_files(KNOWLEDGE_BASE_ROOT, extensions)
    
    if not found:
        print(f"\n⚠️ No files found in {KNOWLEDGE_BASE_ROOT}")
        return
    
    indexed = get_indexed_files()
    
    for ext, files in sorted(found.items()):
        print(f"\n{ext} files: {len(files)}")
        for file_info in files[:10]:
            filename = file_info['name']
            status = "✓" if filename in indexed else "✗"
            print(f"   {status} {filename} ({file_info['folder']})")
        if len(files) > 10:
            print(f"   ... and {len(files) - 10} more")

def add_folder():
    """Add a new folder to index"""
    print("\n" + "="*60)
    print("➕ Add New Folder")
    print("="*60)
    
    folder_path = input("\nEnter folder path (relative to project root): ").strip()
    
    if not os.path.exists(folder_path):
        print(f"❌ Folder not found: {folder_path}")
        return
    
    print(f"\n📂 Scanning: {folder_path}")
    
    extensions = ['.md', '.pdf', '.py', '.c', '.h', '.txt']
    
    try:
        documents = SimpleDirectoryReader(
            input_dir=folder_path,
            required_exts=extensions,
            recursive=True
        ).load_data()
        
        print(f"✓ Found {len(documents)} documents")
        
        if not documents:
            print("⚠️ No compatible files found")
            return
        
        # Filter out already indexed
        indexed = get_indexed_files()
        new_docs = [d for d in documents if d.metadata.get('file_name') not in indexed]
        
        print(f"   - New: {len(new_docs)}")
        print(f"   - Already indexed: {len(documents) - len(new_docs)}")
        
        if not new_docs:
            print("\n✅ All files already indexed!")
            return
        
        # Show sample
        print(f"\n📄 Sample new files:")
        for i, doc in enumerate(new_docs[:5], 1):
            print(f"   {i}. {doc.metadata.get('file_name')}")
        
        response = input(f"\nAdd {len(new_docs)} files to index? (y/n): ").strip().lower()
        if response != 'y':
            return
        
        # Create chunks
        print(f"\n🔄 Creating chunks...")
        splitter = SentenceSplitter(chunk_size=1024, chunk_overlap=200)
        nodes = splitter.get_nodes_from_documents(new_docs)
        print(f"✓ Created {len(nodes)} chunks")
        
        # Add to index
        print(f"\n🔄 Adding to index (this may take several minutes)...")
        storage_context = StorageContext.from_defaults(vector_store=vector_store)
        index = VectorStoreIndex.from_vector_store(
            vector_store=vector_store,
            storage_context=storage_context
        )
        index.insert_nodes(nodes)
        
        print(f"\n✅ Successfully added {len(nodes)} chunks!")
        print(f"   New total: {chroma_collection.count():,} embeddings")
        
    except Exception as e:
        print(f"\n❌ Error: {e}")
        import traceback
        traceback.print_exc()

def add_specific_files():
    """Add specific files by pattern"""
    print("\n" + "="*60)
    print("➕ Add Specific Files")
    print("="*60)
    
    file_type = input("\nFile type to add (md/pdf/py/c/h/txt): ").strip().lower()
    folder = input("Folder path (or press Enter for all): ").strip()
    
    if not folder:
        folder = KNOWLEDGE_BASE_ROOT
    
    if not os.path.exists(folder):
        print(f"❌ Folder not found: {folder}")
        return
    
    # Find files
    ext = f".{file_type}"
    found = find_all_files(folder, [ext])
    
    if ext not in found or not found[ext]:
        print(f"\n⚠️ No {ext} files found in {folder}")
        return
    
    files = found[ext]
    indexed = get_indexed_files()
    new_files = [f for f in files if f['name'] not in indexed]
    
    print(f"\n✓ Found {len(files)} {ext} files")
    print(f"   - New: {len(new_files)}")
    print(f"   - Already indexed: {len(files) - len(new_files)}")
    
    if not new_files:
        print("\n✅ All files already indexed!")
        return
    
    # Show files
    print(f"\n📄 New {ext} files:")
    for i, f in enumerate(new_files[:20], 1):
        print(f"   {i}. {f['name']}")
    if len(new_files) > 20:
        print(f"   ... and {len(new_files) - 20} more")
    
    response = input(f"\nAdd {len(new_files)} files? (y/n): ").strip().lower()
    if response != 'y':
        return
    
    # Load files
    print(f"\n📄 Loading files...")
    file_paths = [f['path'] for f in new_files]
    
    try:
        documents = SimpleDirectoryReader(
            input_files=file_paths
        ).load_data()
        
        print(f"✓ Loaded {len(documents)} documents")
        
        # Create chunks
        print(f"\n🔄 Creating chunks...")
        splitter = SentenceSplitter(chunk_size=1024, chunk_overlap=200)
        nodes = splitter.get_nodes_from_documents(documents)
        print(f"✓ Created {len(nodes)} chunks")
        
        # Add to index
        print(f"\n🔄 Adding to index...")
        storage_context = StorageContext.from_defaults(vector_store=vector_store)
        index = VectorStoreIndex.from_vector_store(
            vector_store=vector_store,
            storage_context=storage_context
        )
        index.insert_nodes(nodes)
        
        print(f"\n✅ Successfully added!")
        print(f"   New total: {chroma_collection.count():,} embeddings")
        
    except Exception as e:
        print(f"\n❌ Error: {e}")
        import traceback
        traceback.print_exc()

def verify_pdfs():
    """Verify PDF indexing"""
    print("\n" + "="*60)
    print("🔍 PDF Verification")
    print("="*60)
    
    # Find all PDFs
    found = find_all_files(KNOWLEDGE_BASE_ROOT, ['.pdf'])
    
    if '.pdf' not in found:
        print("\n⚠️ No PDF files found")
        return
    
    pdfs = found['.pdf']
    indexed = get_indexed_files()
    
    indexed_pdfs = [f for f in pdfs if f['name'] in indexed]
    missing_pdfs = [f for f in pdfs if f['name'] not in indexed]
    
    print(f"\n📊 PDF Status:")
    print(f"   Total PDFs: {len(pdfs)}")
    print(f"   ✓ Indexed: {len(indexed_pdfs)}")
    print(f"   ✗ Not indexed: {len(missing_pdfs)}")
    
    if indexed_pdfs:
        print(f"\n✓ Indexed PDFs:")
        for f in indexed_pdfs[:5]:
            chunks = indexed[f['name']]['count']
            print(f"   - {f['name']} ({chunks} chunks)")
    
    if missing_pdfs:
        print(f"\n✗ Missing PDFs:")
        for f in missing_pdfs[:5]:
            print(f"   - {f['name']}")
        
        if len(missing_pdfs) > 5:
            print(f"   ... and {len(missing_pdfs) - 5} more")
        
        response = input(f"\nAdd missing {len(missing_pdfs)} PDFs? (y/n): ").strip().lower()
        if response == 'y':
            add_specific_files()

# --- Main Menu ---
def main_menu():
    """Display main menu"""
    while True:
        print("\n" + "="*60)
        print("🤖 RKNN-Companion - Index Manager")
        print("="*60)
        print("\n1. Show index status")
        print("2. Show available files")
        print("3. Add new folder (e.g., rknpu_api_ref_md)")
        print("4. Add specific file types (md/pdf/py/etc.)")
        print("5. Verify PDF indexing")
        print("6. Launch Gradio GUI")
        print("7. Launch Streamlit GUI")
        print("8. Exit")
        
        choice = input("\nSelect option (1-8): ").strip()
        
        if choice == '1':
            show_status()
        elif choice == '2':
            show_available_files()
        elif choice == '3':
            add_folder()
        elif choice == '4':
            add_specific_files()
        elif choice == '5':
            verify_pdfs()
        elif choice == '6':
            print("\n🚀 Launching Gradio GUI...")
            os.system("python vid_rknn_rag_gui.py")
        elif choice == '7':
            print("\n🚀 Launching Streamlit GUI...")
            os.system("streamlit run vid_rknn_rag_streamlit.py")
        elif choice == '8':
            print("\n👋 Goodbye!")
            break
        else:
            print("\n⚠️ Invalid option")

if __name__ == "__main__":
    main_menu()