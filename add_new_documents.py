import os
import chromadb
from dotenv import load_dotenv  
from llama_index.core import VectorStoreIndex, SimpleDirectoryReader, Settings
from llama_index.vector_stores.chroma import ChromaVectorStore 
from llama_index.llms.gemini import Gemini
from llama_index.embeddings.gemini import GeminiEmbedding
from llama_index.core.node_parser import SentenceSplitter
from llama_index.core.storage.storage_context import StorageContext
from llama_index.core import Document

# --- Load Environment Variables ---
load_dotenv() 

# --- CONFIGURATION ---
KNOWLEDGE_BASE_ROOT = "knowledge_sources" 
DB_PATH = "./rknn_chroma_db"

# New folders/files to add
NEW_SOURCES = [
    "knowledge_sources/rknpu_api_ref_md",  # Your new markdown folder
    # Add more paths as needed
]

# Check API key
if not os.environ.get("GEMINI_API_KEY"):
    raise ValueError("GEMINI_API_KEY not found in .env file")

print(f"✓ API Key loaded")

# --- Setup LLM & Embeddings ---
Settings.llm = Gemini(
    model="models/gemini-2.0-flash-exp",
    api_key=os.environ["GEMINI_API_KEY"],
    temperature=0.1,
)

Settings.embed_model = GeminiEmbedding(
    model_name="models/text-embedding-004",
    api_key=os.environ["GEMINI_API_KEY"],
)

print("✓ LLM and Embedding models configured")

# --- Setup ChromaDB ---
db = chromadb.PersistentClient(path=DB_PATH)
chroma_collection = db.get_or_create_collection("rknn_3588_knowledge")
vector_store = ChromaVectorStore(chroma_collection=chroma_collection)

print(f"✓ ChromaDB initialized at {DB_PATH}")
print(f"✓ Current database size: {chroma_collection.count():,} embeddings")

# --- Track indexed files ---
def get_indexed_files():
    """Get list of already indexed files from metadata"""
    try:
        # Get all existing documents
        existing = chroma_collection.get(include=['metadatas'])
        indexed_files = set()
        
        if existing and existing['metadatas']:
            for metadata in existing['metadatas']:
                if 'file_name' in metadata:
                    indexed_files.add(metadata['file_name'])
        
        return indexed_files
    except Exception as e:
        print(f"⚠️ Could not retrieve indexed files: {e}")
        return set()

# --- Add new documents ---
def add_new_documents(source_paths, force_reindex=False):
    """
    Add new documents to existing index
    
    Args:
        source_paths: List of paths to add (folders or files)
        force_reindex: If True, reindex even if files exist
    """
    print("\n" + "="*60)
    print("📂 Adding New Documents to Existing Index")
    print("="*60)
    
    # Get already indexed files
    if not force_reindex:
        indexed_files = get_indexed_files()
        print(f"\n✓ Found {len(indexed_files)} already indexed files")
    else:
        indexed_files = set()
        print("\n⚠️ Force reindex mode: Will reindex all files")
    
    # Supported extensions
    REQUIRED_EXTS = ['.md', '.pdf', '.py', '.c', '.h', '.txt']
    
    all_new_documents = []
    
    # Process each source path
    for source_path in source_paths:
        print(f"\n📁 Processing: {source_path}")
        
        if not os.path.exists(source_path):
            print(f"   ⚠️ Path not found: {source_path}")
            continue
        
        # Check if it's a file or directory
        if os.path.isfile(source_path):
            # Single file
            try:
                docs = SimpleDirectoryReader(
                    input_files=[source_path]
                ).load_data()
                all_new_documents.extend(docs)
                print(f"   ✓ Loaded file: {os.path.basename(source_path)}")
            except Exception as e:
                print(f"   ❌ Error loading {source_path}: {e}")
        else:
            # Directory
            try:
                docs = SimpleDirectoryReader(
                    input_dir=source_path,
                    required_exts=REQUIRED_EXTS,
                    recursive=True
                ).load_data()
                all_new_documents.extend(docs)
                print(f"   ✓ Loaded {len(docs)} documents from directory")
            except Exception as e:
                print(f"   ❌ Error loading directory {source_path}: {e}")
    
    if not all_new_documents:
        print("\n⚠️ No documents found to add")
        return
    
    print(f"\n✓ Total documents loaded: {len(all_new_documents)}")
    
    # Filter out already indexed files (unless force_reindex)
    if not force_reindex:
        new_documents = []
        skipped = 0
        
        for doc in all_new_documents:
            filename = doc.metadata.get('file_name', '')
            if filename not in indexed_files:
                new_documents.append(doc)
            else:
                skipped += 1
        
        print(f"   - New documents to index: {len(new_documents)}")
        print(f"   - Already indexed (skipped): {skipped}")
        
        if not new_documents:
            print("\n✅ All documents already indexed!")
            return
    else:
        new_documents = all_new_documents
    
    # Show sample of new documents
    print(f"\n📄 Sample of new documents:")
    for i, doc in enumerate(new_documents[:3]):
        filename = doc.metadata.get('file_name', 'unknown')
        content_preview = doc.text[:80].replace('\n', ' ')
        print(f"   {i+1}. {filename}: {content_preview}...")
    
    # Create text splitter
    print(f"\n🔄 Creating chunks from {len(new_documents)} new documents...")
    text_splitter = SentenceSplitter(
        chunk_size=1024,
        chunk_overlap=200,
        paragraph_separator="\n\n",
    )
    
    nodes = text_splitter.get_nodes_from_documents(new_documents)
    print(f"✓ Created {len(nodes)} new chunks")
    
    if len(nodes) == 0:
        print("❌ No chunks created")
        return
    
    # Load existing index
    print(f"\n🔄 Loading existing index...")
    storage_context = StorageContext.from_defaults(vector_store=vector_store)
    index = VectorStoreIndex.from_vector_store(
        vector_store=vector_store,
        storage_context=storage_context
    )
    print(f"✓ Existing index loaded")
    
    # Add new nodes to existing index
    print(f"\n🔄 Adding {len(nodes)} new chunks to index...")
    print(f"   This may take several minutes...")
    
    try:
        # Insert nodes into the existing index
        index.insert_nodes(nodes)
        
        # Verify
        new_count = chroma_collection.count()
        print(f"\n✅ Successfully added new documents!")
        print(f"   Previous count: {chroma_collection.count() - len(nodes):,}")
        print(f"   New count: {new_count:,}")
        print(f"   Added: {len(nodes):,} chunks")
        
    except Exception as e:
        print(f"\n❌ Error adding documents: {e}")
        import traceback
        traceback.print_exc()

# --- Main execution ---
def main():
    print("\n" + "="*60)
    print("🚀 RKNN-Companion - Incremental Document Indexer")
    print("="*60)
    
    # Check current database status
    current_count = chroma_collection.count()
    print(f"\n📊 Current database status:")
    print(f"   Location: {DB_PATH}")
    print(f"   Size: {current_count:,} embeddings")
    
    if current_count == 0:
        print("\n⚠️ Database is empty!")
        print("   Consider running vid_rknn_rag.py to create initial index")
        return
    
    # Show sources to be added
    print(f"\n📂 Sources to add:")
    for path in NEW_SOURCES:
        exists = "✓" if os.path.exists(path) else "✗"
        print(f"   {exists} {path}")
    
    # Confirm
    print(f"\n⚠️ This will ADD to existing index (not replace)")
    response = input("Continue? (y/n): ").strip().lower()
    
    if response != 'y':
        print("Cancelled.")
        return
    
    # Add new documents
    add_new_documents(NEW_SOURCES, force_reindex=False)
    
    print("\n" + "="*60)
    print("✅ Incremental indexing complete!")
    print("="*60)
    print("\nYou can now run your GUI:")
    print("  python vid_rknn_rag_gui.py")
    print("  streamlit run vid_rknn_rag_streamlit.py")

if __name__ == "__main__":
    main()