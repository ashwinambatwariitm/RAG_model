import os
import chromadb
from dotenv import load_dotenv  
from llama_index.core import VectorStoreIndex, SimpleDirectoryReader, Settings
from llama_index.vector_stores.chroma import ChromaVectorStore 
from llama_index.llms.gemini import Gemini
from llama_index.embeddings.gemini import GeminiEmbedding
from llama_index.core.node_parser import SentenceSplitter
from llama_index.core.storage.storage_context import StorageContext

# --- Load Environment Variables ---
load_dotenv() 

# --- CONFIGURATION ---
DB_PATH = "./rknn_chroma_db"

# PDF directories to index
PDF_SOURCES = [
    "knowledge_sources",  # Will scan recursively for PDFs
    # Add specific PDF folders if needed:
    # "knowledge_sources/pdf_docs",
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

print("✓ Models configured")

# --- Setup ChromaDB ---
db = chromadb.PersistentClient(path=DB_PATH)
chroma_collection = db.get_or_create_collection("rknn_3588_knowledge")
vector_store = ChromaVectorStore(chroma_collection=chroma_collection)

print(f"✓ ChromaDB connected: {chroma_collection.count():,} embeddings")

# --- Find PDF files ---
def find_pdf_files(directories):
    """Find all PDF files in given directories"""
    pdf_files = []
    
    for directory in directories:
        if not os.path.exists(directory):
            print(f"⚠️ Directory not found: {directory}")
            continue
        
        print(f"\n📂 Scanning: {directory}")
        for root, dirs, files in os.walk(directory):
            for file in files:
                if file.lower().endswith('.pdf'):
                    full_path = os.path.join(root, file)
                    pdf_files.append(full_path)
    
    return pdf_files

# --- Check if PDF already indexed ---
def get_indexed_pdfs():
    """Get list of already indexed PDF files"""
    try:
        existing = chroma_collection.get(include=['metadatas'])
        indexed_pdfs = set()
        
        if existing and existing['metadatas']:
            for metadata in existing['metadatas']:
                filename = metadata.get('file_name', '')
                if filename.lower().endswith('.pdf'):
                    indexed_pdfs.add(filename)
        
        return indexed_pdfs
    except Exception as e:
        print(f"⚠️ Could not retrieve indexed PDFs: {e}")
        return set()

# --- Test PDF loading ---
def test_pdf_loading(pdf_path):
    """Test if a PDF can be loaded properly"""
    try:
        print(f"\n🧪 Testing PDF: {os.path.basename(pdf_path)}")
        
        # Try loading with SimpleDirectoryReader
        docs = SimpleDirectoryReader(
            input_files=[pdf_path]
        ).load_data()
        
        if not docs:
            print(f"   ❌ No content extracted")
            return False
        
        text_content = docs[0].text
        print(f"   ✓ Extracted {len(text_content)} characters")
        print(f"   Preview: {text_content[:200]}...")
        return True
        
    except Exception as e:
        print(f"   ❌ Error: {e}")
        return False

# --- Add PDFs to index ---
def add_pdfs_to_index():
    """Find and add all PDFs to existing index"""
    print("\n" + "="*60)
    print("📑 PDF Indexer - Adding PDFs to Existing Index")
    print("="*60)
    
    # Find all PDFs
    pdf_files = find_pdf_files(PDF_SOURCES)
    print(f"\n✓ Found {len(pdf_files)} PDF files")
    
    if not pdf_files:
        print("⚠️ No PDF files found!")
        return
    
    # Show PDF list
    print(f"\n📑 PDF files found:")
    for i, pdf in enumerate(pdf_files[:10], 1):
        print(f"   {i}. {os.path.basename(pdf)}")
    if len(pdf_files) > 10:
        print(f"   ... and {len(pdf_files) - 10} more")
    
    # Check which are already indexed
    indexed_pdfs = get_indexed_pdfs()
    print(f"\n✓ Already indexed: {len(indexed_pdfs)} PDFs")
    
    # Filter new PDFs
    new_pdfs = []
    for pdf in pdf_files:
        filename = os.path.basename(pdf)
        if filename not in indexed_pdfs:
            new_pdfs.append(pdf)
    
    print(f"✓ New PDFs to index: {len(new_pdfs)}")
    
    if not new_pdfs:
        print("\n✅ All PDFs already indexed!")
        return
    
    # Test first PDF
    if new_pdfs:
        print(f"\n🧪 Testing PDF extraction...")
        if not test_pdf_loading(new_pdfs[0]):
            print("\n⚠️ PDF extraction might have issues.")
            print("   Make sure you have installed: pip install pypdf pypdfium2")
            response = input("Continue anyway? (y/n): ").strip().lower()
            if response != 'y':
                return
    
    # Confirm
    print(f"\n⚠️ This will add {len(new_pdfs)} PDFs to existing index")
    response = input("Continue? (y/n): ").strip().lower()
    
    if response != 'y':
        print("Cancelled.")
        return
    
    # Load PDFs
    print(f"\n📄 Loading {len(new_pdfs)} PDF files...")
    all_documents = []
    failed = []
    
    for i, pdf_path in enumerate(new_pdfs, 1):
        try:
            print(f"   [{i}/{len(new_pdfs)}] Loading: {os.path.basename(pdf_path)}")
            docs = SimpleDirectoryReader(
                input_files=[pdf_path]
            ).load_data()
            
            if docs and docs[0].text.strip():
                all_documents.extend(docs)
                print(f"      ✓ Extracted {len(docs[0].text)} characters")
            else:
                print(f"      ⚠️ No content extracted")
                failed.append(pdf_path)
                
        except Exception as e:
            print(f"      ❌ Error: {e}")
            failed.append(pdf_path)
    
    print(f"\n✓ Successfully loaded: {len(all_documents)} PDFs")
    if failed:
        print(f"⚠️ Failed to load: {len(failed)} PDFs")
        for f in failed[:5]:
            print(f"   - {os.path.basename(f)}")
    
    if not all_documents:
        print("\n❌ No PDFs could be loaded")
        return
    
    # Create chunks
    print(f"\n🔄 Creating chunks from PDFs...")
    text_splitter = SentenceSplitter(
        chunk_size=1024,
        chunk_overlap=200,
        paragraph_separator="\n\n",
    )
    
    nodes = text_splitter.get_nodes_from_documents(all_documents)
    print(f"✓ Created {len(nodes)} chunks")
    
    # Load existing index
    print(f"\n🔄 Loading existing index...")
    storage_context = StorageContext.from_defaults(vector_store=vector_store)
    index = VectorStoreIndex.from_vector_store(
        vector_store=vector_store,
        storage_context=storage_context
    )
    
    # Add to index
    print(f"\n🔄 Adding PDF chunks to index...")
    print(f"   This may take 10-20 minutes for {len(nodes)} chunks...")
    
    try:
        index.insert_nodes(nodes)
        
        new_count = chroma_collection.count()
        print(f"\n✅ Successfully added PDFs!")
        print(f"   New total: {new_count:,} embeddings")
        print(f"   Added: {len(nodes):,} chunks from {len(all_documents)} PDFs")
        
    except Exception as e:
        print(f"\n❌ Error: {e}")
        import traceback
        traceback.print_exc()

# --- Main ---
def main():
    print("\n" + "="*60)
    print("🚀 RKNN-Companion - PDF Indexer")
    print("="*60)
    
    current_count = chroma_collection.count()
    print(f"\n📊 Current database: {current_count:,} embeddings")
    
    if current_count == 0:
        print("\n⚠️ Database is empty!")
        print("   Run vid_rknn_rag.py first to create initial index")
        return
    
    add_pdfs_to_index()
    
    print("\n" + "="*60)
    print("✅ PDF indexing complete!")
    print("="*60)

if __name__ == "__main__":
    main()