#!/usr/bin/env python3
"""
Add a single file to the database
Usage: python add_single_file.py path/to/file.md
"""

import sys
import os
import chromadb
from dotenv import load_dotenv
from llama_index.core import VectorStoreIndex, SimpleDirectoryReader, Settings
from llama_index.vector_stores.chroma import ChromaVectorStore
from llama_index.llms.google_genai import GoogleGenAI
from llama_index.embeddings.google_genai import GoogleGenAIEmbedding
from llama_index.core.node_parser import SentenceSplitter
from llama_index.core.storage.storage_context import StorageContext

# Load environment
load_dotenv()

# Configuration
DB_PATH = "./rknn_chroma_db"

# Check usage
if len(sys.argv) < 2:
    print("Usage: python add_single_file.py <file_path>")
    print("\nExamples:")
    print("  python add_single_file.py knowledge_sources/myfile.md")
    print("  python add_single_file.py knowledge_sources/docs/api.pdf")
    sys.exit(1)

file_path = sys.argv[1]

# Validate file exists
if not os.path.exists(file_path):
    print(f"❌ File not found: {file_path}")
    sys.exit(1)

print("="*60)
print("➕ Add Single File to Database")
print("="*60)
print(f"\n📄 File: {file_path}")

# Check API key
if not os.environ.get("GEMINI_API_KEY"):
    print("❌ GEMINI_API_KEY not found in .env file")
    sys.exit(1)

# Setup models
Settings.llm = GoogleGenAI(
    model="gemini-2.0-flash-exp",
    api_key=os.environ["GEMINI_API_KEY"],
    temperature=0.1,
)

Settings.embed_model = GoogleGenAIEmbedding(
    model_name="text-embedding-004",
    api_key=os.environ["GEMINI_API_KEY"],
)

# Setup ChromaDB
db = chromadb.PersistentClient(path=DB_PATH)
chroma_collection = db.get_or_create_collection("rknn_3588_knowledge")
vector_store = ChromaVectorStore(chroma_collection=chroma_collection)

current_count = chroma_collection.count()
print(f"📊 Current database: {current_count:,} embeddings")

# Check if file already indexed
def is_file_indexed(filename):
    try:
        existing = chroma_collection.get(include=['metadatas'])
        if existing and existing['metadatas']:
            for metadata in existing['metadatas']:
                if metadata.get('file_name') == filename:
                    return True
        return False
    except:
        return False

filename = os.path.basename(file_path)

if is_file_indexed(filename):
    print(f"\n⚠️  Warning: '{filename}' is already in database!")
    print("   Recommendation: Remove it first using quick_remove.py")
    response = input("\n❓ Continue anyway (will create duplicates)? (yes/no): ").strip().lower()
    if response != 'yes':
        print("❌ Cancelled")
        sys.exit(0)

# Load the file
print(f"\n📄 Loading file...")
try:
    documents = SimpleDirectoryReader(
        input_files=[file_path]
    ).load_data()
    
    if not documents:
        print("❌ No content could be extracted from file")
        sys.exit(1)
    
    doc = documents[0]
    content_length = len(doc.text)
    print(f"✓ Loaded: {content_length} characters")
    
    # Show preview
    preview = doc.text[:200].replace('\n', ' ')
    print(f"   Preview: {preview}...")
    
except Exception as e:
    print(f"❌ Error loading file: {e}")
    sys.exit(1)

# Create chunks
print(f"\n🔄 Creating chunks...")
text_splitter = SentenceSplitter(
    chunk_size=1024,
    chunk_overlap=200,
    paragraph_separator="\n\n",
)

nodes = text_splitter.get_nodes_from_documents(documents)
print(f"✓ Created {len(nodes)} chunks")

if len(nodes) == 0:
    print("❌ No chunks created")
    sys.exit(1)

# Show sample chunk
print(f"\n📝 Sample chunk:")
print(f"   {nodes[0].text[:150]}...")

# Confirm
print(f"\n⚠️  About to add:")
print(f"   File: {filename}")
print(f"   Size: {content_length} characters")
print(f"   Chunks: {len(nodes)}")

response = input("\n❓ Proceed? (yes/no): ").strip().lower()

if response != 'yes':
    print("❌ Cancelled")
    sys.exit(0)

# Add to database
print(f"\n🔄 Adding to database...")
print(f"   This may take 1-2 minutes...")

try:
    # Load existing index
    storage_context = StorageContext.from_defaults(vector_store=vector_store)
    index = VectorStoreIndex.from_vector_store(
        vector_store=vector_store,
        storage_context=storage_context
    )
    
    # Insert new nodes
    index.insert_nodes(nodes)
    
    # Verify
    new_count = chroma_collection.count()
    added = new_count - current_count
    
    print(f"\n✅ Successfully added!")
    print(f"   Previous count: {current_count:,}")
    print(f"   New count: {new_count:,}")
    print(f"   Added: {added} chunks")
    
    print(f"\n🎉 File '{filename}' is now indexed and searchable!")
    
except Exception as e:
    print(f"\n❌ Error adding to database: {e}")
    import traceback
    traceback.print_exc()
    sys.exit(1)