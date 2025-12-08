#!/usr/bin/env python3
"""
Quick file removal from ChromaDB
Usage: python quick_remove.py "filename.md"
"""

import sys
import chromadb

DB_PATH = "./rknn_chroma_db"

if len(sys.argv) < 2:
    print("Usage: python quick_remove.py 'filename.md'")
    print("   or: python quick_remove.py --list")
    sys.exit(1)

# Setup
db = chromadb.PersistentClient(path=DB_PATH)
collection = db.get_or_create_collection("rknn_3588_knowledge")

# List files
if sys.argv[1] == '--list':
    print("\n📁 Indexed files:")
    print("-"*60)
    
    existing = collection.get(include=['metadatas'])
    files = {}
    
    if existing and existing['metadatas']:
        for metadata in existing['metadatas']:
            filename = metadata.get('file_name', 'unknown')
            files[filename] = files.get(filename, 0) + 1
    
    for idx, (filename, count) in enumerate(sorted(files.items()), 1):
        print(f"{idx:3d}. {filename:50s} ({count:4d} chunks)")
    
    print(f"\nTotal: {len(files)} unique files, {collection.count():,} chunks")
    sys.exit(0)

# Remove file
filename_to_remove = sys.argv[1]

print(f"\n🔍 Searching for: {filename_to_remove}")

existing = collection.get(include=['metadatas'])
ids_to_delete = []

if existing and existing['metadatas'] and existing['ids']:
    for idx, metadata in enumerate(existing['metadatas']):
        if metadata.get('file_name') == filename_to_remove:
            ids_to_delete.append(existing['ids'][idx])

if not ids_to_delete:
    print(f"❌ File not found: {filename_to_remove}")
    print("\nTip: Use --list to see all files")
    sys.exit(1)

print(f"✓ Found {len(ids_to_delete)} chunks")
print(f"\n⚠️  About to delete: {filename_to_remove}")
print(f"   Chunks: {len(ids_to_delete)}")

response = input("\nConfirm? (yes/no): ").strip().lower()

if response == 'yes':
    collection.delete(ids=ids_to_delete)
    print(f"\n✅ Deleted {len(ids_to_delete)} chunks")
    print(f"   Remaining: {collection.count():,} embeddings")
else:
    print("❌ Cancelled")