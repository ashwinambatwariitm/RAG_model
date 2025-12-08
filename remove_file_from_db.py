import os
import chromadb
from dotenv import load_dotenv

# --- Load Environment Variables ---
load_dotenv()

# --- Configuration ---
DB_PATH = "./rknn_chroma_db"

# --- Setup ChromaDB ---
db = chromadb.PersistentClient(path=DB_PATH)
chroma_collection = db.get_or_create_collection("rknn_3588_knowledge")

print("="*60)
print("🗑️  Remove File from Database")
print("="*60)

# --- Get all indexed files ---
def get_indexed_files_with_ids():
    """Get all indexed files with their IDs"""
    try:
        existing = chroma_collection.get(include=['metadatas'])
        
        files_dict = {}
        
        if existing and existing['metadatas'] and existing['ids']:
            for idx, metadata in enumerate(existing['metadatas']):
                filename = metadata.get('file_name', 'unknown')
                doc_id = existing['ids'][idx]
                
                if filename not in files_dict:
                    files_dict[filename] = {
                        'ids': [],
                        'count': 0
                    }
                
                files_dict[filename]['ids'].append(doc_id)
                files_dict[filename]['count'] += 1
        
        return files_dict
    except Exception as e:
        print(f"❌ Error: {e}")
        return {}

# --- Show indexed files ---
def show_indexed_files():
    """Display all indexed files"""
    print(f"\n📊 Current Database Status:")
    print(f"   Total embeddings: {chroma_collection.count():,}")
    
    files_dict = get_indexed_files_with_ids()
    
    if not files_dict:
        print("\n⚠️ No files found in database")
        return None
    
    print(f"\n📁 Indexed files ({len(files_dict)} unique files):")
    print("-"*60)
    
    # Sort by filename
    sorted_files = sorted(files_dict.items())
    
    for idx, (filename, info) in enumerate(sorted_files, 1):
        print(f"{idx:3d}. {filename:50s} ({info['count']:4d} chunks)")
    
    return files_dict

# --- Remove file by name ---
def remove_file_by_name(filename, files_dict):
    """Remove a specific file from database"""
    
    if filename not in files_dict:
        print(f"\n❌ File not found: {filename}")
        return False
    
    file_info = files_dict[filename]
    chunk_count = file_info['count']
    ids_to_delete = file_info['ids']
    
    print(f"\n⚠️  About to delete:")
    print(f"   File: {filename}")
    print(f"   Chunks: {chunk_count}")
    print(f"   IDs: {len(ids_to_delete)}")
    
    confirm = input("\n❓ Are you sure? (yes/no): ").strip().lower()
    
    if confirm != 'yes':
        print("❌ Cancelled")
        return False
    
    try:
        # Delete all chunks for this file
        print(f"\n🗑️  Deleting {len(ids_to_delete)} chunks...")
        chroma_collection.delete(ids=ids_to_delete)
        
        # Verify deletion
        remaining = chroma_collection.count()
        print(f"\n✅ Successfully deleted!")
        print(f"   Remaining embeddings: {remaining:,}")
        print(f"   Deleted: {chunk_count} chunks")
        
        return True
        
    except Exception as e:
        print(f"\n❌ Error during deletion: {e}")
        return False

# --- Remove file by pattern ---
def remove_files_by_pattern(pattern, files_dict):
    """Remove files matching a pattern"""
    
    matching_files = [f for f in files_dict.keys() if pattern.lower() in f.lower()]
    
    if not matching_files:
        print(f"\n❌ No files match pattern: {pattern}")
        return False
    
    print(f"\n📁 Files matching '{pattern}':")
    for idx, filename in enumerate(matching_files, 1):
        print(f"   {idx}. {filename} ({files_dict[filename]['count']} chunks)")
    
    confirm = input(f"\n❓ Delete all {len(matching_files)} files? (yes/no): ").strip().lower()
    
    if confirm != 'yes':
        print("❌ Cancelled")
        return False
    
    total_deleted = 0
    for filename in matching_files:
        ids_to_delete = files_dict[filename]['ids']
        try:
            chroma_collection.delete(ids=ids_to_delete)
            total_deleted += len(ids_to_delete)
            print(f"   ✓ Deleted: {filename}")
        except Exception as e:
            print(f"   ✗ Error deleting {filename}: {e}")
    
    print(f"\n✅ Deleted {total_deleted} chunks from {len(matching_files)} files")
    print(f"   Remaining embeddings: {chroma_collection.count():,}")
    
    return True

# --- Interactive removal ---
def interactive_remove():
    """Interactive file removal"""
    
    files_dict = show_indexed_files()
    
    if not files_dict:
        return
    
    print("\n" + "="*60)
    print("Options:")
    print("  1. Remove file by exact name")
    print("  2. Remove files by pattern (partial match)")
    print("  3. Remove file by number (from list above)")
    print("  4. Exit")
    print("="*60)
    
    choice = input("\nSelect option (1-4): ").strip()
    
    if choice == '1':
        filename = input("\nEnter exact filename to remove: ").strip()
        remove_file_by_name(filename, files_dict)
        
    elif choice == '2':
        pattern = input("\nEnter pattern to match (e.g., 'test', '.pdf'): ").strip()
        remove_files_by_pattern(pattern, files_dict)
        
    elif choice == '3':
        try:
            num = int(input("\nEnter file number: ").strip())
            sorted_files = sorted(files_dict.items())
            
            if 1 <= num <= len(sorted_files):
                filename = sorted_files[num - 1][0]
                remove_file_by_name(filename, files_dict)
            else:
                print("❌ Invalid number")
        except ValueError:
            print("❌ Invalid input")
            
    elif choice == '4':
        print("\n👋 Exiting...")
        return
    
    else:
        print("\n❌ Invalid option")

# --- Main ---
def main():
    print(f"\n📂 Database: {DB_PATH}")
    print(f"📊 Current size: {chroma_collection.count():,} embeddings")
    
    if chroma_collection.count() == 0:
        print("\n⚠️ Database is empty!")
        return
    
    while True:
        print("\n" + "="*60)
        interactive_remove()
        
        # Ask if want to continue
        cont = input("\n❓ Remove another file? (y/n): ").strip().lower()
        if cont != 'y':
            break
    
    print("\n" + "="*60)
    print("✅ Done!")
    print("="*60)
    
    # Show final status
    print(f"\n📊 Final Database Status:")
    print(f"   Total embeddings: {chroma_collection.count():,}")

if __name__ == "__main__":
    main()