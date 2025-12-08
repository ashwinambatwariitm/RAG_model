# Remove File from Database Guide

## 🎯 Your Situation

You accidentally added a file that shouldn't be in your database. You have 3 options:

## ⚡ Quick Method (Recommended)

### Option 1: Use the Quick Remove Script

```bash
# List all files in database
python quick_remove.py --list

# Remove specific file
python quick_remove.py "filename.md"
```

**Example:**
```bash
# See all files
python quick_remove.py --list

# Output shows:
#   1. correct_file.md                (150 chunks)
#   2. wrong_file.md                  (75 chunks)  ← This one!
#   3. another_file.md                (200 chunks)

# Remove the wrong file
python quick_remove.py "wrong_file.md"

# Confirm with: yes
```

**Time:** 5-10 seconds ⚡

---

## 🎨 Interactive Method (User-Friendly)

### Option 2: Use the Interactive Remover

```bash
python remove_file_from_db.py
```

**What it does:**
1. Shows all indexed files with chunk counts
2. Lets you choose removal method:
   - By exact filename
   - By pattern (e.g., all files containing "test")
   - By number from list
3. Confirms before deleting
4. Shows before/after statistics

**Example Session:**
```
📊 Current Database Status:
   Total embeddings: 15,422

📁 Indexed files (65 unique files):
  1. api_reference.md                        (250 chunks)
  2. wrong_test_file.md                      (75 chunks)  ← Remove this
  3. yolo_example.md                         (180 chunks)

Options:
  1. Remove file by exact name
  2. Remove files by pattern
  3. Remove file by number
  4. Exit

Select option: 3
Enter file number: 2

⚠️  About to delete:
   File: wrong_test_file.md
   Chunks: 75

Are you sure? (yes/no): yes

✅ Successfully deleted!
   Remaining embeddings: 15,347
```

**Time:** 30 seconds (interactive)

---

## 🔄 Complete Rebuild (Nuclear Option)

### Option 3: Delete Database and Recreate

**When to use:**
- Multiple wrong files
- Major reorganization needed
- Database corruption

```bash
# Backup first (optional)
cp -r rknn_chroma_db/ rknn_chroma_db_backup/

# Delete database
rm -rf rknn_chroma_db/

# Remove the wrong file from source
rm knowledge_sources/path/to/wrong_file.md

# Recreate database
python vid_rknn_rag.py
```

**Time:** 15-30 minutes (full reindex)

---

## 📊 Method Comparison

| Method | Time | Difficulty | Best For |
|--------|------|------------|----------|
| Quick Remove | 5-10 sec | Easy | Single file, know exact name |
| Interactive | 30 sec | Very Easy | Browsing/selecting from list |
| Full Rebuild | 15-30 min | Easy | Multiple files, reorganization |

---

## 🔍 Step-by-Step: Remove Wrong File

### Step 1: Identify the File

```bash
# List all files
python quick_remove.py --list
```

Or check your file system:
```bash
# See what's in knowledge_sources
find knowledge_sources -name "*.md" | sort
```

### Step 2: Remove from Database

**Quick way:**
```bash
python quick_remove.py "wrong_file.md"
# Type: yes
```

**Interactive way:**
```bash
python remove_file_from_db.py
# Select option 3 (by number)
# Enter the number of the wrong file
# Type: yes
```

### Step 3: Verify Removal

```bash
# Check database status
python manage_index.py
# Select option 1: Show index status

# Or quick check
python quick_remove.py --list
# The wrong file should not appear
```

### Step 4: Remove from File System (Optional)

```bash
# Also delete the actual file so it doesn't get re-indexed
rm knowledge_sources/path/to/wrong_file.md

# Or move it elsewhere
mv knowledge_sources/wrong_file.md ~/backup/
```

---

## 💡 Common Scenarios

### Scenario 1: Remove Test Files

```bash
# Remove all files with "test" in name
python remove_file_from_db.py
# Select option 2: Remove by pattern
# Enter pattern: test
# Confirm: yes
```

### Scenario 2: Remove Specific File Type

```bash
# Remove all .txt files (if they shouldn't be there)
python remove_file_from_db.py
# Select option 2: Remove by pattern
# Enter pattern: .txt
# Confirm: yes
```

### Scenario 3: Remove Multiple Specific Files

```bash
# Run quick_remove multiple times
python quick_remove.py "file1.md"
python quick_remove.py "file2.md"
python quick_remove.py "file3.md"
```

Or use interactive mode and repeat.

---

## 🛡️ Safety Features

Both scripts have built-in safety:

✅ **Shows what will be deleted before deletion**
✅ **Requires explicit 'yes' confirmation**
✅ **Shows chunk count before deletion**
✅ **Displays before/after statistics**
✅ **Only deletes from database, not source files**

---

## ⚠️ Important Notes

### Database vs Source Files

**The scripts only remove from database:**
- ✅ Removes embeddings/chunks
- ✅ Removes from search results
- ❌ Does NOT delete the actual file

**To prevent re-indexing:**
After removing from database, also:
```bash
# Delete or move the source file
rm knowledge_sources/wrong_file.md
# Or
mv knowledge_sources/wrong_file.md ~/backups/
```

### No Undo

**Once deleted from database, you cannot undo!**

To re-add a file:
```bash
python manage_index.py
# Select option 3: Add new folder
# Or run full reindex
```

---

## 🧪 Test Before Production

If unsure, test on a copy:

```bash
# Create backup
cp -r rknn_chroma_db/ rknn_chroma_db_test/

# Edit scripts to use test database
# Change DB_PATH = "./rknn_chroma_db_test"

# Test removal
python quick_remove.py "test_file.md"

# If successful, run on real database
# Change DB_PATH back to "./rknn_chroma_db"
python quick_remove.py "test_file.md"
```

---

## 📋 Quick Reference Commands

```bash
# List all files in database
python quick_remove.py --list

# Remove specific file (fast)
python quick_remove.py "filename.md"

# Interactive removal (user-friendly)
python remove_file_from_db.py

# Check database status
python manage_index.py  # Option 1

# Full rebuild (if needed)
rm -rf rknn_chroma_db/ && python vid_rknn_rag.py
```

---

## ✅ Verification Checklist

After removal:

- [ ] Run `python quick_remove.py --list` - file not in list
- [ ] Run `python manage_index.py` → Option 1 - check count decreased
- [ ] Test GUI - file not referenced in answers
- [ ] Remove source file from `knowledge_sources/`
- [ ] Optional: Restart GUI to clear cache

---

## 🆘 Troubleshooting

### Issue: "File not found"

**Possible reasons:**
- Typo in filename (case-sensitive!)
- File already removed
- Different filename in database vs disk

**Solution:**
```bash
python quick_remove.py --list  # See exact names
```

### Issue: Script errors

**Solution:**
```bash
# Ensure ChromaDB is accessible
python -c "import chromadb; print('OK')"

# Check database exists
ls -la rknn_chroma_db/
```

### Issue: File reappears

**Reason:** Source file still in `knowledge_sources/`

**Solution:**
```bash
# Remove source file too
rm knowledge_sources/path/to/file.md
```

---

## 🎯 Recommended Workflow

```bash
# 1. List files to find wrong one
python quick_remove.py --list

# 2. Remove from database
python quick_remove.py "wrong_file.md"

# 3. Remove source file
rm knowledge_sources/wrong_file.md

# 4. Verify
python quick_remove.py --list

# 5. Restart GUI (if running)
# Ctrl+C, then:
python vid_rknn_rag_gui.py
```

Done! 