import os
from dotenv import load_dotenv
from langchain_chroma import Chroma
from langchain_ollama import OllamaEmbeddings

load_dotenv(dotenv_path="agent/.env")

# Grabs configuration from your .env file
OLLAMA_EMBEDDING_MODEL = os.getenv("OLLAMA_EMBEDDING_MODEL")
OLLAMA_BASE_URL = os.getenv("OLLAMA_BASE_URL")
CHROMA_PERSIST_DIR = os.getenv("CHROMA_PERSIST_DIR")

print("==================================================")
print("       CHROMA DB VECTOR STORE ANALYTICS           ")
print("==================================================")


# --- SECTION 1: DISK SPACE CALCULATION ---
print("\n[1/3] Calculating Physical Disk Space...")
if os.path.exists(CHROMA_PERSIST_DIR):
    total_bytes = 0
    file_breakdown = {}

    for root, dirs, files in os.walk(CHROMA_PERSIST_DIR):
        for f in files:
            fp = os.path.join(root, f)
            f_size = os.path.getsize(fp)
            total_bytes += f_size
            file_breakdown[f] = f_size

    total_mb = total_bytes / (1024 * 1024)
    print(f"Total Folder Location: '{CHROMA_PERSIST_DIR}'")
    print(f"Total Directory Size : {total_mb:.2f} MB")
    print(f"Storage File Breakdown:")
    for name, sz in file_breakdown.items():
        print(f"  - {name}: {sz / (1024 * 1024):.2f} MB")
else:
    print(f"Error: The directory '{CHROMA_PERSIST_DIR}' does not exist.")


# --- SECTION 2: CHROMA CONNECTION & METRICS ---
print("\n[2/3] Connecting to Chroma and Reading Metrics...")

try:
    # 1. Access the underlying native client
    vectorstore = Chroma(
        persist_directory=CHROMA_PERSIST_DIR,
        embedding_function=OllamaEmbeddings(
            model=OLLAMA_EMBEDDING_MODEL,
            base_url=OLLAMA_BASE_URL
        )
    )
    client = vectorstore._client
    
    # 2. List all collections physically present in the DB directory
    all_collections = client.list_collections()
    
    print("Found Collections in Database:")
    active_collection_obj = None
    
    for col in all_collections:
        col_count = col.count()
        print(f"  - Name: '{col.name}' | Total Chunks/Vectors: {col_count}")
        
        # Keep track of the first collection that actually has data
        if col_count > 0 and active_collection_obj is None:
            active_collection_obj = col

    # 3. Select the correct collection to inspect
    if active_collection_obj:
        print(f"\nSwitching inspection target to populated collection: '{active_collection_obj.name}'")
        # Re-initialize vectorstore targeting the discovered collection
        vectorstore = Chroma(
            persist_directory=CHROMA_PERSIST_DIR,
            collection_name=active_collection_obj.name,
            embedding_function=OllamaEmbeddings(
                model=OLLAMA_EMBEDDING_MODEL,
                base_url=OLLAMA_BASE_URL
            )
        )
        collection_name = active_collection_obj.name
        total_chunks = active_collection_obj.count()
    else:
        # Fallback to defaults if everything is completely empty
        collection_name = vectorstore._collection.name
        total_chunks = vectorstore._collection.count()
        print(f"\n[Warning] No populated collections found. Sticking to default.")

    print(f"\nActive Target Collection : {collection_name}")
    print(f"Total Vectors/Chunks: {total_chunks}")

except Exception as e:
    print(f"Error fetching collection metrics: {e}")


# --- SECTION 3: CHUNK INSPECTION ---
print("\n[3/3] Inspecting Sample Chunks...")
try:
    # Query a sample of records out of the database
    # Tip: increase limit if you want to inspect more chunks
    db_data = vectorstore.get(limit=10, include=["documents", "metadatas"])
    documents = db_data.get("documents", [])
    metadatas = db_data.get("metadatas", []) or []

    if not documents:
        print("Database connection succeeded, but it contains no records!")
    else:
        print(f"Showing a sample of {len(documents)} stored chunks:")

        for i, text in enumerate(documents):
            char_count = len(text)
            word_count = len(text.split())

            # Safe metadata parsing in case metadata list or dictionary item is None
            meta = metadatas[i] if (metadatas and i < len(metadatas)) else None
            source_file = meta.get('source', 'Unknown File Source') if meta else 'No Metadata Available'

            # Format text snippet nicely
            clean_text = text.replace('\n', ' ').strip()
            snippet = clean_text[:80] + "..." if len(clean_text) > 80 else clean_text

            print(f"\n------------------ Chunk #{i+1} ------------------")
            print(f"|  Source: {source_file}")
            print(f"|  Size  : {char_count} characters ({word_count} words)")
            print(f"|  Text  : {snippet}")
            print(f"------------------------------------------------")

except Exception as e:
    print(f"Error querying database records: {e}")

print("\n==================================================")
