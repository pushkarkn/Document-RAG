import glob
import os
from pypdf import PdfReader
import lancedb
from google import genai
from google.genai import types
import config

client = genai.Client(api_key=config.GEMINI_API_KEY)


def load_documents(data_dir: str = "./data") -> list[dict]:
    docs = []
    for path in glob.glob(f"{data_dir}/**/*", recursive=True):
        if os.path.isdir(path):
            continue
        ext = os.path.splitext(path)[1].lower()
        text = ""
        if ext in [".txt", ".md"]:
            with open(path, "r", encoding="utf-8", errors="ignore") as f:
                text = f.read()
        elif ext == ".pdf":
            reader = PdfReader(path)
            text = "\n".join(page.extract_text() or "" for page in reader.pages)
        if text.strip():
            docs.append({"source": os.path.basename(path), "text": text})
    return docs


def chunk_text(text: str, size: int, overlap: int) -> list[str]:
    chunks = []
    start = 0
    while start < len(text):
        end = start + size
        chunks.append(text[start:end])
        start += size - overlap
    return chunks


def get_embeddings(texts: list[str], task_type: str = "RETRIEVAL_DOCUMENT") -> list[list[float]]:
    vectors = []
    batch_size = 50
    for i in range(0, len(texts), batch_size):
        batch = texts[i : i + batch_size]
        res = client.models.embed_content(
            model=config.EMBED_MODEL,
            contents=batch,
            config=types.EmbedContentConfig(task_type=task_type),
        )
        vectors.extend([e.values for e in res.embeddings])
    return vectors


def run_ingestion():
    docs = load_documents()
    if not docs:
        print("No documents found in ./data")
        return

    records = []
    for doc in docs:
        chunks = chunk_text(doc["text"], config.CHUNK_SIZE, config.CHUNK_OVERLAP)
        for idx, chunk in enumerate(chunks):
            records.append({
                "id": f"{doc['source']}_{idx}",
                "source": doc["source"],
                "chunk_index": idx,
                "text": chunk,
            })

    print(f"Embedding {len(records)} chunks...")
    vectors = get_embeddings([r["text"] for r in records])
    for r, vec in zip(records, vectors):
        r["vector"] = vec

    db = lancedb.connect(config.DB_URI)
    table = db.create_table(config.TABLE_NAME, data=records, mode="overwrite")
    table.create_fts_index("text", replace=True)
    print(f"Indexed {len(records)} chunks into LanceDB table '{config.TABLE_NAME}'.")


if __name__ == "__main__":
    run_ingestion()
