import os

GEMINI_API_KEY = os.environ.get("AIzaSyA4eQTurlNljevEkavmHU2idetsv3drUyc", "")
EMBED_MODEL = "gemini-embedding-001"
GEN_MODEL = "gemini-3.8-flash"
DB_URI = "./lancedb_store"
TABLE_NAME = "rag_chunks"
CHUNK_SIZE = 1000
CHUNK_OVERLAP = 150
