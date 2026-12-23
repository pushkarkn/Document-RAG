import lancedb
from google import genai
from google.genai import types
import config

client = genai.Client(api_key=config.GEMINI_API_KEY)


def retrieve(query: str, top_k: int = 5) -> list[dict]:
    res = client.models.embed_content(
        model=config.EMBED_MODEL,
        contents=query,
        config=types.EmbedContentConfig(task_type="RETRIEVAL_QUERY"),
    )
    query_vec = res.embeddings[0].values

    db = lancedb.connect(config.DB_URI)
    table = db.open_table(config.TABLE_NAME)
    results = table.search(query_vec).limit(top_k).to_list()
    return results


def ask(query: str, top_k: int = 5) -> str:
    chunks = retrieve(query, top_k=top_k)
    context_blocks = [
        f"[Source: {c['source']} | Chunk {c['chunk_index']}]\n{c['text']}"
        for c in chunks
    ]
    context = "\n\n---\n\n".join(context_blocks)

    prompt = f"""You are a precise document assistant. Answer the user's question using ONLY the context provided below.
If the answer is not in the context, say "I don't have enough information in the provided documents."
Cite the exact [Source: filename | Chunk X] after each claim.

Context:
{context}

Question: {query}
Answer:"""

    response = client.models.generate_content(
        model=config.GEN_MODEL,
        contents=prompt,
    )
    return response.text


if __name__ == "__main__":
    print(ask("Summarize the key takeaways from the documents."))
