# rag/retriever.py

from rag.vector_store import get_chroma_client, get_or_create_collection
from rag.embedder import get_embedding_model


def retrieve_chunks(query, source_id=None, section=None, top_k=6):
    """
    Embeds a user's question, searches ChromaDB for the most similar
    stored chunks, and returns them.

    query: the user's question, e.g. "what skills am I missing?"
    source_id: optional filter — only search chunks from one specific
               resume/JD (e.g. 'sarath_resume'), useful once you have
               multiple users' data stored
    section: optional filter — only search a specific section
             (e.g. 'skills'), useful for targeted questions
    top_k: how many chunks to return
    """
    client = get_chroma_client()
    collection = get_or_create_collection(client)
    model = get_embedding_model()

    query_embedding = model.encode([query])[0].tolist()

    # Build an optional metadata filter
    where_filter = {}
    if source_id:
        where_filter['source_id'] = source_id
    if section:
        where_filter['section'] = section

    results = collection.query(
        query_embeddings=[query_embedding],
        n_results=top_k,
        where=where_filter if where_filter else None
    )

    # Results come back as nested lists (one per query) — flatten for a single query
    chunks = []
    for doc, metadata, distance in zip(
        results['documents'][0],
        results['metadatas'][0],
        results['distances'][0]
    ):
        chunks.append({
            'text': doc,
            'metadata': metadata,
            'distance': distance  # lower = more similar
        })

    return chunks
# def retrieve_all_sections(source_id):
#     """Bypasses similarity search — pulls every stored chunk for a document."""
#     from rag.vector_store import get_chroma_client, get_or_create_collection
#     client = get_chroma_client()
#     collection = get_or_create_collection(client)
#     results = collection.get(where={"source_id": source_id})
#     return [
#         {'text': doc, 'metadata': meta}
#         for doc, meta in zip(results['documents'], results['metadatas'])
#     ]

if __name__ == '__main__':
    query = "What skills does this candidate have?"

    results = retrieve_chunks(query, source_id='sarath_resume', top_k=4)

    print(f"Query: {query}\n")
    for r in results:
        print(f"[{r['metadata']['section']}] (distance: {r['distance']:.4f})")
        print(r['text'])
        print()