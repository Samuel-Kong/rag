import uuid
from typing import Any
from fastembed import TextEmbedding
from qdrant_client import QdrantClient
from qdrant_client.models import Distance, PointStruct, VectorParams
import atexit

from schemas import VectorChunk

COLLECTION_NAME = "video_chunks"

# Stores vectors permanently on local disk inside a folder named 'qdrant_db'
client = QdrantClient(path="./qdrant_db")

# Free, fast 384-dim BGE embedder
embed_model = TextEmbedding(
    model_name="BAAI/bge-small-en-v1.5",
    providers=["CPUExecutionProvider"],
)


def _init_collection():
    collections = [c.name for c in client.get_collections().collections]
    if COLLECTION_NAME not in collections:
        client.create_collection(
            collection_name=COLLECTION_NAME,
            vectors_config=VectorParams(size=384, distance=Distance.COSINE),
        )


_init_collection()


def save_chunks(chunks: list[VectorChunk]) -> int:
    """Embed and store VectorChunks in Qdrant."""
    if not chunks:
        return 0

    texts_to_embed = [c.embedding_text for c in chunks]
    embeddings = list(embed_model.embed(texts_to_embed))

    points = []
    for chunk, vector in zip(chunks, embeddings):
        # Stable UUID based on chunk_id so re-indexing overwrites rather than duplicates
        point_id = str(uuid.uuid5(uuid.NAMESPACE_DNS, chunk.chunk_id))
        payload = {
            "chunk_id": chunk.chunk_id,
            "chunk_index": chunk.chunk_index,
            "topic": chunk.topic,
            "start_time": chunk.start_time,
            "end_time": chunk.end_time,
            "summary": chunk.summary,
            "visual_context": chunk.visual_context,
            "transcript": chunk.transcript,
            "embedding_text": chunk.embedding_text,
            "metadata": chunk.metadata,
        }
        points.append(PointStruct(id=point_id, vector=vector.tolist(), payload=payload))

    client.upsert(collection_name=COLLECTION_NAME, points=points)
    return len(points)


def search_chunks(
    query: str,
    top_k: int = 4,
    video_id: str | None = None,
) -> list[dict[str, Any]]:
    """Search for the most relevant video chunks matching query."""
    query_vector = list(embed_model.embed([query]))[0].tolist()

    query_filter = None
    if video_id:
        from qdrant_client.models import FieldCondition, Filter, MatchValue
        query_filter = Filter(
            must=[FieldCondition(key="metadata.video_id", match=MatchValue(value=video_id))]
        )

    # Use query_points (or fallback to search for older client versions)
    if hasattr(client, "query_points"):
        res = client.query_points(
            collection_name=COLLECTION_NAME,
            query=query_vector,
            query_filter=query_filter,
            limit=top_k,
        )
        hits = res.points
    else:
        hits = client.search(
            collection_name=COLLECTION_NAME,
            query_vector=query_vector,
            query_filter=query_filter,
            limit=top_k,
        )

    output = []
    for hit in hits:
        data = dict(hit.payload)
        data["score"] = round(hit.score, 4)
        output.append(data)
    return output

def close_store():
    try:
        client.close()
    except Exception:
        pass

atexit.register(close_store)