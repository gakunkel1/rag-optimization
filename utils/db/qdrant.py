from qdrant_client import QdrantClient
from qdrant_client.models import Distance, VectorParams, PointStruct
from utils.common.batch import batched
from itertools import islice
import os
import time
from dotenv import load_dotenv

load_dotenv()

QDRANT_CLIENT = QdrantClient(
    url=os.getenv('QDRANT_URL'),
    timeout=120,
)

VECTOR_SIZE = int(os.getenv('VECTOR_SIZE'))

UPSERT_BATCH_SIZE = 256
    
def setup_qdrant(
    collection_name: str,
    clear_collection: bool = False
):
    # Skip if collection already exists
    if clear_collection and QDRANT_CLIENT.collection_exists(collection_name=collection_name):
        QDRANT_CLIENT.delete_collection(collection_name=collection_name)
        print(f'Deleted Qdrant collection "{collection_name}"')

    # Else create Qdrant collection
    QDRANT_CLIENT.create_collection(
        collection_name=collection_name,
        vectors_config=VectorParams(
            size=VECTOR_SIZE,
            distance=Distance.COSINE
        )
    )
    print(f'Created Qdrant collection "{collection_name}"')

def upsert_points(
    collection_name: str,
    points: list[PointStruct],
    batch_size: int = UPSERT_BATCH_SIZE,
    max_retries: int = 3
) -> None:
    """
    Upsert points to Qdrant in batches. Retry on connection error.

    Args:
        collection_name (str): Target Qdrant collection
        points (list[PointStruct]): Points to upsert
        batch_size (int, optional): Points per request
        max_retries (int, optional): Attempts per batch
    """
    for batch in batched(points, batch_size):
        for attempt in range(1, max_retries + 1):
            try:
                QDRANT_CLIENT.upsert(
                    collection_name=collection_name,
                    points=batch,
                    wait=True
                )
                break
            except Exception as e:
                if attempt == max_retries:
                    raise
                print(f"Upsert attempt {attempt}/{max_retries} failed for "
                      f"{collection_name} ({type(e).__name__}); retrying")
                time.sleep(2 ** attempt)