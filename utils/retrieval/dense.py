import os
from dotenv import load_dotenv

load_dotenv()

from qdrant_client import QdrantClient, models
import numpy as np

client = QdrantClient(url=os.getenv('QDRANT_URL'))

RETRIEVAL_K = os.getenv('RETRIEVAL_K')

class DenseRetriever:
    def __init__(self):
        pass

    def retrieve_candidate_chunks(
        self,
        qdrant_collection_name: str,
        query_embedding: np.ndarray,
        filter_conditions: dict = None,
        k: int = None
    ) -> list[models.ScoredPoint]:
        limit = k if k is not None else RETRIEVAL_K
        results = client.query_points(
            collection_name=qdrant_collection_name,
            query=query_embedding,
            query_filter=models.Filter(
                must=[
                    models.FieldCondition(
                        key=k,
                        match=models.MatchValue(value=v)
                    ) for k, v in filter_conditions.items()
                ]
            ) if filter_conditions else None,
            limit=limit,
            with_vectors=True
        )
        return results.points