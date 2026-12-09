import numpy as np
from qdrant_client import models
import time
from models.common import RerankedChunk

from utils.embedding.base import Embedder
from utils.retrieval.dense import DenseRetriever
from utils.reranking.base import Reranker

class Pipeline:
    def __init__(self):
        self.embedder = Embedder()
        self.retriever = DenseRetriever()
    
    def embed_query(self, query: str) -> np.ndarray:
        return self.embedder.embed_query(query)
    
    def retrieve_candidates(
        self,
        qdrant_collection_name: str,
        query_embedding: np.ndarray,
        document_id: str = None,
        k: int = None
    ) -> tuple[list[models.ScoredPoint], float]:
        start_time = time.perf_counter()
        result = self.retriever.retrieve_candidate_chunks(
            qdrant_collection_name,
            query_embedding,
            filter_conditions={
                'document_id': document_id
            } if document_id is not None else None,
            k=k
        )
        end_time = time.perf_counter()
        latency = end_time - start_time
        return result, latency
    
    def rerank(
        self,
        reranker: Reranker,
        passages: list[models.ScoredPoint],
        *args,
        **kwargs
    ) -> tuple[list[RerankedChunk], float]:
        start_time = time.perf_counter()
        result = reranker.rerank(passages, *args, **kwargs)
        end_time = time.perf_counter()
        latency = end_time - start_time
        return result, latency
