from utils.reranking.base import Reranker
from models.common import RerankedChunk
from qdrant_client import models

class NullReranker(Reranker):
    def __init__(self):
        super().__init__()

    @property
    def reranker_tier(self) -> str:
        return 'null_reranker'
    
    def rerank(self, passages: list[models.ScoredPoint], *args, **kwargs) -> list[RerankedChunk]:
        passages = list(passages)
                
        # Return chunks in initial order (no reranking)
        reranked_chunks = [
            RerankedChunk(
                chunk_id=p.payload.get('chunk_id'),
                reranker_rank=ix + 1,
                reranker_score=None
            ) for ix, p in enumerate(passages)]
        
        return reranked_chunks