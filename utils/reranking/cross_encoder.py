import os
from dotenv import load_dotenv
load_dotenv()

from utils.reranking.base import Reranker
from models.common import RerankedChunk

from qdrant_client import models
from FlagEmbedding import FlagReranker

FLAG_RERANKER = FlagReranker(os.getenv('FLAG_RERANKER_MODEL'), use_fp16=True, device="cuda")

class CrossEncoderReranker(Reranker):
    def __init__(self):
        super().__init__()

    @property
    def reranker_tier(self) -> str:
        return 'cross_encoder_reranker'

    def rerank(self, passages: list[models.ScoredPoint], query_text: str) -> list[RerankedChunk]:
        passages = list(passages)
        
        # Compute cross-encoder scores using FlagReranker model
        sentence_pairs = [[query_text, p.payload.get('chunk_text')] for p in passages]
        reranker_scores = FLAG_RERANKER.compute_score(sentence_pairs)
        
        # Zip together scores and Qdrant points
        scored = sorted(zip(reranker_scores, passages), key=lambda t: t[0], reverse=True)
        
        return [
            RerankedChunk(
                chunk_id=p.payload.get('chunk_id'),
                reranker_rank=ix + 1,
                reranker_score=rr_score
            ) for ix, (rr_score, p) in enumerate(scored)
        ]