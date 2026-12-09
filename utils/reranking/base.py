from abc import ABC, abstractmethod
from dataclasses import dataclass
from qdrant_client import models
from pydantic import BaseModel

from models.common import RerankedChunk

from utils.db.mongo import (
    load_to_mongo, insert_one_item,
    gen_find_results, find_results,
    find_by_id
)

class Reranker(ABC):
    @property
    @abstractmethod
    def reranker_tier(self) -> str:
        pass
    
    @abstractmethod
    def rerank(self, passages: list[models.ScoredPoint], *args, **kwargs) -> list[RerankedChunk]:
        """Rerank passages using the appropriate reranking tier.

        Args:
            passages (list[models.ScoredPoint]): Initial candidate Qdrant points
        """
        pass
    
