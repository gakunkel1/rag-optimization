from pydantic import BaseModel
from typing import Any

class MongoChunk(BaseModel):
  document_id: Any
  chunk_text: str
  chunking_method: str
  chunk_index: int
  chunk_length: int
  chunk_start_char: int
  chunk_end_char: int
  
class RerankedChunk(BaseModel):
  chunk_id: str
  reranker_rank: int
  reranker_score: float | None = None