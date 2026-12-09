from transformers import AutoTokenizer
from dotenv import load_dotenv
import os

from utils.chunking.base import BaseChunker, Chunk

load_dotenv()

EMBEDDING_MODEL = os.getenv("EMBEDDING_MODEL")
TOKENIZER = AutoTokenizer.from_pretrained(EMBEDDING_MODEL)

FIXED_SIZE_CHUNKING_MAX_TOKENS = int(os.getenv("FIXED_SIZE_CHUNKING_MAX_TOKENS"))

class FixedSizeChunker(BaseChunker):
    """Fixed-size chunker."""
    def __init__(self):
        self.chunker_type = "fixed size"
        self.chunk_size = FIXED_SIZE_CHUNKING_MAX_TOKENS
        
    def chunk_with_offsets(self, text: str) -> list[Chunk]:
        return self._window_by_tokens(text, 0, len(text), self.chunk_size, TOKENIZER)