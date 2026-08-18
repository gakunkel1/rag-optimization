from langchain_text_splitters import CharacterTextSplitter
from dotenv import load_dotenv
import os

from utils.chunking.base import BaseChunker

load_dotenv()

FIXED_SIZE_CHUNKING_TOKENS = os.getenv("FIXED_SIZE_CHUNKING_TOKENS")

class FixedSizeChunker(BaseChunker):
    """Fixed-size chunker implementation."""
    def __init__(self):
        self.chunker_type = "fixed size"
        self.text_splitter = CharacterTextSplitter.from_tiktoken_encoder(
            encoding_name="cl100k_base",
            chunk_size=FIXED_SIZE_CHUNKING_TOKENS,
            chunk_overlap=0
        )
    
    def chunk_text(self, text: str) -> list[str]:
        return self.text_splitter.split_text(text)