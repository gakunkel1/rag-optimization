from langchain_text_splitters import RecursiveCharacterTextSplitter
from dotenv import load_dotenv
import os

from utils.chunking.base import BaseChunker

load_dotenv()

RECURSIVE_CHARACTER_CHUNKING_TOKENS = os.getenv("RECURSIVE_CHARACTER_CHUNKING_TOKENS")
RECURSIVE_CHARACTER_CHUNKING_OVERLAP = os.getenv("RECURSIVE_CHARACTER_CHUNKING_OVERLAP")

class RecursiveCharChunker(BaseChunker):
    """Recursive character chunker implementation."""
    def __init__(self):
        self.chunker_type = "recursive character"
        self.text_splitter = RecursiveCharacterTextSplitter(
            chunk_size=RECURSIVE_CHARACTER_CHUNKING_TOKENS,
            chunk_overlap=RECURSIVE_CHARACTER_CHUNKING_OVERLAP
        )
    
    def chunk_text(self, text: str) -> list[str]:
        return self.text_splitter.split_text(text)