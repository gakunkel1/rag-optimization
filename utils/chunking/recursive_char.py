from langchain_text_splitters import RecursiveCharacterTextSplitter
from transformers import AutoTokenizer
from dotenv import load_dotenv
import os

from utils.chunking.base import BaseChunker

load_dotenv()

EMBEDDING_MODEL = os.getenv("EMBEDDING_MODEL")
TOKENIZER = AutoTokenizer.from_pretrained(EMBEDDING_MODEL)

RECURSIVE_CHARACTER_CHUNKING_MAX_TOKENS = int(os.getenv("RECURSIVE_CHARACTER_CHUNKING_MAX_TOKENS"))
RECURSIVE_CHARACTER_CHUNKING_OVERLAP = int(os.getenv("RECURSIVE_CHARACTER_CHUNKING_OVERLAP"))

class RecursiveCharChunker(BaseChunker):
    """Recursive character chunker."""
    def __init__(self):
        self.chunker_type = "recursive character"
        self.text_splitter = RecursiveCharacterTextSplitter.from_huggingface_tokenizer(
            TOKENIZER,
            chunk_size=RECURSIVE_CHARACTER_CHUNKING_MAX_TOKENS,
            chunk_overlap=RECURSIVE_CHARACTER_CHUNKING_OVERLAP,
        )
    
    def chunk_with_offsets(self, text: str) -> list[str]:
        return self._locate(text, self.text_splitter.split_text(text))