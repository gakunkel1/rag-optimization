from abc import ABC, abstractmethod
from dataclasses import dataclass

@dataclass(frozen=True)
class Chunk:
    """
    A chunk of text and associated character span from source document.
    
    end_char is exclusive (chunk.text == text[ chunk.start_char : chunk.end_char ])
    start_char == -1 when a chunk couldn't be located in the source
    """
    text: str
    start_char: int
    end_char: int


class BaseChunker(ABC):
    @abstractmethod
    def chunk_with_offsets(self, text: str) -> list[Chunk]:
        """Chunk a document using the appropriate chunking technique.
            Save character offsets for reconstruction.
        """
        pass
        
    def chunk_text(self, text: str) -> list[str]:
        """Chunk a document using the appropriate chunking technique."""
        pass
    
    @staticmethod
    def _locate(text: str, chunks: list[str]) -> list[Chunk]:
        """
        Identify character span of each chunk by scanning text.

        Args:
            text (str): Original document text
            chunks (list[str]): Chunks in order

        Returns:
            list[Chunk]: One Chunk per input chunk in same order
        """
        located: list[Chunk] = []
        cursor = -1
        
        for chunk in chunks:
            index = text.find(chunk, cursor + 1)
            if index == -1:
                located.append(Chunk(chunk, -1, -1))
                continue
            located.append(Chunk(chunk, index, index + len(chunk)))
            cursor = index
            
        return located
    
    def __str__(self):
        return f"Chunker Configuration: {vars(self)}"
    
    def _window_by_tokens(self, text: str, start: int, end: int, max_tokens: int, tokenizer) -> list[Chunk]:
        """Keeps chunks <= max_tokens."""
        offsets = tokenizer(
            text[start:end], add_special_tokens=False,
            return_offsets_mapping=True, truncation=False,
        )["offset_mapping"]
        chunks, i = [], 0
        while i < len(offsets):
            j = min(i + max_tokens, len(offsets))
            while True:
                s, e = start + offsets[i][0], start + offsets[j - 1][1]
                n = len(tokenizer(text[s:e], add_special_tokens=False)["input_ids"])
                if n <= max_tokens or j - i == 1:
                    break
                j = max(i + 1, j - (n - max_tokens))
            if text[s:e].strip():
                chunks.append(Chunk(text[s:e], s, e))
            i = j
        return chunks
