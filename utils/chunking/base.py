from abc import ABC, abstractmethod

class BaseChunker(ABC):
    @abstractmethod
    def chunk_text(self, text: str) -> list[str]:
        """Chunk a document using the appropriate chunking technique."""
        pass