from dotenv import load_dotenv
import os
from abc import ABC, abstractmethod
import difflib
from transformers import AutoTokenizer
import re
import unicodedata

load_dotenv()

EMBEDDING_MODEL = os.getenv('EMBEDDING_MODEL')

class BaseRelevanceMapper(ABC):
    # Load tokenizer
    tokenizer = AutoTokenizer.from_pretrained(EMBEDDING_MODEL)
    
    @abstractmethod
    def is_relevant(self, chunk_id: str, q_id: str) -> bool:
        """
        Determine whether a given chunk is relevant to a quesion/query.
        
        Minimum overlap threshold:
        
        A chunk is relevant if it overlaps with 50% of an evidence unit or N tokens.

        Args:
            chunk_id (str): The MongoDB ID of the chunk record
            q_id (str): The MongoDB ID of the question/query record

        Returns:
            bool: True if the chunk is relevant to the question/query
        """
        pass
    
    @staticmethod
    def _get_longest_overlap(s1: str, s2: str) -> str:
        matcher = difflib.SequenceMatcher(None, s1, s2, autojunk=False)
        match = matcher.find_longest_match(0, len(s1), 0, len(s2))
        return s1[match.a : match.a + match.size]
    
    @classmethod
    def _token_length(cls, text: str) -> int:
        tokens = cls.tokenizer.encode(text)
        return len(tokens)
    
    
WHITESPACE_RE = re.compile(r'\s+')
_normalize = unicodedata.normalize
_sub = WHITESPACE_RE.sub
    
def normalize_text(text: str) -> str:
    """
    Normalize text input (Unicode characters and whitespace).

    Args:
        text (str): Input text

    Returns:
        str: Normalized text
    """
    if not text:
        return ""
    # Return normalized
    return _sub(' ', _normalize('NFKC', text)).strip()

DATASET_NAMING = {
    'qasper': 'QASPER',
    'multihop': 'MultiHop-RAG'
}

CHUNKING_NAMING = {
    'chunks_fixed_size': 'Fixed-Size',
    'chunks_recursive_char': 'Recursive Character',
    'chunks_semantic': 'Semantic'
}