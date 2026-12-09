from sentence_transformers import SentenceTransformer
import os
import numpy as np
from dotenv import load_dotenv

load_dotenv()

SENTENCE_TRANSFORMER_DEVICE = os.getenv('SENTENCE_TRANSFORMER_DEVICE')
EMBEDDING_MODEL = os.getenv('EMBEDDING_MODEL')

print(f'SENTENCE_TRANSFORMER_DEVICE: {SENTENCE_TRANSFORMER_DEVICE}')
print(f'EMBEDDING_MODEL: {EMBEDDING_MODEL}')

class Embedder():
    def __init__(self):
        self.model = SentenceTransformer(EMBEDDING_MODEL, device=SENTENCE_TRANSFORMER_DEVICE)

    def generate_embeddings(self, texts: list[str], prompt_name: str = None) -> np.ndarray:
        embeddings = self.model.encode(texts, normalize_embeddings=True, prompt_name=prompt_name)
        return embeddings
    
    def embed_query(self, query_text: str) -> np.ndarray:
        return self.model.encode_query(query_text, normalize_embeddings=True)
    
    def embed_document(self, document_text: str) -> np.ndarray:
        return self.model.encode_document(document_text, normalize_embeddings=True)