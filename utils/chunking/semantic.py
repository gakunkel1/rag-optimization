from sentence_transformers import SentenceTransformer
from scipy.spatial.distance import cosine
from dotenv import load_dotenv
import numpy as np
import spacy
import os

from utils.chunking.base import BaseChunker

load_dotenv()

SEMANTIC_CHUNKING_EMBEDDING_MODEL = os.getenv("SEMANTIC_CHUNKING_EMBEDDING_MODEL")
SEMANTIC_CHUNKING_PERCENTILE = int(os.getenv("SEMANTIC_CHUNKING_PERCENTILE"))
SEMANTIC_CHUNKING_BUFFER_SIZE = int(os.getenv("SEMANTIC_CHUNKING_BUFFER_SIZE"))
SEMANTIC_CHUNKING_MAX_CHAR_LENGTH = int(os.getenv("SEMANTIC_CHUNKING_MAX_CHAR_LENGTH"))

class SemanticChunker(BaseChunker):
    """
    Breakpoint-based semantic chunker implementation.
    
    1. Break up document into sentences
    2. Index sentence by position
    3. Group sentences with buffer of N adjacent sentences
    4. Calculate cosine similarities between consecutive sentences
    5. Identify n-th percentile (e.g., 75th)
    6. Combine sentences with previous sentence if cosine distance less than n-th percentile
    """
    def __init__(self, model: str = None, percentile: int = None, buffer_size: int = None, max_char_length: int = None):
        self.chunker_type = "semantic"
        self.model = SentenceTransformer(model or SEMANTIC_CHUNKING_EMBEDDING_MODEL)
        self.percentile = percentile or SEMANTIC_CHUNKING_PERCENTILE
        self.buffer_size = buffer_size or SEMANTIC_CHUNKING_BUFFER_SIZE
        self.max_char_length = max_char_length or SEMANTIC_CHUNKING_MAX_CHAR_LENGTH
        self.nlp = spacy.blank("en")
        self.nlp.add_pipe("sentencizer")
        
    def _split_sentences(self, text: str) -> list[str]:
        # Process text with spaCy
        doc = self.nlp(text)
        
        # Extract sentences in list
        return [sent.text.strip() for sent in doc.sents]
    
    def _create_sentence_buffers(self, sentences: list[str]) -> list:
        buffered_sentences = []
        
        for i in range(len(sentences)):
            # Get start and end indices
            start_idx = max(0, i - self.buffer_size)
            end_idx = min(len(sentences), i + 1 + self.buffer_size)
            
            # Slice list to get window for sentences
            window = sentences[start_idx:end_idx]
            
            # Concatenate window into string
            combined_str = " ".join(window)
            
            # Keep original sentence (to make final chunk) and buffered string (to embed)
            buffered_sentences.append({
                "original_sentence": sentences[i],
                "buffered_string": combined_str,
                "index": i
            })
        
        return buffered_sentences
    
    def _calculate_distances(self, buffered_sentences: list) -> tuple[list, list]:
        # Extract buffered strings for embedding
        texts_to_embed = [s['buffered_string'] for s in buffered_sentences]
        
        # Encode all buffered strings
        embeddings = self.model.encode(texts_to_embed)
        
        # Cosine distances between consecutive sentences
        distances = []
        
        for i in range(len(embeddings) - 1):
            # Get embedding for current and next sentence
            embedding_cur = embeddings[i]
            embedding_next = embeddings[i + 1]
            
            # Calculate cosine distance
            dist = cosine(embedding_cur, embedding_next)
            distances.append(dist)
            
            # Store distance in dict
            buffered_sentences[i]["distance_to_next"] = dist
            
        # Last sentence does not have next to compare to
        buffered_sentences[-1]["distance_to_next"] = 0.0
        
        return buffered_sentences, distances
        
    
    def chunk_text(self, text: str) -> list[str]:        
        # Break text into sentences
        sentences = self._split_sentences(text)
        
        # Return early for edge case
        if len(sentences) <= 1:
            return sentences
        
        # Create buffered strings
        buffered_sentences = self._create_sentence_buffers(sentences)
        
        # Calculate cosine distances between embeddings
        buffered_sentences, distances = self._calculate_distances(buffered_sentences)
        
        if not distances:
            print("Warning: no distances found. Returning single chunk.")
            return [text]
        
        # Get n-th percentile
        p_n = np.percentile(distances, self.percentile)
        
        chunks: list[str] = [""]
        
        # Create chunks
        for s in buffered_sentences:
            # Add current sentence to current chunk 
            if chunks[-1] == "":
                chunks[-1] = s["original_sentence"]
            else:
                chunks[-1] += f" {s['original_sentence']}"
                
            # If distanct to next sentence is a breakpoint, create new empty chunk
            if s["distance_to_next"] >= p_n:
                chunks.append("")
                
        # Clean up empty chunks
        chunks = [c for c in chunks if c.strip()]
        
        # Max length constraint
        final_chunks = []
        for chunk in chunks:
            if len(chunk) > self.max_char_length:
                for i in range(0, len(chunk), self.max_char_length):
                    final_chunks.apend(chunk[i:i + self.max_char_length])
            else:
                final_chunks.append(chunk)
       
        return final_chunks