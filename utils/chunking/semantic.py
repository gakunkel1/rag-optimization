from sentence_transformers import SentenceTransformer
from scipy.spatial.distance import cosine
from transformers import AutoTokenizer
from dotenv import load_dotenv
import numpy as np
import spacy
import os

from utils.chunking.base import BaseChunker, Chunk
from utils.common.batch import batched

load_dotenv()

SEMANTIC_CHUNKING_PERCENTILE = int(os.getenv("SEMANTIC_CHUNKING_PERCENTILE"))
SEMANTIC_CHUNKING_BUFFER_SIZE = int(os.getenv("SEMANTIC_CHUNKING_BUFFER_SIZE"))
SEMANTIC_CHUNKING_MAX_TOKENS = int(os.getenv("SEMANTIC_CHUNKING_MAX_TOKENS"))
SEMANTIC_CHUNKING_MIN_TOKENS = int(os.getenv("SEMANTIC_CHUNKING_MIN_TOKENS"))

EMBEDDING_MODEL = os.getenv("EMBEDDING_MODEL")
TOKENIZER = AutoTokenizer.from_pretrained(EMBEDDING_MODEL)

def iter_texts(docs, field):
    for d in docs:
        t = d.get(field)
        if isinstance(t, str) and t.strip():
            yield t

class SemanticChunker(BaseChunker):
    """
    Breakpoint-based semantic chunker.
    
    1. Break document into sentences
    2. Index sentence by position
    3. Group sentences with buffer of N adjacent sentences
    4. Calculate cosine similarities between consecutive sentences
    5. Identify n-th percentile (e.g., 75th)
    6. Combine sentences with previous sentence if cosine distance less than n-th percentile
    7. Close chunks at a breakpoint once it reaches min_tokens, don't exceed max_tokens
    
    Chunk text sliced from source document.
    """
    def __init__(
        self,
        embedding_model: str = None,
        percentile: int = None,
        buffer_size: int = None,
        max_tokens: int = None,
        min_tokens: int = None
    ):
        self.chunker_type = "semantic"
        self.embedding_model = SentenceTransformer(embedding_model if embedding_model is not None else EMBEDDING_MODEL)
        self.percentile = percentile if percentile is not None else SEMANTIC_CHUNKING_PERCENTILE
        self.buffer_size = buffer_size if buffer_size is not None else SEMANTIC_CHUNKING_BUFFER_SIZE
        self.max_tokens = max_tokens if max_tokens is not None else SEMANTIC_CHUNKING_MAX_TOKENS
        self.min_tokens = min_tokens if min_tokens is not None else SEMANTIC_CHUNKING_MIN_TOKENS
        if not 0 <= self.min_tokens <= self.max_tokens:
            raise ValueError("min_tokens must be between 0 and max_tokens")
        self.nlp = spacy.blank("en")
        self.nlp.add_pipe("sentencizer")
        self.p_n = None
        
    def _spans_from_doc(self, doc) -> list[tuple[str, int, int]]:
        spans = []
        for sent in doc.sents:
            raw = sent.text
            stripped = raw.strip()
            if not stripped:
                continue
            start = sent.start_char + (len(raw) - len(raw.lstrip()))
            spans.append((stripped, start, start + len(stripped)))
        return spans
    
    def _split_sentences(self, text: str):
        return self._spans_from_doc(self.nlp(text))
    
    def _batch_distances(self, texts: list[str], encode_batch_size: int = 64) -> list[np.ndarray]:
        strings, bounds = [], []
        for doc in self.nlp.pipe(texts, batch_size=64):
            spans = self._spans_from_doc(doc)
            if len(spans) < 2:
                continue
            buffered = self._create_sentence_buffers(spans)
            bounds.append((len(strings), len(strings) + len(buffered)))
            strings.extend(b["buffered_string"] for b in buffered)
            
        if not strings:
            return []
        
        emb = self.embedding_model.encode(
            strings,
            batch_size=encode_batch_size,
            normalize_embeddings=True,
            convert_to_numpy=True,
            show_progress_bar=False
        )
        return [
            1.0 - np.einsum("ij,ij->i", emb[s:e][:-1], emb[s:e][1:])
            for s, e in bounds
        ]
    
    def _create_sentence_buffers(self, spans: list[tuple[str, int, int]]) -> list[dict]:
        sentences = [s[0] for s in spans]
        buffered_sentences = []
        
        for i, (sentence, start, end) in enumerate(spans):
            # Get start and end indices
            start_idx = max(0, i - self.buffer_size)
            end_idx = min(len(sentences), i + 1 + self.buffer_size)
            
            # Slice list to get window for sentences
            window = sentences[start_idx:end_idx]
            
            # Concatenate window into string
            combined_str = " ".join(window)
            
            # Keep original sentence (to make final chunk) and buffered string (to embed)
            buffered_sentences.append({
                "original_sentence": sentence,
                "buffered_string": combined_str,
                "start_char": start,
                "end_char": end,
                "index": i
            })
        
        return buffered_sentences
    
    def _calculate_distances(self, buffered_sentences: list[dict]) -> tuple[list, list]:
        # Extract buffered strings for embedding
        texts_to_embed = [s['buffered_string'] for s in buffered_sentences]
        
        # Encode all buffered strings
        embeddings = self.embedding_model.encode(texts_to_embed)
        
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
        
    
    def chunk_with_offsets(self, text: str) -> list[Chunk]:        
        # Break text into sentences w/ spans
        spans = self._split_sentences(text)
        
        # Return early for edge case
        if not spans:
            return []
        
        if len(spans) == 1:
            _, start, end = spans[0]
            return self._window_by_tokens(text, start, end, self.max_tokens, TOKENIZER)
        
        # Create buffered strings
        buffered_sentences = self._create_sentence_buffers(spans)
        
        # Calculate cosine distances between embeddings
        buffered_sentences, distances = self._calculate_distances(buffered_sentences)
        
        if not distances:
            print("Warning: no distances found. Returning single chunk.")
            return [Chunk(text, 0, len(text))]
        
        if self.p_n is None:
            raise ValueError("Error: Must set self.p_n using calculate_global_percentile")
        
        # Group sentences into (start, end) spans over original text
        chunk_spans = self._pack_sentences(buffered_sentences)
            
        # Max length constraint on character position so spans are exact
        final_chunks: list[Chunk] = []
        for start, end in chunk_spans:
            final_chunks.extend(self._window_by_tokens(text, start, end, self.max_tokens, TOKENIZER))
        return final_chunks
    
    def _pack_sentences(self, buffered_sentences: list[dict]) -> list[tuple[int, int]]:
        """Merge consecutive sentences into chunk spans.
        
        - Chunk may close at semantic breakpoint only when it has >= min_tokens
        - Chunk closed early at sentence boundary if next sentence pushes it past max_tokens
        - Short trailing chunk folded into previous chunk when results fits in max_tokens
        """
        token_counts = [
            len(ids) for ids in TOKENIZER(
                [s["original_sentence"] for s in buffered_sentences],
                add_special_tokens=False
            )["input_ids"]
        ]
        
        spans: list[list[int]] = [] # start, end, n_tokens
        cur = None
        
        for s, n in zip(buffered_sentences, token_counts):
            # Overflow
            if cur is not None and cur[2] + n > self.max_tokens:
                spans.append(cur)
                cur = None
            
            if cur is None:
                cur = [s["start_char"], s["end_char"], n]
            else:
                cur[1] = s["end_char"]
                cur[2] += n
            
            # Close at semantic breakpoint if chunk is big enough
            if s["distance_to_next"] >= self.p_n and cur[2] >= self.min_tokens:
                spans.append(cur)
                cur = None
                
        if cur is not None:
            if spans and cur[2] < self.min_tokens and spans[-1][2] + cur[2] <= self.max_tokens:
                spans[-1][1] = cur[1]
                spans[-1][2] += cur[2]
            else:
                spans.append(cur)
                
        return [(start, end) for start, end, _ in spans]
    
    
    def calculate_global_percentile(self, texts, doc_batch_size: int = 256, encode_batch_size: int = 64) -> float:
        chunks = []
        for batch in batched(texts, doc_batch_size):
            chunks.extend(self._batch_distances(batch, encode_batch_size))
        if not chunks:
            raise ValueError("No documents with 2+ sentences; cannot compute percentile.")
        all_distances = np.concatenate(chunks)
        self.p_n = float(np.percentile(all_distances, self.percentile))
        return self.p_n