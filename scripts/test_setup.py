import torch, ollama
from qdrant_client import QdrantClient
from sentence_transformers import SentenceTransformer
from FlagEmbedding import FlagReranker
import os
from dotenv import load_dotenv

load_dotenv()

import torch, ollama
from qdrant_client import QdrantClient
from sentence_transformers import SentenceTransformer
from FlagEmbedding import FlagReranker
from bert_score import BERTScorer

assert torch.cuda.is_available(), "CUDA not available — check Step 2"
print("OK  GPU:", torch.cuda.get_device_name(0))

emb = SentenceTransformer("BAAI/bge-small-en-v1.5", device="cuda")
v = emb.encode(["hello world"])
print("OK  embedding dim:", v.shape[1])  # 384

rr = FlagReranker("BAAI/bge-reranker-v2-m3", use_fp16=True, device="cuda")
print("OK  reranker score:", rr.compute_score([["what is RAG?", "RAG is retrieval-augmented generation."]]))

scorer = BERTScorer(model_type="microsoft/deberta-xlarge-mnli", lang="en", device="cuda")
P, R, F1 = scorer.score(["Paris is the capital of France."], ["The capital of France is Paris."])
print("OK  BERTScore F1:", F1.item())

client = QdrantClient(url="http://localhost:6333")
print("OK  Qdrant collections:", client.get_collections())

r = ollama.generate(model=os.getenv('OLLAMA_MODEL'), prompt="Say OK.",
                    options={"temperature": 0, "seed": 42, "num_ctx": 8192})
print("OK  Ollama:", r["response"][:40])