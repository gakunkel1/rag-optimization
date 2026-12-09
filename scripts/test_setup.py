import os
from dotenv import load_dotenv
load_dotenv()

import torch, ollama
from openai import OpenAI
from qdrant_client import QdrantClient
from sentence_transformers import SentenceTransformer
from FlagEmbedding import FlagReranker
from bert_score import BERTScorer

assert torch.cuda.is_available(), "CUDA not available — check Step 2"
print("OK  GPU:", torch.cuda.get_device_name(0))

EMBEDDING_MODEL = os.getenv('EMBEDDING_MODEL')
BERTSCORE_MODEL = os.getenv('BERTSCORE_MODEL')
FLAG_RERANKER_MODEL = os.getenv('FLAG_RERANKER_MODEL')
OLLAMA_URL = os.getenv('OLLAMA_URL')
OLLAMA_MODEL = os.getenv('OLLAMA_MODEL')
QDRANT_URL = os.getenv('QDRANT_URL')

emb = SentenceTransformer(EMBEDDING_MODEL, device="cuda")
v = emb.encode(["hello world"])
print("OK  embedding dim:", v.shape[1])  # 384

rr = FlagReranker(FLAG_RERANKER_MODEL, use_fp16=True, device="cuda")
print("OK  reranker score:", rr.compute_score([["what is RAG?", "RAG is retrieval-augmented generation."]]))

scorer = BERTScorer(model_type=BERTSCORE_MODEL, lang="en", device="cuda")
P, R, F1 = scorer.score(["Paris is the capital of France."], ["The capital of France is Paris."])
print("OK  BERTScore F1:", F1.item())

client = QdrantClient(url=QDRANT_URL)
print("OK  Qdrant collections:", client.get_collections())

r = ollama.generate(model=os.getenv('OLLAMA_MODEL'), prompt="Say OK.",
                    options={"temperature": 0, "seed": 42, "num_ctx": 8192})
print("OK  Ollama:", r["response"][:40])


# Connect to Ollama's native Windows API gateway
client = OpenAI(
    base_url=OLLAMA_URL, 
    api_key="ollama"
)

try:
    print("Sending request to local Ollama instance...")
    
    response = client.chat.completions.create(
        model=OLLAMA_MODEL,
        messages=[
            {"role": "system", "content": "You are a helpful assistant."},
            {"role": "user", "content": "Say 'Connection successful!' if you can hear me."}
        ],
        temperature=0.3
    )
    
    print("\n--- Response ---")
    print(response.choices[0].message.content)
    print("----------------")

except Exception as e:
    print(f"\nAn error occurred: {e}")
    print("Double-check that Ollama is running.")
    
    

# Embeddings
SentenceTransformer(EMBEDDING_MODEL, device="cuda")

# Cross-encoder
FlagReranker(FLAG_RERANKER_MODEL, use_fp16=True, device="cuda")

# BERTScore judge
BERTScorer(model_type=BERTSCORE_MODEL, lang="en", device="cuda")