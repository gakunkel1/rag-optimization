import os
from dotenv import load_dotenv

load_dotenv()

import re
import math
import string
from collections import Counter
from bert_score import BERTScorer

# RETRIEVAL AND RERANKING

# Recall@K
def recall_at_k(retrieved_items: list, relevant_items: list, k: int) -> float:
    """Calculate Recall@k. Return Recall@k.

    Args:
        retrieved_items (list): Candidate chunk IDs
        relevant_items (list): Relevant chunk IDs
        k (int): Number of items to consider

    Returns:
        float: Recall@k
    """
    effective_k = min(k, len(retrieved_items))
    top_k = retrieved_items[:effective_k]
    intersection = list(set(relevant_items) & set(top_k))
    return len(intersection) / len(relevant_items)


# nDCG@k
def dcg_at_k(ranked_items: list, relevant_items: list, k: int) -> float:
    """Calculate Discounted Cumulative Gain (DCG)

    Args:
        ranked_items (list): Reranked chunk IDs
        relevant_items (list): Relevant chunk IDs
        k (int): Number of items to consider

    Returns:
        float: DCG@k
    """
    effective_k = min(k, len(ranked_items))
    dcg_at_k = 0
    for i in range(1, effective_k+1):
        rel_i = 1 if ranked_items[i-1] in relevant_items else 0
        dcg_at_k += (rel_i / math.log2(i + 1))
    return dcg_at_k

def ndcg_at_k(ranked_items: list[str], relevant_items: list[str], k: int) -> float:
    """Calculate Normalized Discounted Cumulative Gain (nDCG@k)

    Args:
        ranked_items (list): Reranked chunk IDs
        relevant_items (list): Relevant chunk IDs
        k (int): Number of items to consider

    Returns:
        float: nDCG@k
    """
    effective_k = min(k, len(ranked_items))
    if effective_k == 0:
        return 0.0
    
    # Calculate DCG@k
    dcg_val = dcg_at_k(ranked_items, relevant_items, k)
    
    # Calculate IDCG@k
    ideal_ranked_items = [item for item in ranked_items if item in relevant_items]
    idcg_val = dcg_at_k(ideal_ranked_items, relevant_items, k)
    
    if idcg_val == 0:
        return 0.0
    
    return dcg_val / idcg_val


# MRR@k
def mrr_at_k(ranked_items: list, relevant_items: list, k: int) -> float:
    effective_k = min(k, len(ranked_items))
    
    # Find first relevant item and return its reciprocal rank
    for i in range(1, effective_k + 1):
        if ranked_items[i - 1] in relevant_items:
            return 1.0 / i
        
    # Return zero if no relevant items are found in top-k
    return 0.0


# Hit@k
def hit_at_k(ranked_items: list, relevant_items: list, k: int) -> float:
    effective_k = min(k, len(ranked_items))
    
    # Determine if any item in top-k is relevant
    for i in range(effective_k):
        if ranked_items[i] in relevant_items:
            return 1.0
        
    # Return zero if no relevant items are found in top-k
    return 0.0



# GENERATION

def normalize_answer(s: str) -> str:
    s = s.lower()
    s = re.sub(r"\b(a|an|the)\b", " ", s)
    s = "".join(ch for ch in s if ch not in set(string.punctuation))
    return " ".join(s.split())

# Exact Match
def exact_match(correct_answer: str, predicted_answer: str) -> float:
    normalized_correct_answer = normalize_answer(correct_answer)
    normalized_predicted_answer = normalize_answer(predicted_answer)
    
    # Raise error if no correct answer
    if normalized_correct_answer is None or normalized_correct_answer == "":
        raise ValueError("normalized_correct_answer is None or empty")
    
    # Return 1.0 if exact match
    if normalized_correct_answer == normalized_predicted_answer:
        return 1.0
    
    # Return zero if not an exact match
    return 0.0


# Token-level F1
def token_level_f1(correct_answer: str, predicted_answer: str) -> float:
    predicted_answer_tokens = normalize_answer(predicted_answer).split()
    correct_answer_tokens = normalize_answer(correct_answer).split()
    
    # One or both strings empty
    if not predicted_answer_tokens or not correct_answer_tokens:
        return 1.0 if predicted_answer_tokens == correct_answer_tokens else 0.0
    
    # Compute token frequencies
    pred_counter = Counter(predicted_answer_tokens)
    correct_counter = Counter(correct_answer_tokens)
    
    # Common token counts
    common_tokens = pred_counter & correct_counter
    num_same = sum(common_tokens.values())
    
    if num_same == 0:
        return 0.0
    
    precision = num_same / len(predicted_answer_tokens)
    recall = num_same / len(correct_answer_tokens)
    
    f1 = (2 * precision * recall) / (precision + recall)
    return f1
    

# BERTScore F1
BERTSCORE_MODEL = os.getenv('BERTSCORE_MODEL', 'microsoft/deberta-xlarge-mnli')
BERTSCORE_DEVICE = os.getenv('SENTENCE_TRANSFORMER_DEVICE', 'cuda')

bert_scorer = BERTScorer(model_type=BERTSCORE_MODEL, lang="en", device=BERTSCORE_DEVICE)

def bertscore_f1(correct_answer: str, predicted_answer: str) -> float:
    if not correct_answer or not predicted_answer:
        return 1.0 if correct_answer == predicted_answer else 0.0
    
    # Calculate BERTScore
    P, R, F1 = bert_scorer.score([predicted_answer], [correct_answer])
    
    # Extract scalar
    return F1.item()

def bertscore_f1_batch(pairs: list[tuple[str, str]], batch_size: int = 32) -> list[float]:
    """Score multiple (correct_answer, predicted_answer) pairs in one call."""
    results: list[float | None] = [None] * len(pairs)
    to_score = []

    # Empty-string rule
    for i, (correct, predicted) in enumerate(pairs):
        if not correct or not predicted:
            results[i] = 1.0 if correct == predicted else 0.0
        else:
            to_score.append(i)

    if to_score:
        cands = [pairs[i][1] for i in to_score]
        refs = [pairs[i][0] for i in to_score]
        _, _, F1 = bert_scorer.score(cands, refs, batch_size=batch_size)
        for i, f in zip(to_score, F1.tolist()):
            results[i] = f

    return results