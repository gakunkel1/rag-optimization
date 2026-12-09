import os
from dotenv import load_dotenv
load_dotenv()

from utils.reranking.base import Reranker
from models.common import RerankedChunk

import re
import ollama
from qdrant_client import models

LLM_RERANKER_MODEL = os.getenv('LLM_RERANKER_MODEL')
LLM_RERANKER_NUM_CTX = int(os.getenv('LLM_RERANKER_NUM_CTX'))
PASSAGE_TEXT_KEY = os.getenv('PASSAGE_TEXT_KEY')

# Defaults used in Figure 3 by Sun et al., 2024
LLM_RERANKER_WINDOW_SIZE = int(os.getenv('LLM_RERANKER_WINDOW_SIZE'))
LLM_RERANKER_STEP_SIZE = int(os.getenv('LLM_RERANKER_STEP_SIZE'))
LLM_RERANKER_MAX_PASSAGE_WORDS = int(os.getenv('LLM_RERANKER_MAX_PASSAGE_WORDS'))

# Based on Sun et al. (2024) - RankGPT
SYSTEM_PROMPT = (
    'You are RankGPT, an intelligent assistant that can rerank passages '
    'based on their relevancy to the query.'
)

class LlmReranker(Reranker):
    def __init__(self, model: str = LLM_RERANKER_MODEL, host: str | None = None):
        super().__init__()
        self.model = model
        self.client = ollama.Client(host=host) if host else ollama.Client()
        
    @property
    def reranker_tier(self) -> str:
        return 'llm_reranker'
    
    @staticmethod
    def _passage_text(p: models.ScoredPoint) -> str:
        text = (p.payload or {}).get(PASSAGE_TEXT_KEY, '') or ''
        if LLM_RERANKER_MAX_PASSAGE_WORDS <= 0:
            return text
        # Truncate text to LLM_RERANKER_MAX_PASSAGE_WORDS words
        return ' '.join(text.split()[:LLM_RERANKER_MAX_PASSAGE_WORDS])
    
    @staticmethod
    def _build_reranker_messages(query: str, passage_texts: list[str]) -> list[dict]:
        """Permutation generation instruction (chat). Inspired by Appendix A.5 of Sun et al. (2024)

        Args:
            query (str): The query being reranked for
            passage_texts (list[str]): The texts being reranked

        Returns:
            list[dict]: Simulated message history for LLM
        """
        num = len(passage_texts)
        messages = [
            {'role': 'system', 'content': SYSTEM_PROMPT},
            {'role': 'user', 'content': (
                f'I will provide you with {num} passages, each indicated by number '
                f'identifier []. Rank them based on their relevance to query: {query}.'
            )},
            {'role': 'assistant', 'content': 'Okay, please provide the passages.'}
        ]
        for i, text in enumerate(passage_texts, start=1):
            messages.append({'role': 'user', 'content': f'[{i}] {text}'})
            messages.append({'role': 'assistant', 'content': f'Received passage [{i}].'})
        messages.append({'role': 'user', 'content': (
            f'Search Query: {query}.\n'
            f'Rank the {num} passages above based on their relevance to the search query. '
            'The passages should be listed in descending order using identifiers, and the '
            'most relevant passages should be listed first, and the output format should be '
            '[] > [], e.g., [1] > [2]. Only response the ranking results, do not say any '
            'word or explain.'
        )})
        return messages
    
            
    @staticmethod
    def _parse_permutation(response: str, n: int) -> list[int]:
        """Map '[2] > [1] > [3]' to 0-based indices [1, 0, 2].
        
        Drop any invalid or duplicate ID, then append any missing IDs in original order.

        Args:
            response (str): LLM response
            n (int): Window length

        Returns:
            list[int]: Order
        """
        ids = re.findall(r'\[(\d+)\]', response) or re.findall(r'\d+', response)
        order: list[int] = []
        for tok in ids:
            ix = int(tok) - 1
            if 0 <= ix < n and ix not in order:
                order.append(ix)
        order += [i for i in range(n) if i not in order]
        return order
            
    def _rank_window(self, query: str, window: list[models.ScoredPoint]) -> list[int]:
        messages = self._build_reranker_messages(
            query,
            [self._passage_text(p) for p in window]
        )
        resp = self.client.chat(
            model=self.model,
            messages=messages,
            options={
                'temperature': 0,
                'seed': 42,
                'num_ctx': LLM_RERANKER_NUM_CTX,
                'num_predict': 8 * len(window) + 16
            },
            keep_alive='10m',
        )
        if resp.prompt_eval_count >= LLM_RERANKER_NUM_CTX - (8 * len(window) + 16):
            print(f"Warning: reranker prompt may have been truncated ({resp.prompt_eval_count} tokens)")
        return self._parse_permutation(resp.message.content, len(window))
    
    def rerank(self, passages: list[models.ScoredPoint], query_text: str) -> list[RerankedChunk]:
        # Sliding window permutation generation strategy
        # "Is ChatGPT Good at Search? Investigating Large Language Models as Re-Ranking Agents"
        # (Sun et al., 2024) https://arxiv.org/pdf/2304.09542
        passages = list(passages)
        n = len(passages)
        
        if n > 1:
            w = min(LLM_RERANKER_WINDOW_SIZE, n)
            end = n        
        
            # Rank last w passages and slide forward by step size s
            while True:
                start = max(end - w, 0)
                end = start + w
                window = passages[start:end]
                order = self._rank_window(query_text, window)
                passages[start:end] = [window[i] for i in order]
                if start == 0:
                    break
                end -= LLM_RERANKER_STEP_SIZE
        
        return [
            RerankedChunk(
                chunk_id=p.payload.get('chunk_id'),
                reranker_rank=ix + 1,
                reranker_score=None
            ) for ix, p in enumerate(passages)
        ]