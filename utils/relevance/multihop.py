from dotenv import load_dotenv
import os
load_dotenv()

from collections import defaultdict
import pandas as pd
from pprint import pprint
from bson.objectid import ObjectId

from models.common import MongoChunk
from utils.db.mongo import gen_find_results, find_by_id, load_to_mongo
from utils.relevance.base import BaseRelevanceMapper, normalize_text, DATASET_NAMING, CHUNKING_NAMING

TOKEN_OVERLAP_RELEVANCE_THRESHOLD = int(os.getenv('TOKEN_OVERLAP_RELEVANCE_THRESHOLD'))

class MultihopRelevanceMapper(BaseRelevanceMapper):
    db_name: str = "multihop"
    q_collection_name: str = "queries"
    token_overlap_threshold: int = TOKEN_OVERLAP_RELEVANCE_THRESHOLD
    
    def _is_relevant_core(
        self,
        normalized_chunk_text: str,
        prepared_evidence: list[tuple[str, int, int]]
    ) -> tuple[bool, str]:
        """Core logic to determine relevance for MultiHop-RAG. Returns tuple of (bool (relevance), str (last condition used))"""
        last_condition = "token"
        
        for normalized_evidence_text, uep_char_len, uep_token_len in prepared_evidence:
            condition = "percentage" if uep_token_len * 0.5 < self.token_overlap_threshold else "token"
            last_condition = condition
            
            # Prefilter: Exact containment
            if normalized_evidence_text in normalized_chunk_text:
                return (True, condition)
            
            overlap = self._get_longest_overlap(normalized_chunk_text, normalized_evidence_text)
            
            if condition == "percentage":
                if len(overlap) >= uep_char_len * 0.5:
                    return (True, condition)
            else:
                if self._token_length(overlap) >= self.token_overlap_threshold:
                    return (True, condition)
                
        return (False, last_condition)
    
    def is_relevant(self, chunk_collection_name: str, chunk_id: str, q_id: str) -> tuple[bool, str]:
        """
        MultiHop-RAG: Chunk overlaps an annotated evidence sentence in source article. Exclude null queries.

        Args:
            chunk_collection_name (str): Name of chunk collection
            chunk_id (str): MongoDB ID of chunk
            q_id (str): MongoDB ID of query

        Returns:
            tuple[bool, str]: (is_relevant, condition)
                            Whether chunk is relevant to query and the length condition used (token or percentage)
        """
        chunk = MongoChunk.model_validate(
            find_by_id(self.db_name, chunk_collection_name, ObjectId(chunk_id))
        )
        question = find_by_id(
            self.db_name, self.q_collection_name, ObjectId(q_id),
            projection={"evidence_list": 1},
        )
        return self._is_relevant_core(
            normalize_text(chunk.chunk_text),
            self.prepare_evidence(question),
        )
    
    def prepare_evidence(self, question: dict) -> list[tuple[str, int, int]]:
        prepared = []
        for e in question.get("evidence_list", []):
            text = normalize_text(e["fact"])
            prepared.append((text, len(text), self._token_length(text)))
        return prepared
    


def identify_multihop_relevant_chunks() -> pd.DataFrame:
    db_name = 'multihop'
    query_col_name = 'queries'
    chunk_collections = os.getenv('CHUNK_COLLECTION_NAMES').split(',')

    mrm = MultihopRelevanceMapper()

    def source_key(d):
        return d.get("document_id")

    by_source: dict[str, dict] = defaultdict(lambda: defaultdict(list))

    for q in gen_find_results(
        db_name,
        query_col_name,
        projection={"evidence_list": 1}
    ):
        for e in q.get("evidence_list", []):
            fact = e.get("fact")
            if not fact:
                continue
            text = normalize_text(fact)
            by_source[source_key(e)][q["_id"]].append(
                (text, len(text), mrm._token_length(text))
            )
            
    by_source = {src: list(qmap.items()) for src, qmap in by_source.items()}

    rows = []
    relevent_chunks_for_question: list[dict] = []
    
    # Loop through chunking methods (MongoDB chunk collections)
    for chunk_col in chunk_collections:
        relevant_chunks = relevant_pairs = total_chunks = 0
        
        # Loop through chunks in the collection
        for chunk in gen_find_results(db_name, chunk_col):
            total_chunks += 1
            
            candidates = by_source.get(source_key(chunk), ())
            if not candidates:
                continue
            
            # Normalize the chunk text
            normalized_chunk_text = normalize_text(chunk["chunk_text"])
            
            hit = False
            for q_id, evidence in candidates:
                is_rel, _condition = mrm._is_relevant_core(normalized_chunk_text, evidence)
                if is_rel:
                    relevant_pairs += 1
                    hit = True
                    # Save the chunking method/chunk combination as relevant to the question
                    relevent_chunks_for_question.append({
                        'question_id': str(q_id),
                        'chunking_method': chunk_col,
                        'chunk_id': chunk["_id"]
                    })
            relevant_chunks += hit
            
        rows.append({
            "Dataset": DATASET_NAMING[db_name],
            "Chunking Method": CHUNKING_NAMING[chunk_col],
            "Total Chunks": total_chunks,
            "Relevant Chunks": relevant_chunks,
            "Relevant Pairs": relevant_pairs,
            "Relevant Chunks (%)": 100 * relevant_chunks / total_chunks if total_chunks else 0.0
        })
        
    # Save the relevant chunks to MongoDB
    load_to_mongo(
        db_name,
        'relevant_chunks',
        relevent_chunks_for_question,
        clear_collection=True,
        index_cols=['question_id', 'chunking_method']
    )
        
    return pd.DataFrame(rows)