from dotenv import load_dotenv
import os
load_dotenv()

from collections import defaultdict
from bson.objectid import ObjectId
import pandas as pd

from models.common import MongoChunk
from utils.relevance.base import BaseRelevanceMapper, normalize_text, DATASET_NAMING, CHUNKING_NAMING
from utils.db.mongo import find_by_id, gen_find_results, load_to_mongo

TOKEN_OVERLAP_RELEVANCE_THRESHOLD = int(os.getenv('TOKEN_OVERLAP_RELEVANCE_THRESHOLD'))

class QasperRelevanceMapper(BaseRelevanceMapper):
    db_name: str = "qasper"
    q_collection_name: str = "questions"
    token_overlap_threshold: int = TOKEN_OVERLAP_RELEVANCE_THRESHOLD
    
    def _is_relevant_core(
        self,
        normalized_chunk_text: str,
        prepared_evidence: list[tuple[str, int, int]]
    ) -> tuple[bool, str]:
        """Core logic to determine relevance for QASPER. Returns tuple of (bool (relevance), str (last condition used))"""
        last_condition = "token"
        
        for normalized_evidence_text, uep_char_len, uep_token_len in prepared_evidence:
            condition = "percentage" if uep_token_len * 0.5 < self.token_overlap_threshold else "token"
            last_condition = condition
            
            # Exact containment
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
        QASPER: Chunk overlaps any annotated evidence paragraph
        Exclude unanswerable questions and questions with only figure or table evidence

        Args:
            chunk_collection_name (str): Name of chunk collection
            chunk_id (str): MongoDB ID of chunk
            q_id (str): MongoDB ID of question

        Returns:
            tuple[bool, str]: (is_relevant, condition)
                                Whether chunk is relevant to question and the length condition used
                                (token or percentage)
        """
        chunk = MongoChunk.model_validate(
            find_by_id(self.db_name, chunk_collection_name, ObjectId(chunk_id))
        )
        question = find_by_id(
            self.db_name, self.q_collection_name, ObjectId(q_id),
            projection={"unique_evidence_paragraphs": 1},
        )
        return self._is_relevant_core(
            normalize_text(chunk.chunk_text),
            self.prepare_evidence(question),
        )
        
    def prepare_evidence(self, question: dict) -> list[tuple[str, int, int]]:
        """Normalize evidence text, returning the normalized text and its length in characters & tokens.

        Args:
            question (dict): The question object, with evidence paragraph list as an attribute.

        Returns:
            list[tuple[str, int, int]]: List of tuples containing the normalized text, its character length & token length.
        """
        prepared = []
        for uep in question.get("unique_evidence_paragraphs", []):
            text = normalize_text(uep["text"])
            prepared.append((text, len(text), self._token_length(text)))
        return prepared
    
    
def identify_qasper_relevant_chunks() -> pd.DataFrame:
    db_name = 'qasper'
    query_col_name = 'questions'
    chunk_collections = os.getenv('CHUNK_COLLECTION_NAMES').split(',')

    qrm = QasperRelevanceMapper()

    questions_by_paper: dict[str, list] = defaultdict(list)
    
    # Loop through QASPER questions, retrieving unique evidence paragraphs
    for q in gen_find_results(
        db_name,
        query_col_name,
        projection={"unique_evidence_paragraphs": 1, "paper_id": 1}
    ):
        # Normalize evidence texts and compute their lengths
        evidence = qrm.prepare_evidence(q)
        if not evidence:
            # Unanswerable or figure/table only
            continue
        
        # Save question's ID and evidence with the paper ID
        questions_by_paper[q["paper_id"]].append((q["_id"], evidence))
        
    rows = []
    relevent_chunks_for_question: list[dict] = []
    
    # Loop through chunking methods (MongoDB chunk collections)
    for chunk_col in chunk_collections:
        relevant_chunks = relevant_pairs = total_chunks = 0
        
        # Loop through chunks in the collection
        for chunk in gen_find_results(db_name, chunk_col):
            total_chunks += 1
            
            # Get the questions and their evidence for the chunk's parent document ID
            questions = questions_by_paper.get(chunk["document_id"], ())
            if not questions:
                continue
            
            # Normalize the chunk text
            normalized_chunk_text = normalize_text(chunk["chunk_text"])
            
            hit = False
            for q_id, evidence in questions:
                # Determine whether the chunk text is relevant based on the evidence
                is_rel, condition_used = qrm._is_relevant_core(normalized_chunk_text, evidence)
                if is_rel:
                    relevant_pairs += 1
                    hit = True
                    # Save the chunking method/chunk combination as relevant to the question
                    relevent_chunks_for_question.append({
                        'question_id': str(q_id),
                        'chunking_method': chunk_col,
                        'chunk_id': chunk["_id"],
                        'condition_used': condition_used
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