from pymongo import MongoClient
import os
from pprint import pprint
from dotenv import load_dotenv
import re

load_dotenv()

def normalize_text(text: str) -> str:
    """Replace newlines, dollar signs, and multiple spaces."""
    if not text:
        return ""
    # Replace \n and $ with space
    text = re.sub(r'[\n\$]', ' ', text)
    # Replace multiple spaces with single space, strip ends
    return re.sub(r'\s+', ' ', text).strip()


def validate_evidence_paragraphs() -> None:
    """Validate that each question's evidence paragraphs exist in the paper's full document_text."""
    client = MongoClient(os.getenv("MONGO_CONN_STR"))
    db = client['qasper']
    questions_col = db['questions']
    papers_col = db['papers']

    paper_cache = {}
    issues_found = []

    for q in questions_col.find({}, {"_id": 1, "paper_id": 1, "unique_evidence_paragraphs": 1}):
        question_id = q['_id']
        paper_id = q['paper_id']
        paragraphs = q.get('unique_evidence_paragraphs') or []
        
        if not paragraphs:
            continue
        
        if paper_id not in paper_cache:
            paper = papers_col.find_one({"_id": paper_id}, {"document_text": 1})
            if paper and 'document_text' in paper:
                paper_cache[paper_id] = paper['document_text']
            else:
                paper_cache[paper_id] = None
                
        document_text = paper_cache[paper_id]
        
        if not document_text:
            print(f"Warning: Paper {paper_id} not found or missing text for Question {question_id}")
            continue
        
        # Normalize document text
        norm_doc_text = normalize_text(document_text)
        
        missing_paragraphs = []
        for para in paragraphs:
            # Normalize evidence
            norm_para = normalize_text(para)
            if norm_para not in norm_doc_text:
                missing_paragraphs.append(para)
                
        if missing_paragraphs:
            issues_found.append({
                "question_id": question_id,
                "paper_id": paper_id,
                "missing_paragraphs": missing_paragraphs
            })
            
    print(f"Validation complete. Found {len(issues_found)} questions with missing evidence paragraphs.")

    if issues_found:
        pprint(issues_found[:10])