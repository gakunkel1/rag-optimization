from pymongo import MongoClient, UpdateOne
from datasets import load_dataset
from dotenv import load_dotenv
import copy
import os

from utils.db.mongo import gen_find_results

load_dotenv()

def link_evidence_to_doc():
    """Update multihop.queries.evidence_list with associated corpus document _id."""
    client = MongoClient(os.getenv("MONGO_CONN_STR"))
    db = client['multihop']
    queries_col = db['queries']
    corpus_col = db['corpus']

    document_cache = {}

    # Iterate through multihop.queries
    for q in gen_find_results('multihop', 'queries', projection={'_id': 1, 'evidence_list': 1}):
        query_id = q['_id']
        evidence_list = q['evidence_list']
        
        new_evidence_list = []
        
        # Loop through evidence entries
        for i in evidence_list:
            url = i.get('url')
            if url not in document_cache:
                # Find matching documents by URL
                document_matches = list(corpus_col.find({"url": url}, {"_id": 1}))
                if len(document_matches) > 1:
                    print(f"Warning: Multiple matches found for url {url}")
                    continue
                elif len(document_matches) < 1:
                    print(f"Warning: No matches found for url {url}")
                    continue
                else:
                    # Save document_id to cache
                    document_cache[url] = document_matches[0]['_id']
            
            # Get document_id from cache
            document_id = document_cache[url]
            
            # Save the new evidence entry to the new evidence list for the query
            new_evidence_entry = copy.deepcopy(i)
            new_evidence_entry['document_id'] = document_id
            new_evidence_list.append(new_evidence_entry)
            
        # Update the evidence_list with the document_id
        queries_col.update_one({ "_id": query_id }, { "$set": { "evidence_list": new_evidence_list } })
    
    print("Linked Multihop-RAG query evidence to evidence document IDs")