from collections import defaultdict
from datetime import datetime
import traceback
import statistics
import pandas as pd
from pymongo.errors import BulkWriteError

from models.common import MongoChunk
from utils.common.batch import batched
from utils.chunking.fixed_size import FixedSizeChunker
from utils.chunking.recursive_char import RecursiveCharChunker
from utils.chunking.semantic import SemanticChunker, iter_texts
from utils.db.mongo import gen_find_results, insert_one_item, load_to_mongo, reset_mongo
from utils.retrieval.token_length import LengthMeasurer


def chunk_documents(db_name: str, document_collection_name: str = "corpus", full_text_field: str = "body") -> None:
    """Execute all 3 chunking methods on a dataset. Save all chunks to MongoDB. One collection per chunking strategy.

    Args:
        db_name (str): Database name ("qasper" or "multihop")
        document_collection_name (str, optional): Name of collection containing the documents/corpus. Defaults to "corpus".
        full_text_field (str, optional): The name of the field containing the full document text. Defaults to "body".

    Returns:
        None
    """
    DOC_BATCH_SIZE = 64
    WRITE_BATCH_SIZE = 2000
    
    COLLECTIONS = {
        "fixed_size": "chunks_fixed_size",
        "recursive_char": "chunks_recursive_char",
        "semantic": "chunks_semantic",
    }

    buffers: dict[str, list] = defaultdict(list)
    
    def queue(collection: str, records: list[dict], write_batch_size: int = WRITE_BATCH_SIZE) -> None:
        """Add records to the queue to be loaded to MongoDB.

        Args:
            collection (str): The collection name to be loaded
            records (list[dict]): List of records
            write_batch_size (int, optional): The maximum number of records per batch. Defaults to WRITE_BATCH_SIZE.
        """
        buffers[collection].extend(records)
        if len(buffers[collection]) >= write_batch_size:
            flush(collection)
    
    def flush(collection: str = None) -> None:
        """Load current buffer records to MongoDB.

        Args:
            collection (str, optional): The collection name to flush. Defaults to None.
        """
        for name in [collection] if collection else list(buffers):
            records = buffers.pop(name, [])
            if not records:
                continue
            try:
                load_to_mongo(db_name, name, records, silent=True, ordered=False)
            except BulkWriteError as e:
                failures = e.details.get("writeErrors", [])
                print(f"{len(failures)} of {len(records)} records failed for {name}")
                insert_one_item(db_name, "chunking_errors", {
                    "chunking_method": name.removeprefix("chunks_"),
                    "error_message": f"{len(failures)} of {len(records)} records failed",
                    "document_ids": sorted({
                        f.get("op", {}).get("document_id") for f in failures
                    }),
                    "write_errors": [
                        {"code": f.get("code"), "errmsg": f.get("errmsg")} for f in failures
                    ],
                    "timestamp": datetime.now(),
                })
            except Exception:
                print(f"{name} batch failed entirely")
                insert_one_item(db_name, "chunking_errors", {
                    "chunking_method": name.removeprefix("chunks_"),
                    "error_message": traceback.format_exc(),
                    "document_ids": sorted({r.get("document_id") for r in records}),
                    "timestamp": datetime.now(),
                })
                
    print(f"\nCreating {db_name} chunks")
    
    # Clear MongoDB collections (chunk collections and chunking stat collections)
    for name in ("stats", "chunking_errors", *COLLECTIONS.values()):
        reset_mongo(db_name, name)
        
    # Initialize chunkers
    fixed_size_chunker = FixedSizeChunker()
    recursive_char_chunker = RecursiveCharChunker()
    semantic_chunker = SemanticChunker()
    
    # Calculate global splitting percentile for SemanticChunker
    p = semantic_chunker.calculate_global_percentile(
        iter_texts(
            gen_find_results(
                db_name,
                document_collection_name,
                projection={full_text_field: 1}
            ),
            full_text_field
        )
    )

    # Initialize MongoDB cursor
    cursor = gen_find_results(db_name, document_collection_name, projection={full_text_field: 1})
    
    processed = 0
    
    for batch in batched(cursor, DOC_BATCH_SIZE):
        ids = [d["_id"] for d in batch]
        texts = [d[full_text_field] for d in batch]
    
        chunk_sets = {
            "fixed_size": [fixed_size_chunker.chunk_with_offsets(t) for t in texts],
            "recursive_char": [recursive_char_chunker.chunk_with_offsets(t) for t in texts],
            "semantic": [semantic_chunker.chunk_with_offsets(t) for t in texts],
        }
    
        stats = []
        for i, (document_id, text) in enumerate(zip(ids, texts)):
            stat = {"document_id": document_id, "original_text_length": len(text)}
    
            for method, collection in COLLECTIONS.items():
                chunks = chunk_sets[method][i]
                stat[f"{method}_chunk_count"] = len(chunks)
                stat[f"{method}_chunks_total_length"] = sum(len(c.text) for c in chunks)
                stat[f"{method}_unlocated_chunk_count"] = sum(1 for c in chunks if c.start_char == -1)
    
                queue(collection, [
                    MongoChunk(
                        document_id=document_id,
                        chunk_text=c.text,
                        chunking_method=method,
                        chunk_index=index,
                        chunk_length=len(c.text),
                        chunk_start_char=c.start_char,
                        chunk_end_char=c.end_char
                    ).model_dump()
                    for index, c in enumerate(chunks)
                ],
                write_batch_size=WRITE_BATCH_SIZE)
    
            stats.append(stat)
    
        queue("stats", stats, write_batch_size=WRITE_BATCH_SIZE)
    
        processed += len(batch)
        print(f"Processed {processed} {db_name} documents", end="\r")
    
    flush()
    print(f"\nDone. {processed} documents chunked.")
    
    
def get_chunking_stats() -> pd.DataFrame:
    """Calculate chunking stats:
        - total chunk count
        - mean chunks per document
        - number of single-chunk documents

    Returns:
        pd.DataFrame: Pandas DataFame containing chunk stats
                        (one record per chunking method + dataset combination)
    """
    final_stats = []

    dataset_naming = {
        'qasper': 'QASPER',
        'multihop': 'MultiHop-RAG'
    }

    chunking_naming = {
        'chunks_fixed_size': 'Fixed-Size',
        'chunks_recursive_char': 'Recursive Character',
        'chunks_semantic': 'Semantic'
    }

    lm = LengthMeasurer()

    for db in ['qasper', 'multihop']:
        for col in ['chunks_fixed_size', 'chunks_recursive_char', 'chunks_semantic']: 
            collection_chunk_lengths = []
            collection_chunk_token_lengths = []
            chunks_per_doc = {}
            
            for c in gen_find_results(db, col, projection={'chunk_text': 1, 'document_id': 1}):
                chunk_text = c['chunk_text']
                document_id = c['document_id']
                
                # Get chunk length in characters and tokens
                collection_chunk_token_lengths.append(lm.token_length(chunk_text))
                collection_chunk_lengths.append(len(chunk_text))
                
                # Increment number of chunks associated with this document
                if document_id not in chunks_per_doc:
                    chunks_per_doc[document_id] = 0
                
                chunks_per_doc[document_id] += 1
                
            # Get collection's chunk count
            collection_chunk_count = len(collection_chunk_lengths)
            
            # Proportion of documents with single chunk
            single_chunk_docs = sum(1 for value in chunks_per_doc.values() if value == 1)
            docs_with_20_chunks = sum(1 for value in chunks_per_doc.values() if value > 20)
            avg_chunks_per_doc = sum(chunks_per_doc.values()) / len(chunks_per_doc)
            
            # Save collection stats
            final_stats.append({
                'Dataset': dataset_naming[db],
                'Chunking Method': chunking_naming[col],
                'Chunk Count': collection_chunk_count,
                'Single Chunk Documents': single_chunk_docs,
                'Documents with > 20 Chunks': docs_with_20_chunks,
                'Mean Chunks per Document': avg_chunks_per_doc,
                'Mean Chunk Tokens': sum(collection_chunk_token_lengths) / collection_chunk_count,
                'SD Chunk Tokens': statistics.stdev(collection_chunk_token_lengths),
                'Max Chunk Tokens': max(collection_chunk_token_lengths)
            })
            
    # Create pandas DataFrame
    chunk_stats_df = pd.DataFrame(final_stats)
    return chunk_stats_df