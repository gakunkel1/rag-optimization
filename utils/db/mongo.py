import os
import pymongo
from dotenv import load_dotenv
from bson.objectid import ObjectId
from typing import Generator, Dict, Any, Optional
import pandas as pd

load_dotenv()

# Pool connection to MongoDB
mongo_client = pymongo.MongoClient(os.getenv("MONGO_CONN_STR"))

# Function for clearing collections or databases in MongoDB
def reset_mongo(
  db_name: str = None,
  collection_name: str = None
) -> None:
  """Clear the contents of a MongoDB collection or database."""
  if db_name:
    db = mongo_client[db_name]
    if collection_name:
      col = db[collection_name]
      col.drop()
    else:
      mongo_client.drop_database(db)
  else:
    for db in mongo_client.list_database_names():
      if db not in ['admin', 'config', 'local']:
        mongo_client.drop_database(db)


# Function for loading collections of documents to MongoDB
def load_to_mongo(
  db_name: str,
  collection_name: str,
  documents: list[dict],
  clear_collection: bool = False,
  index_cols: list = None,
  silent: bool = False,
  ordered: bool = True
) -> None:
  """Load a list of documents to a specific MongoDB database and collection using pymongo."""
  # Connect to MongoDB
  db = mongo_client[db_name]
  col = db[collection_name]
  
  # Truncate the collection
  if clear_collection:
    reset_mongo(db_name, collection_name)
  
  # Insert the documents
  col.insert_many(documents, ordered=ordered)
  if not silent:
    print(f'Successfully loaded {len(documents)} documents to [{db_name}].[{collection_name}].')
  
  # Add any specified indexes
  if index_cols:
    for c in index_cols:
      col.create_index(c)
      if not silent:
          print(f'Created index on [{db_name}].[{collection_name}].[{c}].')
  
def insert_one_item(
  db_name: str,
  collection_name: str,
  document: dict
) -> Any:
  """Load a single document to a specific MongoDB database and collection using pymongo."""
  # Connect to MongoDB
  db = mongo_client[db_name]
  col = db[collection_name]
  
  # Insert the document and return the ID
  result = col.insert_one(document)
  return result.inserted_id

def gen_find_results(
  db_name: str,
  collection_name: str,
  query: dict = None,
  projection: dict = None
) -> Generator[Dict[str, Any], None, None]:
  """Generator to access pymongo results."""
  db = mongo_client[db_name]
  col = db[collection_name]
  filter_query = query if query is not None else {}
  cursor = col.find(filter_query, projection, no_cursor_timeout=True)
  yield from cursor
  
def find_results(
  db_name: str,
  collection_name: str,
  query: dict = None,
  projection: dict = None
):
  """Access pymongo results."""
  db = mongo_client[db_name]
  col = db[collection_name]
  filter_query = query if query is not None else {}
  return col.find(filter_query, projection)
  
def find_by_id(
  db_name: str,
  collection_name: str,
  id: str | ObjectId,
  projection: dict = None
):
  db = mongo_client[db_name]
  col = db[collection_name]
  return col.find_one({"_id": id}, projection)

def bulk_update_by_id(
  db_name: str,
  collection_name: str,
  updates_data: list[dict]
):
  """Update MongoDB records in bulk using bulk_write.
  
  Must supply '_id' as a key in each dict in updates_data.
  """
  db = mongo_client[db_name]
  col = db[collection_name]
  
  operations = []
  for data in updates_data:
    operations.append(
      pymongo.UpdateOne(
        {"_id": data["_id"]},
        {"$set": {k: v for k, v in data.items()}}
      )
    )
    
  if operations:
    result = col.bulk_write(operations)
    print(f"Matched: {result.matched_count}")
    print(f"Modified: {result.modified_count}")
    
def update_by_id(
  db_name: str,
  collection_name: str,
  id: str | ObjectId,
  update_data: dict
) -> int:
  """Load a single document to a specific MongoDB database and collection using pymongo."""
  # Connect to MongoDB
  db = mongo_client[db_name]
  col = db[collection_name]
  
  filter_by_id = {"_id": id}
  update_values = {"$set": update_data}
  result = col.update_one(filter_by_id, update_values)
  return result.modified_count

def get_results_to_evaluate(
    db_name: str,
    query: dict = None,
    projection: dict = None,
    collection_name: str = 'pipeline_results'
) -> pd.DataFrame:
    return pd.DataFrame([r for r in find_results(
        db_name,
        collection_name,
        query=query,
        projection=projection
    )])
  
# # Delete field from collection
# import os
# import pymongo
# from dotenv import load_dotenv
# from bson.objectid import ObjectId
# from typing import Generator, Dict, Any, Optional

# load_dotenv()

# # Pool connection to MongoDB
# mongo_client = pymongo.MongoClient(os.getenv("MONGO_CONN_STR"))

# for db_name in ['qasper', 'multihop']:
#     db = mongo_client[db_name]
#     col = db['pipeline_results']

#     result = col.update_many(
#         {}, 
#         {"$unset": {"recall_at_20": "", "ndcg_at_10": ""}}
#     )