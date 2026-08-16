import os
import pymongo
from typing import Generator, Dict, Any, Optional

# Function for clearing collections or databases in MongoDB
def reset_mongo(
  db_name: str = None,
  collection_name: str = None
) -> None:
  """Clear the contents of a MongoDB collection or database."""
  mongo_client = pymongo.MongoClient(os.getenv("MONGO_CONN_STR"))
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
  index_cols: list = None
) -> None:
  """Load a list of documents to a specific MongoDB database and collection using pymongo."""
  # Connect to MongoDB
  mongo_client = pymongo.MongoClient(os.getenv("MONGO_CONN_STR"))
  db = mongo_client[db_name]
  col = db[collection_name]
  
  # Truncate the collection
  if clear_collection:
    reset_mongo(db_name, collection_name)
  
  # Insert the documents
  col.insert_many(documents)
  print(f'Successfully loaded {len(documents)} documents to [{db_name}].[{collection_name}].')
  
  # Add any specified indexes
  if index_cols:
    for c in index_cols:
      col.create_index(c)
      print(f'Created index on [{db_name}].[{collection_name}].[{c}].')
  

def gen_find_results(
  db_name: str,
  collection_name: str,
  query: dict = None,
  projection: dict = None
) -> Generator[Dict[str, Any], None, None]:
  """Generator to access pymongo results."""
  mongo_client = pymongo.MongoClient(os.getenv("MONGO_CONN_STR"))
  db = mongo_client[db_name]
  col = db[collection_name]
  filter_query = query if query is not None else {}
  cursor = col.find(filter_query, projection)
  yield from cursor