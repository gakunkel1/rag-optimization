from transformers import AutoTokenizer
from dotenv import load_dotenv
import os

load_dotenv()

EMBEDDING_MODEL = os.getenv('EMBEDDING_MODEL')

class LengthMeasurer:
    def __init__(self):
        self.tokenizer = AutoTokenizer.from_pretrained(EMBEDDING_MODEL)
        print(f'Initialized LengthMeasurer with tokenizer model "{EMBEDDING_MODEL}"')
    
    def token_length(self, text: str) -> int:
        tokens = self.tokenizer.encode(text, add_special_tokens=False)
        return len(tokens)