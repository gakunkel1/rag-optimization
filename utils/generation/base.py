import os
from dotenv import load_dotenv
load_dotenv()
import time
from openai import OpenAI
import ollama
from pydantic import BaseModel

OLLAMA_MODEL = os.getenv('OLLAMA_MODEL')
GENERATOR_NUM_CTX = int(os.getenv('GENERATOR_NUM_CTX'))
GENERATOR_NUM_PREDICT = int(os.getenv('GENERATOR_NUM_PREDICT'))

# Adapted from Liu et al. (2023) - Lost in the Middle
SYSTEM_PROMPT = (
    "Answer the question using only the information in the provided passages. "
    "Some passages may be irrelevant; ignore them. Do not use outside knowledge. "
    "If the passages do not contain enough information to answer, respond with exactly: {null_answer}\n"
    "{answer_format}"
)

CLOSED_BOOK_SYSTEM_PROMPT = (
    "Answer the question. "
    "If you do not know the answer, respond with exactly: {null_answer}\n"
    "{answer_format}"
)

ANSWER_FORMATS = {
    "multihop": {
        "null_answer": "Insufficient information.",
        "answer_format": "Answer with a single word or entity (e.g., yes, no, a name, before, after) and no explanation.",
    },
    "qasper": {
        "null_answer": "Unanswerable",
        "answer_format": "For yes/no questions, answer yes or no. Otherwise give a short answer, using wording from the passages where possible, with no explanation.",
    },
}

# Connect to Ollama's native Windows API gateway
LLM_CLIENT = OpenAI(
    base_url=os.getenv('OLLAMA_URL'), 
    api_key="ollama"
)

class GenerationResult(BaseModel):
    answer: str
    latency: float
    system_message: str
    user_message: str
    done_reason: str
    output_tokens: int
    
class GeneratorMessages(BaseModel):
    messages: list[dict]
    system_message_content: str
    user_message_content: str
    

class AnswerGenerator: 
    def __init__(self, model: str | None = None, host: str | None = None):
        self.model = model or OLLAMA_MODEL
        self.client = ollama.Client(host=host) if host else ollama.Client()
        
    @staticmethod
    def _build_generator_messages(question: str, documents: list[str], dataset: str) -> GeneratorMessages:
        fmt = ANSWER_FORMATS[dataset]
        if documents:
            system_message_content = SYSTEM_PROMPT.format(**fmt)
            passages = "\n\n".join(f"Passage [{i}]:\n{c}" for i, c in enumerate(documents, start=1))
            user_message_content = f"{passages}\n\nQuestion: {question}\nAnswer:"
        else:
            system_message_content = CLOSED_BOOK_SYSTEM_PROMPT.format(**fmt)
            user_message_content = f"Question: {question}\nAnswer:"
        messages = [
            {"role": "system", "content": system_message_content},
            {"role": "user", "content": user_message_content}
        ]
        return GeneratorMessages(
            messages=messages,
            system_message_content=system_message_content,
            user_message_content=user_message_content
        )
        
    def generate(self, question: str, documents: list[str], dataset: str) -> GenerationResult:
        """Generate final answer using provided question and documents.

        Args:
            question (str): The question
            documents (list[str]): The reranked chunks/documents
            dataset (str): "qasper" or "multihop"
            
        Returns:
            GenerationResult: The completed generation result
        """
        generator_messages = self._build_generator_messages(
            question,
            documents,
            dataset
        )
        start_time = time.perf_counter()
        resp = self.client.chat(
            model=self.model,
            messages=generator_messages.messages,
            options={
                'temperature': 0,
                'seed': 42,
                'num_ctx': GENERATOR_NUM_CTX,
                'num_predict': GENERATOR_NUM_PREDICT
            },
            keep_alive='10m',
        )
        end_time = time.perf_counter()
        latency = end_time - start_time
        if resp.prompt_eval_count >= GENERATOR_NUM_CTX - GENERATOR_NUM_PREDICT:
            print(f"Warning: generator prompt may have been truncated ({resp.prompt_eval_count} tokens)")
        if resp.done_reason == "length":
            print(f"Warning: answer hit num_predict cap ({GENERATOR_NUM_PREDICT} tokens)")
        
        return GenerationResult(
            answer=resp.message.content.strip(),
            latency=latency,
            system_message=generator_messages.system_message_content,
            user_message=generator_messages.user_message_content,
            done_reason=resp.done_reason,
            output_tokens=resp.eval_count
        )