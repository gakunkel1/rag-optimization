from collections.abc import Callable
from models.qasper import QasperAnswer, QasperAnswers

def extract_annotator_ground_truth(annotator_answer: QasperAnswer) -> str | None:
    if annotator_answer.unanswerable:
        return None
    
    # Free-form answer if provided
    if annotator_answer.free_form_answer and len(annotator_answer.free_form_answer.strip()) > 0:
        return annotator_answer.free_form_answer.strip()
    
    # Extractive spans joined into a single text sequence
    if annotator_answer.extractive_spans and len(annotator_answer.extractive_spans) > 0:
        return " ".join(span.strip() for span in annotator_answer.extractive_spans if span.strip())
    
    # Yes/no answers (convert boolean to string)
    if annotator_answer.yes_no is not None:
        return "yes" if annotator_answer.yes_no else "no"
    
    return None

def compute_generation_metric(
    metric_function: Callable[[str, str], float],
    predicted_answer: str,
    question_row: dict
) -> float:
    answers = QasperAnswers.model_validate(question_row.get('answers', {}))
    
    # Get ground-truth answers for all annotators
    reference_answers = []
    all_unanswerable = True
    
    # Get the answer string for each annotator
    for a in answers.answer:
        if not a.unanswerable:
            all_unanswerable = False
            gt_text = extract_annotator_ground_truth(a)
            if gt_text:
                reference_answers.append(gt_text)
                
    # If all annotators marked question unanswerable
    if all_unanswerable:
        # If prediction is also empty or unanswerable, score 1.0, else 0.0
        return 1.0 if not predicted_answer \
            or predicted_answer.strip() == "" \
            or predicted_answer.strip().lower() == "unanswerable" \
            else 0.0
            
    # If there is no ground-truth answer available
    if not reference_answers:
        return 0.0
    
    # If the predicted answer is empty/missing but the question is answerable
    if not predicted_answer or predicted_answer.strip() == "":
        return 0.0
    
    # Take the maximum score across all human annotators
    scores = [metric_function(ref, predicted_answer) for ref in reference_answers]
    return max(scores)