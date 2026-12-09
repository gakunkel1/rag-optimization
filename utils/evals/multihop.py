from collections.abc import Callable

def compute_generation_metric(
    metric_function: Callable[[str, str], float],
    predicted_answer: str,
    question_row: dict
) -> float:
    answer = question_row.get('answer')
    # If no ground-truth answer available:
    if not answer or answer.strip() == "":
        return 0.0

    # If the question is marked unanswerable
    if answer.strip().lower() == "insufficient information.":
        # If prediction also indicates unanswerable, score 1.0, else 0.0
        return 1.0 if not predicted_answer \
            or predicted_answer.strip() == "" \
            or predicted_answer.strip().lower() == "insufficient information." \
            else 0.0
    
    # If the predicted answer is empty/missing but the question is answerable
    if not predicted_answer or predicted_answer.strip() == "":
        return 0.0
    
    # Take the maximum score across all human annotators
    return metric_function(answer, predicted_answer)
