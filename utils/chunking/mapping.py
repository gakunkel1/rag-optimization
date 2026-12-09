def locate_in_text(full_text: str, target_text: str) -> dict:
    """
    Locate the start and end index of a substring within a string.
    
    end_char is exclusive

    Args:
        full_text (str): _description_
        target_text (str): _description_

    Returns:
        dict: _description_
    """
    cursor = -1
    index = full_text.find(target_text, cursor + 1)
    if index == -1:
        return {'start_char': -1, 'end_char': -1}
    return {'start_char': index, 'end_char': index + len(target_text)}