from typing import Any, Dict, Union

def get_field(item: Union[Dict, Any], path: str, default: Any = None) -> Any:
    """
    Retrieve value from a nested dictionary or object using dot notation.
    e.g. "derived.aspects" -> item["derived"]["aspects"]
    """
    parts = path.split(".")
    current = item
    
    for part in parts:
        if isinstance(current, dict):
            if part not in current:
                return default
            current = current[part]
        elif hasattr(current, part):
             current = getattr(current, part)
        else:
            return default
            
    return current

def set_field(item: Union[Dict, Any], path: str, value: Any) -> None:
    """
    Set value in a nested dictionary or object using dot notation.
    Creates nested dictionaries if they don't exist (only for dicts).
    """
    parts = path.split(".")
    current = item
    
    for i, part in enumerate(parts[:-1]):
        if isinstance(current, dict):
            if part not in current:
                current[part] = {}
            current = current[part]
        elif hasattr(current, part):
             current = getattr(current, part)
        else:
             # Cannot stick a dict into a non-dict object easily/safely without more info
             # For now, assume if we hit an object we stop or fail
             raise TypeError(f"Cannot set nested field '{part}' on non-dict object: {type(current)}")
             
    last = parts[-1]
    if isinstance(current, dict):
        current[last] = value
    elif hasattr(current, last):
        setattr(current, last, value)
    else:
        # If object doesn't have attr, we generally can't just set it unless it allows dynamic attrs
        # For our use case (updating extra_data dicts), this should be fine.
        if isinstance(current, dict):
             current[last] = value
        else:
             # Try setting anyway
             try:
                 setattr(current, last, value)
             except Exception as e:
                 raise TypeError(f"Cannot set field '{last}' on {type(current)}: {e}")
