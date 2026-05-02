import json
import os
import logging

logger = logging.getLogger("MELODUB.utils.validation")

def save_json(data, file_path):
    """Saves dictionary to JSON file."""
    try:
        with open(file_path, 'w') as f:
            json.dump(data, f, indent=4)
        logger.info(f"Saved metadata to {file_path}")
    except Exception as e:
        logger.error(f"Error saving JSON {file_path}: {e}")

def validate_path(path, is_file=True):
    """Checks if a path exists."""
    if is_file:
        return os.path.isfile(path)
    return os.path.isdir(path)
