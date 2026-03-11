import logging
import sys

def setup_logger(name: str) -> logging.Logger:
    """
    Sets up a standard logger for the application.
    Output goes to stdout with a standard format.
    """
    logger = logging.getLogger(name)
    
    # Avoid adding handlers multiple times
    if logger.handlers:
        return logger
        
    logger.setLevel(logging.INFO)
    
    handler = logging.StreamHandler(sys.stdout)
    handler.setLevel(logging.INFO)
    
    formatter = logging.Formatter(
        '%(asctime)s - %(name)s - %(levelname)s - %(message)s'
    )
    handler.setFormatter(formatter)
    
    logger.addHandler(handler)
    
    return logger

# Convenience central logger
logger = setup_logger("ask-my-docs")
