import os
from typing import List, Dict, Any
import PyPDF2

from src.utils.logger import setup_logger

logger = setup_logger(__name__)

class DocumentLoader:
    """
    Handles loading text from varied document types (TXT, MD, PDF).
    Returns list of dicts with 'text' and 'metadata'.
    """
    
    SUPPORTED_EXTENSIONS = {'.txt', '.md', '.pdf'}

    def __init__(self, data_dir: str):
        self.data_dir = data_dir

    def load_documents(self) -> List[Dict[str, Any]]:
        """Loads all supported documents in the data directory."""
        documents = []
        if not os.path.exists(self.data_dir):
            logger.warning(f"Directory {self.data_dir} does not exist.")
            return documents

        for filename in os.listdir(self.data_dir):
            file_path = os.path.join(self.data_dir, filename)
            ext = os.path.splitext(filename)[1].lower()
            
            if os.path.isfile(file_path):
                if ext in ['.txt', '.md']:
                    doc = self._load_text_file(file_path, filename)
                    if doc: documents.append(doc)
                elif ext == '.pdf':
                    doc = self._load_pdf_file(file_path, filename)
                    if doc: documents.append(doc)
                else:
                    logger.debug(f"Skipping unsupported file type: {filename}")
                    
        logger.info(f"Loaded {len(documents)} document(s) from {self.data_dir}")
        return documents

    def _load_text_file(self, file_path: str, filename: str) -> Dict[str, Any]:
        try:
            with open(file_path, 'r', encoding='utf-8') as f:
                text = f.read()
            return {"text": text, "metadata": {"source": filename}}
        except Exception as e:
            logger.error(f"Error reading file {filename}: {e}")
            return None

    def _load_pdf_file(self, file_path: str, filename: str) -> Dict[str, Any]:
        text = ""
        try:
            with open(file_path, 'rb') as f:
                reader = PyPDF2.PdfReader(f)
                for page in reader.pages:
                    extracted = page.extract_text()
                    if extracted:
                        text += extracted + "\n"
            return {"text": text, "metadata": {"source": filename}}
        except Exception as e:
            logger.error(f"Error reading PDF {filename}: {e}")
            return None
