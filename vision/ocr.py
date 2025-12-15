import logging
from PIL import Image
import pytesseract
import shutil
import os

logger = logging.getLogger(__name__)

class OCRProcessor:
    """
    Wrapper for Tesseract OCR.
    Requires Tesseract to be installed on the system.
    """
    
    def __init__(self):
        self.available = False
        self._configure_tesseract()

    def _configure_tesseract(self):
        # 1. Check if in PATH
        if shutil.which("tesseract"):
            self.available = True
            logger.info("Tesseract OCR detected in PATH.")
            return

        # 2. Check common Windows paths
        common_paths = [
            r"C:\Program Files\Tesseract-OCR\tesseract.exe",
            r"C:\Program Files (x86)\Tesseract-OCR\tesseract.exe",
            os.path.expanduser(r"~\AppData\Local\Tesseract-OCR\tesseract.exe")
        ]
        
        for path in common_paths:
            if os.path.exists(path):
                pytesseract.pytesseract.tesseract_cmd = path
                self.available = True
                logger.info(f"Tesseract OCR detected at: {path}")
                return

        # 3. Final check
        try:
            pytesseract.get_tesseract_version()
            self.available = True
        except Exception:
            logger.warning("Tesseract OCR not found. OCR features will be disabled.")
            logger.warning("To enable OCR, run in terminal: winget install UB-Mannheim.TesseractOCR")

    def extract_text(self, image: Image.Image) -> str:
        """
        Extracts text from a PIL Image.
        """
        if not self.available:
            return ""
            
        try:
            text = pytesseract.image_to_string(image)
            return text.strip()
        except Exception as e:
            logger.error(f"OCR failed: {e}")
            return ""
