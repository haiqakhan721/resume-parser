import pdfplumber
from pdf2image import convert_from_path
import pytesseract
import docx 
import pypandoc 
from unidecode import unidecode
import re
import logging
import os
from PIL import Image 
from typing import Optional 

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

tesseract_cmd = os.getenv("TESSERACT_CMD", "tesseract")
pytesseract.pytesseract.tesseract_cmd = tesseract_cmd
logger.info(f"Tesseract CMD set to: {pytesseract.pytesseract.tesseract_cmd}")

poppler_path_env = os.getenv("POPPLER_PATH")
logger.info(f"Poppler Path set to: {poppler_path_env}")

def extract_text_from_file(file_path: str, file_type: Optional[str] = None) -> str:
    """
    Extracts text from various file types (PDF, DOCX, DOC, JPEG/PNG/TIFF).
    Requires POPPLER_PATH, TESSERACT_CMD, and system-level Pandoc to be set/installed.
    """
    extracted_text = ""
    file_type = file_type.lower() if file_type else os.path.splitext(file_path)[1].lower()

    try:
        if file_type == ".pdf":
            logger.info(f"Attempting PDF text extraction for: {file_path}")
            try:
                
                with pdfplumber.open(file_path) as pdf:
                    text_pages = []
                    for page in pdf.pages:
                        page_text = page.extract_text()
                        if page_text:
                            text_pages.append(page_text)
                    extracted_text = "".join(text_pages)
                
                cleaned_text_from_pdfplumber = unidecode(extracted_text)
                cleaned_text_from_pdfplumber = re.sub(r'\s+', ' ', cleaned_text_from_pdfplumber).strip()

                if len(cleaned_text_from_pdfplumber) > 50: 
                    logger.info(f"PDFplumber extracted substantial text (length: {len(cleaned_text_from_pdfplumber)}).")
                    return cleaned_text_from_pdfplumber
                else:
                    logger.info(f"PDFplumber extracted insufficient text (length: {len(cleaned_text_from_pdfplumber)}), falling back to OCR for PDF.")

            except Exception as e:
                logger.warning(f"Text-based PDF extraction failed for {file_path}: {e}. Attempting OCR.", exc_info=True)
            
            
            try:
                images = convert_from_path(file_path, dpi=300, poppler_path=poppler_path_env)
                ocr_text = ""
                for i, image in enumerate(images):
                    page_text = pytesseract.image_to_string(image, lang='eng')
                    ocr_text += page_text + "\n"
                extracted_text = ocr_text
                logger.info("OCR (Tesseract+Poppler) extraction for PDF successful.")
            except pytesseract.TesseractNotFoundError:
                raise ValueError("Tesseract OCR engine not found. Cannot process scanned PDFs. Ensure it's installed and TESSERACT_CMD is set correctly.")
            except Exception as e:
                if "PDF to image conversion failed" in str(e) or "poppler" in str(e).lower():
                    raise ValueError(f"Failed to convert PDF to image (Poppler/PDF2Image error): {str(e)}. Ensure Poppler is installed and POPPLER_PATH is set.")
                raise ValueError(f"Failed to perform OCR for PDF: {str(e)}")

        elif file_type == ".docx":
            logger.info(f"Attempting DOCX text extraction for: {file_path}")
            try:
                doc = docx.Document(file_path)
                extracted_text = "\n".join([paragraph.text for paragraph in doc.paragraphs])
                logger.info("DOCX extraction successful.")
            except Exception as e:
                logger.error(f"Failed to extract text from DOCX file: {e}", exc_info=True)
                raise ValueError(f"Failed to extract text from DOCX file: {str(e)}")

        elif file_type == ".doc":
            logger.info(f"Attempting DOC text extraction using pypandoc for: {file_path}")
            try:
                
                extracted_text = pypandoc.convert_file(file_path, 'plain')
                logger.info("DOC extraction successful using pypandoc.")
            except RuntimeError as e:
                
                logger.error(f"Pandoc not found or failed for .doc file: {e}. Ensure Pandoc is installed and accessible in system PATH.", exc_info=True)
                raise ValueError(f"Failed to extract text from .doc file. Ensure Pandoc is installed on your system and its directory is in your PATH: {str(e)}")
            except Exception as e:
                logger.error(f"An unexpected error occurred during pypandoc conversion for .doc file: {e}", exc_info=True)
                raise ValueError(f"Failed to extract text from .doc file: {str(e)}")

        elif file_type in [".jpeg", ".jpg", ".png", ".tiff", ".bmp"]: 
            logger.info(f"Attempting Image (OCR) text extraction for: {file_path}")
            try:
                image = Image.open(file_path)
                extracted_text = pytesseract.image_to_string(image, lang='eng')
                logger.info("Image (OCR) extraction successful.")
            except pytesseract.TesseractNotFoundError:
                raise ValueError("Tesseract OCR engine not found. Cannot process images. Ensure it's installed and TESSERACT_CMD is set correctly.")
            except Exception as e:
                logger.error(f"Failed to perform OCR on image: {e}", exc_info=True)
                raise ValueError(f"Failed to perform OCR on image: {str(e)}")
        
        else:
            raise ValueError(f"Unsupported file type for text extraction: {file_type}")

        cleaned_final_text = unidecode(extracted_text)
        cleaned_final_text = re.sub(r'\s+', ' ', cleaned_final_text).strip()
        
        if not cleaned_final_text or len(cleaned_final_text) < 50:
            raise ValueError(f"No substantial text extracted from file {file_path} of type {file_type}.")

        return cleaned_final_text

    except ValueError: 
        raise
    except Exception as e:
        logger.error(f"An unexpected error occurred during text extraction for {file_path}: {e}", exc_info=True)
        raise ValueError(f"An unexpected error occurred during text extraction: {str(e)}")