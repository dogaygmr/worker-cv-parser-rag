import os
from pathlib import Path

def read_file(file_path):
    """Reads the content of a file based on its extension."""
    file_extension = Path(file_path).suffix.lower()
    
    if file_extension == '.pdf':
        return read_pdf(file_path)
    elif file_extension == '.docx':
        return read_docx(file_path)
    elif file_extension in ['.png', '.jpg', '.jpeg']:
        return read_image(file_path)
    else:
        raise ValueError(f"Unsupported file format: {file_extension}")

def read_pdf(file_path):
    """Reads content from a PDF file."""
    import pdfplumber
    with pdfplumber.open(file_path) as pdf:
        text = ''
        for page in pdf.pages:
            text += page.extract_text() + '\n'
    return text.strip()

def read_docx(file_path):
    """Reads content from a DOCX file."""
    from docx import Document
    doc = Document(file_path)
    text = '\n'.join([paragraph.text for paragraph in doc.paragraphs])
    return text.strip()

def read_image(file_path):
    """Reads content from an image file using OCR."""
    import pytesseract
    from PIL import Image
    image = Image.open(file_path)
    text = pytesseract.image_to_string(image)
    return text.strip()