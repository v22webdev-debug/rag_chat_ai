import os
from PyPDF2 import PdfReader


def load_file(file_path: str) -> str:
    ext = os.path.splitext(file_path)[1].lower() ## extracts file extension

    try:
        if ext == ".pdf": 
            reader = PdfReader(file_path) ## intializes reader at file path
            text_parts = []

            for page in reader.pages: ## for loop pages value stored as the variable page
                page_text = page.extract_text() ## extracts page text =
                if page_text:
                    text_parts.append(page_text)

            return "\n".join(text_parts).strip()

        if ext == ".txt":
            with open(file_path, "r", encoding="utf-8", errors="ignore") as f:
                return f.read().strip()

        return ""

    except Exception:
        return ""