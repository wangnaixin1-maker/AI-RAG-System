import os
from typing import List
from PyPDF2 import PdfReader


def read_txt(file_path: str) -> str:
    """
    兼容 Windows 常见 txt 编码：
    依次尝试 utf-8、gbk、utf-8-sig、latin-1
    """
    encodings = ["utf-8", "utf-8-sig", "gbk", "latin-1"]

    last_error = None
    for enc in encodings:
        try:
            with open(file_path, "r", encoding=enc) as f:
                text = f.read()
                if text and text.strip():
                    return text
        except Exception as e:
            last_error = e

    raise ValueError(f"txt 文件读取失败，可能编码异常: {file_path} | 最后错误: {last_error}")


def read_pdf(file_path: str) -> str:
    reader = PdfReader(file_path)
    texts = []

    for page in reader.pages:
        text = page.extract_text()
        if text and text.strip():
            texts.append(text)

    return "\n".join(texts)


def read_document(file_path: str) -> str:
    ext = os.path.splitext(file_path)[1].lower()

    if ext == ".txt":
        text = read_txt(file_path)
    elif ext == ".pdf":
        text = read_pdf(file_path)
    else:
        raise ValueError(f"不支持的文件类型: {ext}")

    text = text.strip()
    if not text:
        raise ValueError(f"文档存在，但未提取到有效文本: {file_path}")

    return text


def split_text(text: str, chunk_size: int = 300, overlap: int = 50) -> List[str]:
    """
    将长文本切分为多个 chunk，适合后续 embedding 和检索。
    """
    text = text.strip()
    if not text:
        return []

    chunks = []
    start = 0
    text_len = len(text)

    while start < text_len:
        end = min(start + chunk_size, text_len)
        chunk = text[start:end].strip()

        if chunk:
            chunks.append(chunk)

        if end == text_len:
            break

        start = end - overlap
        if start < 0:
            start = 0

    return chunks