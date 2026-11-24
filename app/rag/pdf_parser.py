
from pathlib import Path

from pypdf import PdfReader


def parse_pdf(file_path: str | Path) -> list[dict]:
    """
    解析 PDF 文件，按页提取文本。

    返回：
    [
        {
            "source": "paper.pdf",
            "page": 1,
            "text": "论文正文..."
        }
    ]
    """
    path = Path(file_path)

    if not path.is_file():
        raise FileNotFoundError(f"PDF 文件不存在: {path}")

    reader = PdfReader(path)
    documents = []

    for page_num, page in enumerate(reader.pages, start=1):
        text = (page.extract_text() or "").strip()

        if not text:
            continue

        documents.append({
            "source": path.name,
            "page": page_num,
            "text": text,
        })

    return documents
