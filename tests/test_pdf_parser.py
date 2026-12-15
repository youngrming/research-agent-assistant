
from types import SimpleNamespace
from unittest.mock import patch

import pytest

from app.rag.pdf_parser import parse_pdf


def test_parse_pdf_extracts_pages(tmp_path):
    pdf_path = tmp_path / "paper.pdf"
    pdf_path.touch()

    pages = [
        SimpleNamespace(extract_text=lambda: " First page "),
        SimpleNamespace(extract_text=lambda: None),
        SimpleNamespace(extract_text=lambda: " Third page "),
    ]

    with patch("app.rag.pdf_parser.PdfReader") as mock_reader:
        mock_reader.return_value.pages = pages
        result = parse_pdf(pdf_path)

    assert result == [
        {
            "source": "paper.pdf",
            "page": 1,
            "text": "First page",
        },
        {
            "source": "paper.pdf",
            "page": 3,
            "text": "Third page",
        },
    ]


def test_parse_pdf_missing_file(tmp_path):
    with pytest.raises(FileNotFoundError):
        parse_pdf(tmp_path / "missing.pdf")
