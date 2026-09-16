from pathlib import Path
from typing import List

try:
    from langchain_core.documents import Document
except ImportError:  # pragma: no cover
    from langchain.docstore.document import Document


SOURCE_FILES = {
    "wikivoyage": "data/kb/singapore_wikivoyage.txt",
    "essential_info": "data/kb/singapore_essential_info.txt",
    "itineraries": "data/kb/singapore_itineraries.txt",
}


def load_documents(data_dir: str = "data/kb", chunk_size: int = 900) -> List[Document]:
    docs: List[Document] = []
    kb_path = Path(data_dir)

    for title, relative_path in SOURCE_FILES.items():
        file_path = kb_path / Path(relative_path).name
        if not file_path.exists():
            continue

        content = file_path.read_text(encoding="utf-8")
        source = {
            "title": title,
            "url": _source_url(title),
            "file": str(file_path),
        }
        paragraphs = [paragraph.strip() for paragraph in content.split("\n\n") if paragraph.strip()]
        current_chunk = ""
        chunk_number = 1
        for paragraph in paragraphs:
            candidate = f"{current_chunk}\n\n{paragraph}".strip()
            if current_chunk and len(candidate) > chunk_size:
                docs.append(Document(
                    page_content=current_chunk,
                    metadata={**source, "chunk": chunk_number},
                ))
                chunk_number += 1
                current_chunk = paragraph
            else:
                current_chunk = candidate

        if current_chunk:
            docs.append(Document(
                page_content=current_chunk,
                metadata={**source, "chunk": chunk_number},
            ))

    return docs


def _source_url(title: str) -> str:
    urls = {
        "wikivoyage": "https://en.wikivoyage.org/wiki/Singapore",
        "essential_info": "https://www.visitsingapore.com/travel-tips/essential-travel-information/",
        "itineraries": "https://www.visitsingapore.com/travel-tips/travelling-to-singapore/itineraries/",
    }
    return urls.get(title, "")
