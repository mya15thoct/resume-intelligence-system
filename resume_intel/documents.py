"""Load a PDF or an image as a list of pages: a picture, plus the text layer if usable."""
import io
from dataclasses import dataclass
from pathlib import Path

import pymupdf
from PIL import Image, ImageOps

PDF_TYPES = {".pdf"}
IMAGE_TYPES = {".jpg", ".jpeg", ".png"}
MAX_SIDE = 2200  # pixels; enough for small print, keeps requests small
MIN_TEXT_CHARS = 40  # a page with less text than this is read from its picture


@dataclass
class Page:
    number: int  # 1-based
    image: bytes  # JPEG
    text: str | None  # None when the page has no usable text layer


def find_documents(folder: Path) -> dict[str, Path]:
    """Map resume_id -> file. The id is the file name without its extension."""
    files = sorted(
        p for p in folder.iterdir() if p.is_file() and p.suffix.lower() in PDF_TYPES | IMAGE_TYPES
    )
    stems = [p.stem.lower() for p in files]
    documents = {}
    for path in files:
        # cv.pdf next to cv.jpg would write the same output file
        clash = stems.count(path.stem.lower()) > 1
        documents[f"{path.stem}_{path.suffix[1:].lower()}" if clash else path.stem] = path
    return documents


def load_pages(path: Path) -> list[Page]:
    if path.suffix.lower() in IMAGE_TYPES:
        with Image.open(path) as image:
            return [Page(1, _to_jpeg(ImageOps.exif_transpose(image)), None)]
    with pymupdf.open(path) as pdf:
        if pdf.needs_pass:
            raise ValueError("the PDF is password protected")
        return [_load_pdf_page(page) for page in pdf]


def _load_pdf_page(page: pymupdf.Page) -> Page:
    scale = min(200 / 72, MAX_SIDE / max(page.rect.width, page.rect.height))
    pixmap = page.get_pixmap(matrix=pymupdf.Matrix(scale, scale), alpha=False)
    image = Image.frombytes("RGB", (pixmap.width, pixmap.height), pixmap.samples)
    return Page(page.number + 1, _to_jpeg(image), _text_layer(page))


def _text_layer(page: pymupdf.Page) -> str | None:
    text = page.get_text().strip()
    visible = [c for c in text if not c.isspace()]
    if len(visible) < MIN_TEXT_CHARS:
        return None
    # Broken font maps produce replacement or private-use characters
    broken = sum(c == "\ufffd" or "\ue000" <= c <= "\uf8ff" for c in visible)
    if broken / len(visible) > 0.05:
        return None
    # A picture covering the page means a scan; its text layer is only somebody's OCR
    area = abs(page.rect.width * page.rect.height)
    for info in page.get_image_info():
        if abs(pymupdf.Rect(info["bbox"]) & page.rect) > 0.85 * area:
            return None
    return text


def _to_jpeg(image: Image.Image) -> bytes:
    if image.mode in ("RGBA", "LA", "P"):  # transparent areas should be white, not black
        image = image.convert("RGBA")
        white = Image.new("RGBA", image.size, "white")
        image = Image.alpha_composite(white, image)
    image = image.convert("RGB")
    image.thumbnail((MAX_SIDE, MAX_SIDE))
    buffer = io.BytesIO()
    image.save(buffer, "JPEG", quality=90)
    return buffer.getvalue()
