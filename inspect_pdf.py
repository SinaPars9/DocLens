import pymupdf
import pdfplumber
import camelot
import hashlib
import os
import tempfile
import pandas as pd
import re
from diskcache import Cache
from langchain_core.documents import Document
from textlens import OCR

OCR_CACHE_VERSION = "v1"
ocr_cache = Cache("ocr_cache")
_OCR_CLIENT = None

def _bbox_overlap_ratio(a, b):
    """Intersection area as a fraction of the smaller of the two boxes."""
    ax0, ay0, ax1, ay1 = a
    bx0, by0, bx1, by1 = b
    iw = max(0.0, min(ax1, bx1) - max(ax0, bx0))
    ih = max(0.0, min(ay1, by1) - max(ay0, by0))
    smaller = min(
        max(0.0, ax1 - ax0) * max(0.0, ay1 - ay0),
        max(0.0, bx1 - bx0) * max(0.0, by1 - by0),
    )
    if smaller <= 0:
        return 0.0
    return (iw * ih) / smaller


def _camelot_bbox(table, pymupdf_page):
    """Camelot's bottom-left bbox -> top-left coordinates, clamped to the page."""
    x0, y0, x1, y1 = table._bbox
    rect = pymupdf_page.rect
    page_height = rect.height
    bbox = (x0, page_height - y1, x1, page_height - y0)
    return (
        min(max(bbox[0], 0.0), rect.width),
        min(max(bbox[1], 0.0), rect.height),
        min(max(bbox[2], 0.0), rect.width),
        min(max(bbox[3], 0.0), rect.height),
    )


def _block_lines_outside_tables(block_dict, table_bboxes, horizontal_overlap=0.5):
    """Rebuild a text block without the lines that sit inside a table.

    Only lines whose centre is vertically inside a table AND that are mostly
    covered by it horizontally are dropped, so the paragraph next to a table
    survives. Returns (x0, y0, x1, y1, text) or None when nothing is left.
    """
    bx0, by0, bx1, by1 = block_dict["bbox"]
    kept = []
    for line in block_dict.get("lines", []):
        lx0, ly0, lx1, ly1 = line["bbox"]
        centre_y = (ly0 + ly1) / 2
        line_width = max(lx1 - lx0, 1e-6)
        inside = False
        for tx0, ty0, tx1, ty1 in table_bboxes:
            if not (ty0 <= centre_y <= ty1):
                continue
            covered = max(0.0, min(lx1, tx1) - max(lx0, tx0))
            if covered / line_width >= horizontal_overlap:
                inside = True
                break
        if inside:
            continue
        text = "".join(span.get("text", "") for span in line.get("spans", [])).strip()
        if text:
            kept.append(text)
    if not kept:
        return None
    return (bx0, by0, bx1, by1, "\n".join(kept))


def is_table_empty(text: str) -> bool:
    return not any(ch.isalnum() for ch in text)


def _normalize_margin_text(text: str) -> str:
    text = re.sub(r"\s+", " ", text).strip().lower()
    return re.sub(r"\d+", "#", text)


def _is_margin_block(block, page_height, margin_ratio=0.08) -> bool:
    _, y0, _, y1 = block[:4]
    return y1 <= page_height * margin_ratio or y0 >= page_height * (1 - margin_ratio)


def find_repeated_margin_texts(pymupdf_doc, min_pages=3, min_ratio=0.5):
    """Find header/footer texts that repeat on most pages (page numbers are ignored)."""
    n_pages = len(pymupdf_doc)
    if n_pages < min_pages:
        return set()

    counts = {}
    for page in pymupdf_doc:
        seen = set()
        for block in page.get_text("blocks"):
            text = block[4].strip()
            if text and _is_margin_block(block, page.rect.height):
                seen.add(_normalize_margin_text(text))
        for text in seen:
            counts[text] = counts.get(text, 0) + 1

    threshold = max(min_pages, min_ratio * n_pages)
    return {text for text, count in counts.items() if count >= threshold}


def _dehyphenate(text: str) -> str:
    return re.sub(r"([a-z])-\s*\n\s*([a-z])", r"\1\2", text)


def _reading_order(elements, page_width, gutter=5):
    """Order (y0, x0, x1, text) blocks: left column then right column when the page has two columns."""
    mid = page_width / 2
    by_position = sorted(elements, key=lambda e: (e[0], e[1]))
    left_count = sum(1 for e in elements if e[2] <= mid + gutter)
    right_count = sum(1 for e in elements if e[1] >= mid - gutter)
    if left_count < 3 or right_count < 3:
        return by_position

    ordered, left, right = [], [], []

    def flush():
        ordered.extend(sorted(left, key=lambda e: (e[0], e[1])))
        ordered.extend(sorted(right, key=lambda e: (e[0], e[1])))
        left.clear()
        right.clear()

    for e in by_position:
        if e[2] <= mid + gutter:
            left.append(e)
        elif e[1] >= mid - gutter:
            right.append(e)
        else:
            flush()
            ordered.append(e)
    flush()
    return ordered


def _with_caption(pymupdf_page, table_bbox, markdown_table, max_gap=60):
    """Prefix a table with the 'Table N' caption block sitting directly above it."""
    tx0, ttop, tx1, _ = table_bbox
    best = None
    for block in pymupdf_page.get_text("blocks"):
        text = " ".join(block[4].split())
        if not re.match(r"Table\s*\d+", text, re.IGNORECASE):
            continue
        bx0, _, bx1, by1 = block[:4]
        gap = ttop - by1
        if 0 <= gap <= max_gap and bx0 < tx1 and bx1 > tx0:
            if best is None or gap < best[0]:
                best = (gap, text)
    if best is None:
        return markdown_table
    return f"{best[1]}\n\n{markdown_table}"


def extract_page_content(pymupdf_page, plumber_page, page_number, pdf_path, repeated_margin_texts=frozenset()):
    """
    Extract text blocks and tables separately from a single page.
    Uses Camelot for tables (lattice), with pdfplumber as fallback.
    """
    tables_text = []
    table_bboxes = []
    rejected_regions = []

    try:
        tables = camelot.read_pdf(pdf_path, pages=str(page_number), flavor="lattice")  # type: ignore
        for table in tables:
            df = table.df
            if df.empty or len(df) < 2:
                continue

            table_bbox = _camelot_bbox(table, pymupdf_page)

            total_words = sum(
                len(str(cell).split()) for row in df.values for cell in row if cell
            )
            total_cells = df.size
            if total_cells > 0 and (total_words / total_cells) > 6:
                rejected_regions.append(table_bbox)
                continue

            df.columns = df.iloc[0]
            df = df[1:]

            markdown_table = df.to_markdown(index=False)

            if is_table_empty(markdown_table):
                rejected_regions.append(table_bbox)
                continue

            tables_text.append(_with_caption(pymupdf_page, table_bbox, markdown_table))
            table_bboxes.append(table_bbox)
    except Exception as e:
        print(f"Camelot failed on page {page_number}: {e}")

    # pdfplumber also covers the regions Camelot did not accept, so a page where
    # Camelot found one table does not lose every other table on it.
    for table_obj in plumber_page.find_tables():
        table_bbox = tuple(table_obj.bbox)
        if any(_bbox_overlap_ratio(table_bbox, bbox) > 0.5 for bbox in table_bboxes):
            continue

        raw_table = table_obj.extract()
        if not raw_table or not raw_table[0] or len(raw_table[0]) < 2:
            continue

        # pdfplumber reports the boxes of a diagram as "tables"; require a
        # table-shaped grid (several populated cells over several rows).
        populated = [
            row_index
            for row_index, row in enumerate(raw_table)
            for cell in row
            if cell and str(cell).strip()
        ]
        if len(populated) < 4 or len(set(populated)) < 2:
            continue

        total_words = sum(
            len(str(cell).split())
            for row in raw_table
            if row
            for cell in row
            if cell
        )
        total_cells = sum(len(row) for row in raw_table if row)
        # Camelot already found a table here and rejected it for having long
        # cells; keep it instead of throwing the content away.
        rescuing = any(
            _bbox_overlap_ratio(table_bbox, region) > 0.5 for region in rejected_regions
        )
        if not rescuing and total_cells > 0 and (total_words / total_cells) > 6:
            continue

        df = pd.DataFrame(raw_table[1:], columns=raw_table[0])
        markdown_table = df.to_markdown(index=False)

        if is_table_empty(markdown_table):
            continue

        tables_text.append(_with_caption(pymupdf_page, table_bbox, markdown_table))
        table_bboxes.append(table_bbox)

    text_elements = []

    for block_dict in pymupdf_page.get_text("dict")["blocks"]:
        if block_dict.get("type") != 0:
            continue

        parsed = _block_lines_outside_tables(block_dict, table_bboxes)
        if parsed is None:
            continue

        bx0, by0, bx1, by1, text = parsed

        if (
            repeated_margin_texts
            and _is_margin_block((bx0, by0, bx1, by1), pymupdf_page.rect.height)
            and _normalize_margin_text(text) in repeated_margin_texts
        ):
            continue

        text_elements.append((by0, bx0, bx1, text))

    text_elements = _reading_order(text_elements, pymupdf_page.rect.width)
    text_content = "\n\n".join(element[3] for element in text_elements)
    text_content = _dehyphenate(text_content)

    return text_content, tables_text

def needs_ocr(pdf_path: str, min_chars_per_page: int = 50) -> bool:
    try:
        with pymupdf.open(pdf_path) as doc:
            n_pages = len(doc)
            if n_pages == 0:
                return False
            total = 0
            for page in doc:
                txt = page.get_text()
                if isinstance(txt, str):
                    total += len(txt.strip())
            return (total / n_pages) < min_chars_per_page
    except Exception as e:
        print(f"[needs_ocr] check failed: {e}")
        return False


def sparse_page_numbers(pdf_path: str, min_chars_per_page: int = 50) -> list:
    try:
        with pymupdf.open(pdf_path) as doc:
            return [p.number + 1 for p in doc if len(p.get_text().strip()) < min_chars_per_page]
    except Exception as e:
        print(f"[sparse_page_numbers] check failed: {e}")
        return []


def _page_to_text(page) -> str:
    for method_name in ("to_markdown", "to_text"):
        method = getattr(page, method_name, None)
        if callable(method):
            try:
                value = method()
                if isinstance(value, str) and value.strip():
                    return value.strip()
            except Exception:
                pass

    
    text = getattr(page, "text", None)
    if isinstance(text, str) and text.strip():
        return text.strip()

    
    blocks = getattr(page, "blocks", None) or []
    parts = []
    for block in blocks:
        block_text = getattr(block, "text", None)
        if isinstance(block_text, str) and block_text.strip():
            parts.append(block_text.strip())
    return "\n\n".join(parts)


def _get_ocr():
    global _OCR_CLIENT
    if _OCR_CLIENT is None:
        _OCR_CLIENT = OCR()
    return _OCR_CLIENT


def _file_md5(pdf_path: str) -> str:
    hasher = hashlib.md5()
    with open(pdf_path, "rb") as f:
        for block in iter(lambda: f.read(65536), b""):
            hasher.update(block)
    return hasher.hexdigest()


def _ocr_cache_key(pdf_path: str, pages) -> str:
    pages_key = "all" if not pages else ",".join(str(p) for p in sorted(pages))
    return f"ocr_{OCR_CACHE_VERSION}_{_file_md5(pdf_path)}_{pages_key}"


def _extract_with_textlens(pdf_path: str, pages=None):
    requested = list(pages) if pages else None
    cache_key = _ocr_cache_key(pdf_path, requested)
    page_texts = ocr_cache.get(cache_key)

    if page_texts is None:
        ocr = _get_ocr()
        if requested:
            result = ocr(pdf_path, pages=requested)
        else:
            result = ocr(pdf_path)

        raw_pages = getattr(result, "pages", None) or []
        print(f"[TextLens] Pages: {len(raw_pages)}, page_count: {getattr(result, 'page_count', '?')}")

        review_attr = getattr(result, "pages_needing_review", None)
        if callable(review_attr):
            try:
                review_attr = review_attr()
            except Exception as e:
                print(f"[TextLens] pages_needing_review() failed: {e}")
                review_attr = None
        if isinstance(review_attr, (list, tuple, set)) and len(review_attr) > 0:
            print(f"[TextLens] Pages needing review: {len(review_attr)}")

        page_texts = {}
        for idx, page in enumerate(raw_pages, start=1):
            content = _page_to_text(page)
            if not content:
                continue

            page_num = getattr(page, "number", idx)
            try:
                page_num = int(page_num)
            except (TypeError, ValueError):
                page_num = idx

            page_texts[page_num] = content

        if not page_texts:
            md = result.to_markdown()
            md = md.strip() if isinstance(md, str) else ""
            if md:
                print("[TextLens] No pages extracted, using whole markdown as fallback.")
                page_texts[1] = md

        ocr_cache.set(cache_key, page_texts)

    documents = []
    for page_num, content in page_texts.items():
        documents.append(
            Document(
                page_content=content,
                metadata={
                    "source": pdf_path,
                    "page": page_num,
                    "type": "text",
                    "table_count": 0,
                    "ocr_applied": True,
                },
            )
        )
    return documents

def load_pdf_documents(pdf_path):
    """
    Create LangChain Documents from a PDF.
    - One Document per page of ordinary text (metadata: type="text").
    - One Document per detected table   (metadata: type="table").
    """
    if needs_ocr(pdf_path):
        print(f"[TextLens] Scanned PDF detected: {os.path.basename(pdf_path)}")
        try:
            docs = _extract_with_textlens(pdf_path)
            if docs:
                print(f"[TextLens] Extracted {len(docs)} pages.")
                return docs
            print("[TextLens] Empty output, falling back to native extraction.")
        except Exception as e:
            print(f"[TextLens] Failed, falling back: {e}")

    ocr_pages = {}
    sparse = sparse_page_numbers(pdf_path)
    if sparse:
        try:
            ocr_pages = {
                d.metadata["page"]: d
                for d in _extract_with_textlens(pdf_path, pages=sparse)
                if d.metadata["page"] in sparse
            }
            print(f"[TextLens] Per-page OCR for pages: {sorted(ocr_pages)}")
        except Exception as e:
            print(f"[TextLens] Per-page OCR failed: {e}")

    documents = []

    with pymupdf.open(pdf_path) as pdf_text, pdfplumber.open(pdf_path) as pdf_tables:

        if len(pdf_text) != len(pdf_tables.pages):
            raise ValueError("The PDF readers returned different page counts.")

        repeated_margin_texts = find_repeated_margin_texts(pdf_text)

        for page_index in range(len(pdf_text)):
            page_number = page_index + 1
            pymupdf_page = pdf_text[page_index]
            plumber_page = pdf_tables.pages[page_index]

            text_content, tables = extract_page_content(
                pymupdf_page, plumber_page, page_number, pdf_path, repeated_margin_texts
            )

            # ---- Document for the page's ordinary text ----
            if page_number in ocr_pages:
                documents.append(ocr_pages[page_number])
            elif text_content.strip():
                documents.append(
                    Document(
                        page_content=text_content,
                        metadata={
                            "source": pdf_path,
                            "page": page_number,
                            "type": "text",
                            "table_count": len(tables),
                        },
                    )
                )

            # ---- One Document per table ----
            for table_index, table_text in enumerate(tables):
                documents.append(
                    Document(
                        page_content=table_text,
                        metadata={
                            "source": pdf_path,
                            "page": page_number,
                            "type": "table",
                            "table_index": table_index,
                        },
                    )
                )

    return documents
