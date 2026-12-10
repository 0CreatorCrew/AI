"""폴더 하나를 RAG에 적재한다. 폴더 이름이 Qdrant 별칭이 된다 (data/SOP → capa_sop).

uv run --no-sync --with pymupdf python scripts/upload_rag.py data/SOP [--dry-run]
"""

import argparse
import re
import shlex
import subprocess
from collections import Counter
from pathlib import Path

import pymupdf
import pypdf

import capa_sources as sources

ROOT = sources.ROOT
# kordoc으로 파싱하는 기본 검색 자료. 나머지 폴더는 이 파일이 직접 PDF를 자른다.
KGMP_DIR = ROOT / "data/KGMP"
WORDS = 120
REFERENCES = re.compile(r"(?m)^References\s*$")
ABSTRACT = re.compile(r"\bABSTRACT\b|\bAbstract:")
# 마침표 뒤 대문자·한글·괄호로 시작하면 문장 경계로 본다. Fig. 1, e.g. 처럼 숫자·소문자가 이어지면 나누지 않는다.
SENTENCE_END = re.compile(r"(?<=[.!?])\s+(?=[A-Z가-힣(\[])")
SUBHEADING = re.compile(r"\d+\.\d+ [^.]{1,25}")
# ponytail: PDF는 줄바꿈이 단어 중간인지 알려주지 않는다. 현재 PDF에서 단어가 끊긴 곳만 붙인다.
BROKEN_WORDS = {"품질관 리기준": "품질관리기준", "예방조치 (PA)를": "예방조치(PA)를",
                "공정 엔지니어 가 ": "공정 엔지니어가 ", "채택 하지": "채택하지"}


def join_words(text):
    text = " ".join(text.split())
    for broken, word in BROKEN_WORDS.items():
        text = text.replace(broken, word)
    return text


# 절 제목이 있는 한국어 문서(SOP)


def page_blocks(page):
    """쪽의 줄과 표를 위에서부터 (스타일, 텍스트)로 낸다. 표는 행마다 '셀 | 셀'로 편다."""
    items = []
    tables = page.find_tables().tables
    for table in tables:
        for i, row in enumerate(table.extract()):
            items.append((table.bbox[1] + i / 1000, "", " | ".join(join_words(cell or "") for cell in row)))
    for block in page.get_text("dict")["blocks"]:
        for line in block.get("lines", []):
            x0, y0, x1, y1 = line["bbox"]
            text = "".join(span["text"] for span in line["spans"]).strip()
            inside = any(pymupdf.Rect(t.bbox).contains(pymupdf.Point((x0 + x1) / 2, (y0 + y1) / 2)) for t in tables)
            if not text or inside:
                continue
            size = max(span["size"] for span in line["spans"])
            style = ("Title" if size > 16 else "Heading1" if size > 13
                     else "Heading2" if SUBHEADING.fullmatch(text) else "")
            items.append((y0, style, text))
    return [(style, text) for _, style, text in sorted(items, key=lambda item: item[0])]


def merge_wrapped(lines):
    """문장이 끝나지 않고 오른쪽 끝에서 접힌 줄을 다음 줄과 잇고, 쪽을 넘긴 표의 반복 머리행을 뺀다."""
    out, wrapped, headers = [], False, set()
    for line in lines:
        if " | " in line:
            if line not in headers:
                out.append(line)
            headers.add(line)
            wrapped = False
            continue
        if wrapped:
            out[-1] = join_words(f"{out[-1]} {line}")
        else:
            out.append(line)
        wrapped = len(line) >= 50 and not line.endswith((".", ":"))
    return out


def sections(blocks):
    """Title·Heading1·Heading2를 경계로 절을 나눈다. 절마다 (제목, 상위 절, 하위 절, 본문 줄들)."""
    title, h1, h2, lines, out = "", "", "", [], []
    for style, text in [*blocks, ("Title", "")]:
        if not style:
            lines.append(text)
            continue
        if lines:
            out.append((title, h1, h2, lines))
            lines = []
        if style == "Title":
            title = text
        elif style == "Heading1":
            h1, h2 = text, ""
        else:
            h2 = text
    return out


def section_chunks(path, source, blocks):
    return [{"id": f"{path.stem}-{i}", "kind": title or path.stem, "source": source,
             "location": " > ".join(filter(None, (h1, h2))), "heading": h2 or h1 or title,
             "scope": title or path.stem, "text": "\n".join(merge_wrapped(lines)), "warning": ""}
            for i, (title, h1, h2, lines) in enumerate(sections(blocks), 1)]


# 논문 등 그 밖의 문서


def clean_pages(pages):
    """쪽마다 반복되는 머리글·바닥글 줄과 줄 끝 하이픈을 정리한다."""
    lines = [page.splitlines() for page in pages]
    normalized = Counter(key for page in lines for key in {re.sub(r"\d+", "#", line.strip()) for line in page})
    repeated = {key for key, count in normalized.items() if key and count >= max(3, len(pages) // 2)}
    cleaned = []
    for page in lines:
        text = "\n".join(line for line in page if re.sub(r"\d+", "#", line.strip()) not in repeated)
        cleaned.append(re.sub(r"(\w)-\s*\n\s*(?=[a-z])", r"\1", text))
    return cleaned


def sentence_windows(text):
    """문장을 자르지 않고 WORDS 단어 안팎으로 묶는다."""
    windows, current = [], []
    for sentence in SENTENCE_END.split(" ".join(text.split())):
        if current and len(current) + len(sentence.split()) > WORDS:
            windows.append(" ".join(current))
            current = []
        current += sentence.split()
    if current:
        windows.append(" ".join(current))
    return windows


def window_chunks(path, source, pages, meta):
    title = " ".join((meta.get("/Title") or "").split())
    heading = " · ".join(filter(None, (title, meta.get("/Author")))) or path.stem
    pages = clean_pages(pages)
    # 첫 쪽의 저널·라이선스·소속 정보는 버리고 초록부터 쓴다.
    if abstract := ABSTRACT.search(pages[0]):
        pages[0] = pages[0][abstract.start():]
    chunks, seen = [], set()
    for page_number, page in enumerate(pages, 1):
        # 참고문헌 목록은 근거가 아니므로 그 앞에서 멈춘다.
        body, *rest = REFERENCES.split(page, maxsplit=1)
        for i, text in enumerate(sentence_windows(body), 1):
            # PDF에 같은 단락이 반복 인쇄된 경우 처음 나온 구절만 남긴다.
            if text not in seen:
                seen.add(text)
                chunks.append({"id": f"{path.stem}-p{page_number}-{i}", "kind": title or path.stem, "source": source,
                               "location": f"PDF {page_number}쪽", "heading": heading, "scope": heading,
                               "text": text, "warning": ""})
        if rest:
            break
    return chunks


def pdf_chunks(path):
    source = path.relative_to(ROOT).as_posix()
    with pymupdf.open(path) as document:
        pages = [page.get_text() for page in document]
        chunks = []
        korean = re.search(r"[가-힣]", "".join(pages))
        if korean:
            blocks = [block for page in document for block in page_blocks(page)]
            # 절 제목을 찾지 못한 한국어 PDF는 문장 단위로 묶는다.
            if sum(style == "Heading1" for style, _ in blocks) >= 3:
                chunks = section_chunks(path, source, blocks)
    if not chunks:
        # 영문 논문은 pypdf가 단락 순서를 더 잘 지키고, 한국어는 pymupdf가 띄어쓰기를 보존한다.
        reader = pypdf.PdfReader(path)
        if not korean:
            pages = [page.extract_text() or "" for page in reader.pages]
        chunks = window_chunks(path, source, pages, reader.metadata or {})
    if not chunks:
        raise SystemExit(f"{path.name}에서 텍스트를 추출하지 못했습니다. 스캔본이면 OCR이 필요합니다.")
    return chunks


def upload_corpus():
    """KGMP는 검색 코드와 같은 kordoc 검색 자료를 다시 만들어 적재한다."""
    subprocess.run(shlex.split(sources.BUILD_COMMAND), cwd=ROOT, check=True)
    stamps = tuple((p, p.stat().st_mtime_ns, p.stat().st_size) for p in sources.source_files())
    print("적재 완료 ·", sources._load_index(sources.CORPUS.stat().st_mtime_ns, stamps)[0])


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("folder", type=Path, help="적재할 폴더 (예: data/SOP)")
    parser.add_argument("--dry-run", action="store_true", help="적재하지 않고 구절만 출력")
    args = parser.parse_args()
    folder = args.folder.resolve()
    if not folder.is_dir() or ROOT not in folder.parents:
        raise SystemExit(f"저장소 안의 폴더를 지정하세요. {args.folder}")
    if folder == KGMP_DIR:
        if args.dry_run:
            raise SystemExit("kordoc으로 적재하는 폴더는 --dry-run을 지원하지 않습니다.")
        return upload_corpus()
    alias = f"capa_{folder.name.lower()}"
    if alias in sources.CORPUS_ALIASES:
        raise SystemExit(f"{alias}는 이미 다른 용도로 쓰는 이름입니다. 폴더 이름을 바꾸세요.")
    paths = sorted(folder.glob("*.pdf"))
    if not paths:
        raise SystemExit(f"{args.folder}에 PDF가 없습니다.")
    chunks = [chunk for path in paths for chunk in pdf_chunks(path)]
    if args.dry_run:
        for chunk in chunks:
            print(f"## {chunk['id']} · {chunk['location']}\n{chunk['text']}\n")
        return
    # 컬렉션 이름이 내용 해시라 같은 파일은 재적재 없이 그대로, 바뀌면 새 컬렉션으로 별칭을 옮긴다.
    collection = sources._index_collection(chunks, prefix=f"{alias}_")
    client = sources._qdrant_client()
    sources.publish_aliases(client, {alias: collection})
    count = client.count(alias, exact=True).count
    if count != len(chunks) or sources.collection_aliases(client).get(alias) != collection:
        raise SystemExit(f"적재 검증 실패 · {collection} · {count}/{len(chunks)}")
    # 이전 버전 컬렉션은 새 적재를 확인한 뒤에만 지운다. 이름이 비슷한 다른 폴더의 컬렉션은 건드리지 않는다.
    old_version = re.compile(re.escape(alias) + r"_[0-9a-f]{24}")
    for old in client.get_collections().collections:
        if old_version.fullmatch(old.name) and old.name != collection:
            client.delete_collection(old.name)
            print(f"이전 컬렉션 삭제 · {old.name}")
    print(f"{alias} → {collection} · 구절 {len(chunks)}개 · 문서 {[path.name for path in paths]}")


if __name__ == "__main__":
    blocks = [("Title", "T"), ("Heading1", "1. A"), ("", "x"), ("Heading2", "1.1 B"), ("", "y")]
    assert sections(blocks) == [("T", "1. A", "", ["x"]), ("T", "1. A", "1.1 B", ["y"])]
    assert merge_wrapped(["가" * 50, "나.", "x | y", "x | y"]) == ["가" * 50 + " 나.", "x | y"]
    assert sentence_windows("A b. Fig. 1 shows c. D e.") == ["A b. Fig. 1 shows c. D e."]
    assert len(sentence_windows(" ".join(["Word."] * (WORDS + 5)))) == 2
    main()
