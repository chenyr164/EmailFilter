import argparse
import csv
import re
from email import policy
from email.header import decode_header, make_header
from email.parser import BytesParser
from pathlib import Path


BASE_DIR = Path(__file__).resolve().parent
DEFAULT_TREC_ROOT = BASE_DIR / "data" / "trec06c" / "trec06c"
DEFAULT_OUTPUT = BASE_DIR / "data" / "processed.csv"


def decode_bytes(payload: bytes, charset: str | None = None) -> str:
    encodings = ["utf-8", charset, "gb18030", "gbk", "latin1"]
    candidates: list[str] = []
    for encoding in encodings:
        if not encoding:
            continue
        try:
            candidates.append(payload.decode(encoding, errors="replace"))
        except LookupError:
            continue
    if not candidates:
        return payload.decode("utf-8", errors="replace")
    return max(candidates, key=decode_quality_score)


def decode_quality_score(text: str) -> int:
    cjk_count = sum(1 for char in text if "\u4e00" <= char <= "\u9fff")
    mojibake_marks = text.count("锟�") + text.count("閿�") + text.count("閵�") + text.count("閸�") + text.count("閺�")
    return cjk_count - mojibake_marks * 20


def decode_mime_header(value: str | None) -> str:
    if not value:
        return ""
    try:
        return str(make_header(decode_header(value)))
    except Exception:
        return value


def normalize_text(text: str) -> str:
    text = re.sub(r"\s+", " ", text)
    return text.strip()


def extract_text_from_email(path: Path) -> str:
    raw = path.read_bytes()
    message = BytesParser(policy=policy.default).parsebytes(raw)
    subject = decode_mime_header(message.get("Subject"))
    parts: list[str] = []

    if message.is_multipart():
        for part in message.walk():
            content_type = part.get_content_type()
            disposition = part.get_content_disposition()
            if disposition == "attachment":
                continue
            if content_type not in {"text/plain", "text/html"}:
                continue
            payload = part.get_payload(decode=True)
            if payload is None:
                payload_text = str(part.get_payload())
            else:
                payload_text = decode_bytes(payload, part.get_content_charset())
            parts.append(payload_text)
    else:
        payload = message.get_payload(decode=True)
        if payload is None:
            parts.append(str(message.get_payload()))
        else:
            parts.append(decode_bytes(payload, message.get_content_charset()))

    return normalize_text(subject + " " + " ".join(parts))


def iter_index_rows(index_path: Path):
    with index_path.open("r", encoding="utf-8", errors="replace") as f:
        for line_no, line in enumerate(f, start=1):
            line = line.strip()
            if not line:
                continue
            try:
                label_name, relative_path = line.split(maxsplit=1)
            except ValueError:
                print(f"Skip malformed index line {line_no}: {line}")
                continue
            if label_name not in {"spam", "ham"}:
                print(f"Skip unknown label on line {line_no}: {label_name}")
                continue
            yield 1 if label_name == "spam" else 0, relative_path


def convert_trec06c(trec_root: Path, output_path: Path, limit: int | None = None) -> None:
    index_path = trec_root / "full" / "index"
    if not index_path.exists():
        raise FileNotFoundError(f"Cannot find TREC06C index file: {index_path}")

    output_path.parent.mkdir(parents=True, exist_ok=True)
    total = 0
    skipped = 0
    spam_count = 0
    ham_count = 0

    with output_path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=["label", "text"])
        writer.writeheader()

        for label, relative_path in iter_index_rows(index_path):
            if limit is not None and total >= limit:
                break

            email_path = (index_path.parent / relative_path).resolve()
            if not email_path.exists():
                skipped += 1
                continue

            text = extract_text_from_email(email_path)
            if not text:
                skipped += 1
                continue

            writer.writerow({"label": label, "text": text})
            total += 1
            spam_count += int(label == 1)
            ham_count += int(label == 0)

    print(f"Saved {total} emails to {output_path}")
    print(f"Spam: {spam_count}, Ham: {ham_count}, Skipped: {skipped}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Convert TREC06C emails to data/processed.csv")
    parser.add_argument("--trec-root", type=Path, default=DEFAULT_TREC_ROOT)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--limit", type=int, default=None, help="Optional row limit for quick tests")
    args = parser.parse_args()

    convert_trec06c(args.trec_root, args.output, args.limit)


if __name__ == "__main__":
    main()
