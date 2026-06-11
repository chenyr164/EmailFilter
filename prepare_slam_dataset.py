import argparse
import csv
from pathlib import Path


BASE_DIR = Path(__file__).resolve().parent
DEFAULT_SLAM_ROOT = BASE_DIR / "data" / "slam_dataset"
DEFAULT_OUTPUT = BASE_DIR / "data" / "processed_slam.csv"


def read_lines(path: Path) -> list[str]:
    return [line.strip() for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def convert_slam_dataset(slam_root: Path, output_path: Path, include_ham_100: bool = False) -> None:
    files = [
        (0, slam_root / "ham_5000.utf8"),
        (1, slam_root / "spam_5000.utf8"),
    ]
    if include_ham_100:
        files.insert(0, (0, slam_root / "ham_100.utf8"))

    rows: list[tuple[int, str]] = []
    seen: set[tuple[int, str]] = set()

    for label, path in files:
        if not path.exists():
            raise FileNotFoundError(f"Cannot find dataset file: {path}")
        for text in read_lines(path):
            row = (label, text)
            if row in seen:
                continue
            seen.add(row)
            rows.append(row)

    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=["label", "text"])
        writer.writeheader()
        for label, text in rows:
            writer.writerow({"label": label, "text": text})

    ham_count = sum(1 for label, _ in rows if label == 0)
    spam_count = sum(1 for label, _ in rows if label == 1)
    print(f"Saved {len(rows)} rows to {output_path}")
    print(f"Ham: {ham_count}, Spam: {spam_count}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Convert SLAM spam dataset to CSV")
    parser.add_argument("--slam-root", type=Path, default=DEFAULT_SLAM_ROOT)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--include-ham-100", action="store_true")
    args = parser.parse_args()

    convert_slam_dataset(args.slam_root, args.output, args.include_ham_100)


if __name__ == "__main__":
    main()
