"""Extracts the text layer of a PDF into a plain .txt file, page by page.

Run:
    python3 src/pdf_to_txt.py path/to/file.pdf
    python3 src/pdf_to_txt.py path/to/file.pdf --out path/to/out.txt
    python3 src/pdf_to_txt.py path/to/folder --out path/to/txt_folder   # every .pdf in the folder
"""
import argparse
import sys
from pathlib import Path

from pypdf import PdfReader


def extract_text(pdf_path):
    """The full text of a PDF, pages joined by a blank line. Pages pypdf could not
    extract text from (scanned images with no text layer) contribute nothing, not
    an error, since a PDF mixing scanned and text pages should still yield what text
    exists."""
    reader = PdfReader(pdf_path)
    pages = [page.extract_text() or "" for page in reader.pages]
    return "\n\n".join(pages).strip()


def convert_one(pdf_path, out_path):
    text = extract_text(pdf_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(text, encoding="utf-8")
    return len(text)


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input", help="a .pdf file, or a folder of .pdf files")
    parser.add_argument("--out", default=None,
                         help="output .txt file (single input) or output folder (folder input); "
                              "defaults to the same name/location as the input, with .txt")
    return parser.parse_args()


def main():
    args = parse_args()
    input_path = Path(args.input)

    if input_path.is_dir():
        out_dir = Path(args.out) if args.out else input_path
        pdf_files = sorted(input_path.glob("*.pdf"))
        if not pdf_files:
            print(f"no .pdf files found in {input_path}")
            sys.exit(1)
        for pdf_file in pdf_files:
            out_file = out_dir / (pdf_file.stem + ".txt")
            length = convert_one(pdf_file, out_file)
            print(f"{pdf_file.name} -> {out_file} ({length} characters)")
        return

    if not input_path.exists():
        print(f"no such file: {input_path}")
        sys.exit(1)
    out_file = Path(args.out) if args.out else input_path.with_suffix(".txt")
    length = convert_one(input_path, out_file)
    print(f"{input_path.name} -> {out_file} ({length} characters)")


if __name__ == "__main__":
    main()
