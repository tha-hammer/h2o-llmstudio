#!/usr/bin/env python
"""Create H2O LLM Studio CSVs from local Rust source trees."""

from __future__ import annotations

import argparse
import csv
import hashlib
from pathlib import Path

DEFAULT_EXTENSIONS = (".rs", ".toml", ".ron")
DEFAULT_EXCLUDED_DIRS = (
    ".git",
    ".hg",
    ".svn",
    ".venv",
    "__pycache__",
    "node_modules",
    "target",
    "venv",
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Build train/validation prompt-answer CSV files for a Rust-only "
            "causal language modeling experiment."
        )
    )
    parser.add_argument(
        "--input-dir",
        type=Path,
        required=True,
        help="Directory containing Rust projects or source files.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("examples/data_rust"),
        help="Directory where train.csv and validation.csv will be written.",
    )
    parser.add_argument(
        "--extensions",
        nargs="+",
        default=list(DEFAULT_EXTENSIONS),
        help="File extensions to include. Defaults to .rs .toml .ron.",
    )
    parser.add_argument(
        "--include-md",
        action="store_true",
        help="Include Markdown files that contain Rust fenced code blocks.",
    )
    parser.add_argument(
        "--exclude-dirs",
        nargs="+",
        default=list(DEFAULT_EXCLUDED_DIRS),
        help="Directory names to skip while walking input-dir.",
    )
    parser.add_argument(
        "--prompt-chars",
        type=int,
        default=4096,
        help="Approximate maximum characters from the file prefix per sample.",
    )
    parser.add_argument(
        "--answer-chars",
        type=int,
        default=2048,
        help="Approximate maximum continuation characters per sample.",
    )
    parser.add_argument(
        "--stride-chars",
        type=int,
        default=2048,
        help="Characters to advance between samples from the same file.",
    )
    parser.add_argument(
        "--min-prompt-chars",
        type=int,
        default=256,
        help="Minimum prefix size required for a sample.",
    )
    parser.add_argument(
        "--min-answer-chars",
        type=int,
        default=128,
        help="Minimum continuation size required for a sample.",
    )
    parser.add_argument(
        "--max-file-bytes",
        type=int,
        default=1_000_000,
        help="Skip individual files larger than this many bytes.",
    )
    parser.add_argument(
        "--validation-fraction",
        type=float,
        default=0.05,
        help="Fraction of files assigned to validation by path hash.",
    )
    return parser.parse_args()


def normalized_extensions(raw_extensions: list[str]) -> set[str]:
    return {
        extension.lower() if extension.startswith(".") else f".{extension.lower()}"
        for extension in raw_extensions
    }


def is_excluded(path: Path, root: Path, excluded_dirs: set[str]) -> bool:
    rel_parts = path.relative_to(root).parts
    return any(part in excluded_dirs for part in rel_parts[:-1])


def should_include(path: Path, extensions: set[str], include_md: bool) -> bool:
    suffix = path.suffix.lower()
    return suffix in extensions or (include_md and suffix in {".md", ".mdx"})


def read_text(path: Path, max_file_bytes: int) -> str | None:
    try:
        if path.stat().st_size > max_file_bytes:
            return None
        text = path.read_text(encoding="utf-8", errors="ignore")
    except OSError:
        return None

    text = text.replace("\r\n", "\n").replace("\r", "\n").replace("\x00", "")
    if not text.strip():
        return None
    return text


def markdown_has_rust(text: str) -> bool:
    lowered = text.lower()
    return "```rust" in lowered or "```rs" in lowered


def choose_split(
    chunk: str, min_prompt_chars: int, max_prompt_chars: int
) -> int | None:
    if max_prompt_chars < min_prompt_chars:
        return None

    split_at = chunk.rfind("\n", min_prompt_chars, max_prompt_chars)
    if split_at == -1:
        split_at = max_prompt_chars
    return split_at


def build_rows_for_file(
    text: str,
    rel_path: Path,
    prompt_chars: int,
    answer_chars: int,
    stride_chars: int,
    min_prompt_chars: int,
    min_answer_chars: int,
) -> list[dict[str, str]]:
    rows: list[dict[str, str]] = []
    sample_index = 0
    start = 0
    window_chars = prompt_chars + answer_chars

    while start + min_prompt_chars + min_answer_chars <= len(text):
        chunk = text[start : start + window_chars]
        max_prompt_chars = min(prompt_chars, len(chunk) - min_answer_chars)
        split_at = choose_split(chunk, min_prompt_chars, max_prompt_chars)
        if split_at is None:
            break

        prefix = chunk[:split_at]
        continuation = chunk[split_at:]
        if len(continuation.strip()) >= min_answer_chars:
            instruction = (
                "Continue this Rust project file. Preserve the existing style and "
                "return only the next code or text for this file.\n\n"
                f"Path: {rel_path.as_posix()}\n\n"
                f"{prefix}"
            )
            rows.append(
                {
                    "instruction": instruction,
                    "output": continuation,
                    "source_path": rel_path.as_posix(),
                    "sample_id": f"{rel_path.as_posix()}:{sample_index}",
                }
            )
            sample_index += 1

        start += stride_chars

    return rows


def validation_bucket(rel_path: Path, validation_fraction: float) -> bool:
    digest = hashlib.sha256(rel_path.as_posix().encode("utf-8")).hexdigest()
    bucket = int(digest[:8], 16) / 0xFFFFFFFF
    return bucket < validation_fraction


def write_csv(path: Path, rows: list[dict[str, str]]) -> None:
    fieldnames = ["instruction", "output", "source_path", "sample_id"]
    with path.open("w", encoding="utf-8", newline="") as fp:
        writer = csv.DictWriter(fp, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def main() -> None:
    args = parse_args()
    input_dir = args.input_dir.expanduser().resolve()
    output_dir = args.output_dir.expanduser().resolve()
    extensions = normalized_extensions(args.extensions)
    excluded_dirs = set(args.exclude_dirs)

    if not input_dir.exists():
        raise SystemExit(f"Input directory does not exist: {input_dir}")
    if args.validation_fraction < 0 or args.validation_fraction >= 1:
        raise SystemExit("--validation-fraction must be >= 0 and < 1")

    train_rows: list[dict[str, str]] = []
    validation_rows: list[dict[str, str]] = []
    files_used = 0

    for path in sorted(input_dir.rglob("*")):
        if not path.is_file():
            continue
        if is_excluded(path, input_dir, excluded_dirs):
            continue
        if not should_include(path, extensions, args.include_md):
            continue

        text = read_text(path, args.max_file_bytes)
        if text is None:
            continue
        if path.suffix.lower() in {".md", ".mdx"} and not markdown_has_rust(text):
            continue

        rel_path = path.relative_to(input_dir)
        rows = build_rows_for_file(
            text=text,
            rel_path=rel_path,
            prompt_chars=args.prompt_chars,
            answer_chars=args.answer_chars,
            stride_chars=args.stride_chars,
            min_prompt_chars=args.min_prompt_chars,
            min_answer_chars=args.min_answer_chars,
        )
        if not rows:
            continue

        files_used += 1
        if validation_bucket(rel_path, args.validation_fraction):
            validation_rows.extend(rows)
        else:
            train_rows.extend(rows)

    if not validation_rows and len(train_rows) > 1:
        validation_rows.append(train_rows.pop())
    if not train_rows and len(validation_rows) > 1:
        train_rows.append(validation_rows.pop())

    if not train_rows or not validation_rows:
        raise SystemExit(
            "Not enough Rust data to create both train and validation CSVs. "
            "Try lowering --min-prompt-chars/--min-answer-chars or adding more files."
        )

    output_dir.mkdir(parents=True, exist_ok=True)
    train_path = output_dir / "train.csv"
    validation_path = output_dir / "validation.csv"
    write_csv(train_path, train_rows)
    write_csv(validation_path, validation_rows)

    print(f"Files used: {files_used}")
    print(f"Train rows: {len(train_rows)} -> {train_path}")
    print(f"Validation rows: {len(validation_rows)} -> {validation_path}")


if __name__ == "__main__":
    main()
