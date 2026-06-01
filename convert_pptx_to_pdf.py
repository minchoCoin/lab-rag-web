#!/usr/bin/env python3
from __future__ import annotations

import argparse
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

PRESENTATION_EXTENSIONS = {".ppt", ".pptx"}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Convert ppt/pptx files under pptx/ to PDFs using LibreOffice CLI."
    )
    parser.add_argument("--input-dir", type=Path, default=Path("pptx"))
    parser.add_argument("--output-dir", type=Path, default=Path("pdf"))
    parser.add_argument(
        "--libreoffice",
        default=None,
        help="LibreOffice executable path. Default: auto-detect libreoffice/soffice.",
    )
    parser.add_argument("--overwrite", action="store_true", help="Overwrite existing PDFs.")
    parser.add_argument("--limit", type=int, default=None, help="Convert only first N files.")
    return parser.parse_args()


def find_libreoffice(explicit: str | None) -> str:
    if explicit:
        path = shutil.which(explicit) or explicit
        if Path(path).exists() or shutil.which(path):
            return path
        raise SystemExit(f"LibreOffice executable not found: {explicit}")

    for name in ("libreoffice", "soffice"):
        path = shutil.which(name)
        if path:
            return path
    raise SystemExit("LibreOffice CLI not found. Install libreoffice or pass --libreoffice.")


def find_presentations(input_dir: Path) -> list[Path]:
    return sorted(
        path
        for path in input_dir.rglob("*")
        if path.is_file() and path.suffix.lower() in PRESENTATION_EXTENSIONS
    )


def convert_one(
    libreoffice: str,
    source: Path,
    input_dir: Path,
    output_dir: Path,
    overwrite: bool,
) -> tuple[bool, Path, str]:
    relative = source.relative_to(input_dir)
    target_dir = output_dir / relative.parent
    target_pdf = target_dir / f"{source.stem}.pdf"

    if target_pdf.exists() and not overwrite:
        return False, target_pdf, "skip"

    target_dir.mkdir(parents=True, exist_ok=True)

    with tempfile.TemporaryDirectory(prefix="lo-pdf-") as temp_dir:
        temp_path = Path(temp_dir)
        cmd = [
            libreoffice,
            "--headless",
            "--convert-to",
            "pdf",
            "--outdir",
            str(temp_path),
            str(source),
        ]
        completed = subprocess.run(cmd, text=True, capture_output=True, check=False)
        if completed.returncode != 0:
            message = (completed.stderr or completed.stdout).strip()
            return False, target_pdf, f"error: {message}"

        produced = temp_path / f"{source.stem}.pdf"
        if not produced.exists():
            candidates = sorted(temp_path.glob("*.pdf"))
            if not candidates:
                return False, target_pdf, "error: LibreOffice did not create a PDF"
            produced = candidates[0]

        shutil.move(str(produced), str(target_pdf))
        return True, target_pdf, "converted"


def main() -> int:
    args = parse_args()
    input_dir = args.input_dir.resolve()
    output_dir = args.output_dir.resolve()

    if not input_dir.is_dir():
        print(f"Input directory does not exist: {input_dir}", file=sys.stderr)
        return 2

    libreoffice = find_libreoffice(args.libreoffice)
    files = find_presentations(input_dir)
    if args.limit is not None:
        files = files[: args.limit]

    if not files:
        print(f"No ppt/pptx files found under {input_dir}")
        return 0

    print(f"LibreOffice : {libreoffice}")
    print(f"Input       : {input_dir}")
    print(f"Output      : {output_dir}")
    print(f"Files       : {len(files)}")

    converted = 0
    skipped = 0
    failed = 0

    for index, source in enumerate(files, start=1):
        ok, target, status = convert_one(
            libreoffice=libreoffice,
            source=source,
            input_dir=input_dir,
            output_dir=output_dir,
            overwrite=args.overwrite,
        )
        rel_source = source.relative_to(input_dir)
        rel_target = target.relative_to(output_dir)
        if status == "skip":
            skipped += 1
        elif ok:
            converted += 1
        else:
            failed += 1
        print(f"[{index}/{len(files)}] {status}: {rel_source} -> {rel_target}")

    print()
    print(f"Converted: {converted}")
    print(f"Skipped  : {skipped}")
    print(f"Failed   : {failed}")
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
