#!/usr/bin/env python3
from __future__ import annotations

import argparse
import shutil
import subprocess
import sys
from pathlib import Path


DEFAULT_PPTX_DIR = Path("pptx")
DEFAULT_MD_DIR = Path("md")


def find_pptx_files(pptx_dir: Path) -> list[Path]:
    return sorted(
        path
        for path in pptx_dir.rglob("*")
        if path.is_file() and path.suffix.lower() == ".pptx"
    )


def build_output_paths(pptx_path: Path, pptx_dir: Path, md_dir: Path) -> tuple[Path, Path]:
    relative_path = pptx_path.relative_to(pptx_dir)
    output_md = md_dir / relative_path.with_suffix(".md")
    image_dir = output_md.with_name(f"{output_md.stem}_images")
    return output_md, image_dir


def convert_one(
    pptx2md_cmd: str,
    pptx_path: Path,
    output_md: Path,
    image_dir: Path,
    extra_args: list[str],
) -> subprocess.CompletedProcess[str]:
    output_md.parent.mkdir(parents=True, exist_ok=True)
    image_dir.mkdir(parents=True, exist_ok=True)

    cmd = [
        pptx2md_cmd,
        str(pptx_path),
        "-o",
        str(output_md),
        "-i",
        str(image_dir),
        *extra_args,
    ]
    return subprocess.run(cmd, text=True, capture_output=True)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Convert every PPTX under pptx/ into Markdown under md/."
    )
    parser.add_argument(
        "--pptx-dir",
        type=Path,
        default=DEFAULT_PPTX_DIR,
        help="Input directory containing .pptx files. Default: pptx",
    )
    parser.add_argument(
        "--md-dir",
        type=Path,
        default=DEFAULT_MD_DIR,
        help="Output directory for generated .md files. Default: md",
    )
    parser.add_argument(
        "--pptx2md-cmd",
        default="pptx2md",
        help="pptx2md executable name or path. Default: pptx2md",
    )
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="Regenerate markdown files that already exist.",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Print planned conversions without writing files.",
    )
    parser.add_argument(
        "--limit",
        type=int,
        default=None,
        help="Convert only the first N files, useful for testing.",
    )
    parser.add_argument(
        "--disable-notes",
        action="store_true",
        help="Pass --disable-notes to pptx2md.",
    )
    parser.add_argument(
        "--enable-slides",
        action="store_true",
        help="Pass --enable-slides to pptx2md.",
    )
    parser.add_argument(
        "--disable-wmf",
        action="store_true",
        help="Pass --disable-wmf to pptx2md.",
    )
    parser.add_argument(
        "--image-width",
        type=int,
        default=None,
        help="Pass --image-width to pptx2md.",
    )
    return parser.parse_args()


def main() -> int:
    args = parse_args()

    pptx_dir = args.pptx_dir.resolve()
    md_dir = args.md_dir.resolve()

    if not pptx_dir.is_dir():
        print(f"Input directory does not exist: {pptx_dir}", file=sys.stderr)
        return 2

    pptx2md_path = shutil.which(args.pptx2md_cmd)
    if pptx2md_path is None:
        print(f"pptx2md executable not found: {args.pptx2md_cmd}", file=sys.stderr)
        return 2

    extra_args: list[str] = []
    if args.disable_notes:
        extra_args.append("--disable-notes")
    if args.enable_slides:
        extra_args.append("--enable-slides")
    if args.disable_wmf:
        extra_args.append("--disable-wmf")
    if args.image_width is not None:
        extra_args.extend(["--image-width", str(args.image_width)])

    pptx_files = find_pptx_files(pptx_dir)
    if args.limit is not None:
        pptx_files = pptx_files[: args.limit]

    total = len(pptx_files)
    converted = 0
    skipped = 0
    failed: list[tuple[Path, str]] = []

    for index, pptx_path in enumerate(pptx_files, start=1):
        output_md, image_dir = build_output_paths(pptx_path, pptx_dir, md_dir)
        display_in = pptx_path.relative_to(pptx_dir)
        display_out = output_md.relative_to(md_dir)

        if output_md.exists() and not args.overwrite:
            skipped += 1
            print(f"[{index}/{total}] skip   {display_out}")
            continue

        if args.dry_run:
            print(f"[{index}/{total}] plan   {display_in} -> {display_out}")
            continue

        print(f"[{index}/{total}] convert {display_in} -> {display_out}")
        result = convert_one(
            pptx2md_cmd=pptx2md_path,
            pptx_path=pptx_path,
            output_md=output_md,
            image_dir=image_dir,
            extra_args=extra_args,
        )

        if result.returncode == 0:
            converted += 1
            continue

        error_text = (result.stderr or result.stdout or "").strip()
        failed.append((pptx_path, error_text))
        print(f"    failed: {error_text}", file=sys.stderr)

    print()
    print(f"pptx files: {total}")
    print(f"converted : {converted}")
    print(f"skipped   : {skipped}")
    print(f"failed    : {len(failed)}")

    if failed:
        print("\nFailed files:", file=sys.stderr)
        for pptx_path, error_text in failed:
            rel_path = pptx_path.relative_to(pptx_dir)
            print(f"- {rel_path}: {error_text}", file=sys.stderr)
        return 1

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
