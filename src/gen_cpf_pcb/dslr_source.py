"""Read-only access to the CVL PCB DSLR archives for GT-free preparation.

The archives hold ``pcbN/recM.jpg``, ``pcbN/recM-mask.png`` and
``pcbN/recM-annot.txt``. Members are addressed by name through the ZIP central
directory. This module opens image and mask members only. Annotation members are
a known kind that the inventory skips after checking the name pattern, so their
presence, absence or readability cannot change an inventory, a split or a tile
root built from it. Nothing here hashes or measures whole archives, since that
would read annotation bytes.
"""

from __future__ import annotations

import hashlib
import json
import os
import re
import zipfile
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

MEMBER_RE = re.compile(
    r"^pcb(?P<board>[0-9]+)/"
    r"(?:rec(?P<rec>[0-9]+)(?P<suffix>\.jpg|-mask\.png|-annot\.txt))?$"
)
SUFFIX_KIND = {".jpg": "image", "-mask.png": "mask", "-annot.txt": "annotation"}
OPENABLE_KINDS = frozenset({"image", "mask"})


class DslrSourceError(Exception):
    """Invalid input or refused operation, with machine-readable diagnostics."""

    def __init__(self, message: str, diagnostics: Iterable[dict] = ()):
        super().__init__(message)
        self.diagnostics = list(diagnostics)

    def report(self, limit: int = 50) -> str:
        lines = [str(self)]
        for item in self.diagnostics[:limit]:
            lines.append("  " + json.dumps(item, sort_keys=True, ensure_ascii=True))
        if len(self.diagnostics) > limit:
            lines.append(f"  ... {len(self.diagnostics) - limit} more")
        return "\n".join(lines)


# ---------------------------------------------------------------- helpers


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as stream:
        for block in iter(lambda: stream.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def canonical_json(obj) -> str:
    """Stable JSON text used for every manifest and table line."""
    return json.dumps(obj, sort_keys=True, ensure_ascii=True, indent=2) + "\n"


def jsonl_text(rows: Iterable[dict]) -> str:
    return "".join(
        json.dumps(row, sort_keys=True, ensure_ascii=True, separators=(",", ":")) + "\n"
        for row in rows
    )


def write_new_file(path: Path, data: bytes) -> None:
    """Create ``path`` exclusively; an existing file is never overwritten."""
    with open(path, "xb") as stream:
        stream.write(data)


def canonical_number(text: str) -> int | None:
    """Return the integer for a canonical decimal (no leading zeros, >= 1)."""
    value = int(text)
    if value < 1 or str(value) != text:
        return None
    return value


def board_number(board: str) -> int:
    return int(board[3:])


def recording_number(recording: str) -> int:
    return int(recording[3:])


def absolute(path: Path) -> Path:
    return Path(os.path.abspath(os.fspath(path)))


def resolved_target(path: Path) -> Path:
    """Resolve a path whose last component may not exist yet."""
    path = absolute(path)
    return path.parent.resolve() / path.name


def _overlaps(a: Path, b: Path) -> bool:
    return a == b or a in b.parents or b in a.parents


def check_output_isolated(out: Path, protected: Iterable[Path]) -> list[dict]:
    """Diagnostics for an output path that is occupied or overlaps a protected path.

    Both the literal absolute path and its symlink-resolved form are compared,
    so a protected directory reached through a symlink is still detected.
    """
    diagnostics: list[dict] = []
    out_abs = absolute(out)
    out_res = resolved_target(out)
    if os.path.lexists(out_abs) or os.path.lexists(out_res):
        diagnostics.append({"kind": "output_exists", "path": str(out_abs)})
    if not out_res.parent.is_dir():
        diagnostics.append({"kind": "output_parent_missing", "path": str(out_res.parent)})
    for item in protected:
        variants = {absolute(item)}
        if os.path.lexists(absolute(item)):
            variants.add(absolute(item).resolve())
        for variant in variants:
            if _overlaps(out_abs, variant) or _overlaps(out_res, variant):
                diagnostics.append(
                    {"kind": "output_overlaps_protected", "path": str(out_abs),
                     "protected": str(variant)})
                break
    return diagnostics


# ---------------------------------------------------------------- inventory


@dataclass(frozen=True)
class MemberRef:
    """A member of one archive, identified by name and central-directory size."""

    archive: Path
    name: str
    size: int

    def record(self) -> dict:
        return {"archive": self.archive.name, "member": self.name, "bytes": self.size}


@dataclass(frozen=True)
class Capture:
    board: str
    recording: str
    image: MemberRef
    mask: MemberRef

    @property
    def capture_id(self) -> str:
        return f"{self.board}_{self.recording}"

    def sort_key(self) -> tuple[int, int]:
        return board_number(self.board), recording_number(self.recording)


@dataclass(frozen=True)
class Inventory:
    archive_dir: Path
    archives: tuple[Path, ...]
    captures: tuple[Capture, ...]  # sorted by (board number, recording number)

    def boards(self) -> dict[str, tuple[str, ...]]:
        result: dict[str, list[str]] = {}
        for capture in self.captures:
            result.setdefault(capture.board, []).append(capture.recording)
        return {board: tuple(recs) for board, recs in result.items()}

    def capture_map(self) -> dict[tuple[str, str], Capture]:
        return {(c.board, c.recording): c for c in self.captures}


def inventory_lines(boards: dict[str, Iterable[str]]) -> str:
    """Canonical text of a board -> recordings inventory (numeric order)."""
    lines = []
    for board in sorted(boards, key=board_number):
        recs = sorted(boards[board], key=recording_number)
        lines.append(f"{board}\t{','.join(recs)}\n")
    return "".join(lines)


def inventory_digest(boards: dict[str, Iterable[str]]) -> str:
    return sha256_bytes(inventory_lines(boards).encode("ascii"))


def recording_gaps(boards: dict[str, Iterable[str]]) -> dict[str, list[str]]:
    """Boards whose recordings are not numbered 1..n (reported, not fatal)."""
    gaps = {}
    for board, recs in boards.items():
        numbers = sorted(recording_number(r) for r in recs)
        if numbers != list(range(1, len(numbers) + 1)):
            gaps[board] = [f"rec{n}" for n in numbers]
    return gaps


def list_archives(archive_dir: Path) -> list[Path]:
    archive_dir = absolute(archive_dir)
    if not archive_dir.is_dir():
        raise DslrSourceError("archive directory not found",
                              [{"kind": "archive_dir_missing", "path": str(archive_dir)}])
    archives = sorted(p for p in archive_dir.iterdir() if p.name.endswith(".zip") and p.is_file())
    if not archives:
        raise DslrSourceError("no .zip archives in the archive directory",
                              [{"kind": "no_archives", "path": str(archive_dir)}])
    return archives


def scan_archives(archive_dir: Path) -> Inventory:
    """Build the image/mask inventory from member names only.

    Error policy (all problems are collected, then the scan fails):
    unexpected member names, non-canonical board or recording numbers,
    duplicated members, boards spread over several archives, recordings with an
    image but no mask or a mask but no image, and board directories without
    any recording. Annotation members only have their name pattern checked.
    """
    archives = list_archives(archive_dir)
    diagnostics: list[dict] = []
    entries: dict[tuple[str, str, str], MemberRef] = {}
    board_archive: dict[str, str] = {}
    directory_boards: dict[str, set[str]] = {}
    for archive in archives:
        try:
            bundle = zipfile.ZipFile(archive)
        except (zipfile.BadZipFile, OSError) as exc:
            diagnostics.append({"kind": "unreadable_archive", "archive": archive.name,
                                "error": str(exc)})
            continue
        with bundle:
            seen: set[str] = set()
            for info in bundle.infolist():
                name = info.filename
                if name in seen:
                    diagnostics.append({"kind": "duplicate_member", "archive": archive.name,
                                        "member": name})
                    continue
                seen.add(name)
                match = MEMBER_RE.match(name)
                if not match:
                    diagnostics.append({"kind": "unexpected_member", "archive": archive.name,
                                        "member": name})
                    continue
                number = canonical_number(match["board"])
                rec_text = match["rec"]
                rec_number = canonical_number(rec_text) if rec_text is not None else 1
                if number is None or rec_number is None:
                    diagnostics.append({"kind": "non_canonical_id", "archive": archive.name,
                                        "member": name})
                    continue
                if rec_text is None:
                    if not info.is_dir():
                        diagnostics.append({"kind": "unexpected_member",
                                            "archive": archive.name, "member": name})
                    else:
                        directory_boards.setdefault(f"pcb{number}", set()).add(archive.name)
                    continue
                kind = SUFFIX_KIND[match["suffix"]]
                if kind == "annotation":
                    continue  # known kind; never opened, counted or recorded
                if info.is_dir():
                    diagnostics.append({"kind": "unexpected_member", "archive": archive.name,
                                        "member": name})
                    continue
                board = f"pcb{number}"
                first = board_archive.setdefault(board, archive.name)
                if first != archive.name:
                    diagnostics.append({"kind": "board_in_several_archives", "board": board,
                                        "archives": sorted({first, archive.name})})
                    continue
                key = (board, f"rec{rec_number}", kind)
                entries[key] = MemberRef(archive, name, info.file_size)
    pairs: dict[tuple[str, str], dict[str, MemberRef]] = {}
    for (board, rec, kind), ref in entries.items():
        pairs.setdefault((board, rec), {})[kind] = ref
    captures = []
    for (board, rec), kinds in pairs.items():
        missing = sorted(OPENABLE_KINDS - set(kinds))
        if missing:
            diagnostics.append({"kind": "incomplete_recording", "board": board,
                                "recording": rec, "missing": missing})
            continue
        captures.append(Capture(board, rec, kinds["image"], kinds["mask"]))
    boards_with_data = {board for board, _ in pairs}
    for board in sorted(set(directory_boards) - boards_with_data, key=board_number):
        diagnostics.append({"kind": "board_without_recordings", "board": board,
                            "archives": sorted(directory_boards[board])})
    for board, names in directory_boards.items():
        names = names | ({board_archive[board]} if board in board_archive else set())
        if len(names) > 1:
            diagnostics.append({"kind": "board_in_several_archives", "board": board,
                                "archives": sorted(names)})
    if not captures and not diagnostics:
        diagnostics.append({"kind": "no_recordings", "path": str(absolute(archive_dir))})
    if diagnostics:
        diagnostics.sort(key=lambda d: json.dumps(d, sort_keys=True))
        raise DslrSourceError(f"archive inventory failed with {len(diagnostics)} problem(s)",
                              diagnostics)
    captures.sort(key=Capture.sort_key)
    return Inventory(absolute(archive_dir), tuple(archives), tuple(captures))


# ---------------------------------------------------------------- reading


class ArchiveReader:
    """Open image and mask members; refuse every other kind of member."""

    def __init__(self) -> None:
        self._open: dict[Path, zipfile.ZipFile] = {}

    def __enter__(self) -> "ArchiveReader":
        return self

    def __exit__(self, *exc) -> None:
        for bundle in self._open.values():
            bundle.close()
        self._open.clear()

    def _bundle(self, archive: Path) -> zipfile.ZipFile:
        if archive not in self._open:
            self._open[archive] = zipfile.ZipFile(archive)
        return self._open[archive]

    @staticmethod
    def _check(ref: MemberRef, kind: str) -> None:
        if kind not in OPENABLE_KINDS:
            raise DslrSourceError("refused to open a member of this kind",
                                  [{"kind": "refused_member_kind", "member": ref.name,
                                    "requested": kind}])
        match = MEMBER_RE.match(ref.name)
        if not match or match["suffix"] is None or SUFFIX_KIND[match["suffix"]] != kind:
            raise DslrSourceError("member name does not match the requested kind",
                                  [{"kind": "refused_member_kind", "member": ref.name,
                                    "requested": kind}])

    def read(self, ref: MemberRef, kind: str) -> bytes:
        """Whole member bytes; zipfile checks the CRC at the end of the read."""
        self._check(ref, kind)
        data = self._bundle(ref.archive).read(ref.name)
        if len(data) != ref.size:
            raise DslrSourceError("member size differs from the central directory",
                                  [{"kind": "member_size_mismatch", "member": ref.name,
                                    "expected": ref.size, "read": len(data)}])
        return data

    def stream(self, ref: MemberRef, kind: str):
        """A file object over the member, for header-only reads."""
        self._check(ref, kind)
        return self._bundle(ref.archive).open(ref.name)
