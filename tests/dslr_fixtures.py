"""Synthetic CVL PCB DSLR archives for the split and tile tests.

Images are small (1100 x 700) so the 512 px grid has two whole tiles, a 76 px
right strip and a 188 px bottom strip. No real data is used.
"""

from __future__ import annotations

import io
import random
import struct
import zipfile
from pathlib import Path

from PIL import Image, ImageDraw

W, H = 1100, 700
UNSUPPORTED_METHOD = 97  # not implemented by zipfile, so any read raises
_IMAGE_CACHE: dict[tuple, bytes] = {}


def jpeg_bytes(seed: int, size=(W, H), mode="RGB", orientation=None) -> bytes:
    key = (seed, size, mode, orientation)
    if key not in _IMAGE_CACHE:
        rng = random.Random(seed)
        small = (size[0] // 16 + 1, size[1] // 16 + 1)
        base = Image.frombytes("RGB", small, rng.randbytes(small[0] * small[1] * 3))
        image = base.resize((small[0] * 16, small[1] * 16), Image.NEAREST).crop(
            (0, 0, *size))
        if mode != "RGB":
            image = image.convert(mode)
        buffer = io.BytesIO()
        kwargs = {"quality": 90}
        if orientation is not None:
            exif = Image.Exif()
            exif[0x0112] = orientation
            kwargs["exif"] = exif.tobytes()
        image.save(buffer, format="JPEG", **kwargs)
        _IMAGE_CACHE[key] = buffer.getvalue()
    return _IMAGE_CACHE[key]


def mpo_bytes(seed: int) -> bytes:
    main = Image.open(io.BytesIO(jpeg_bytes(seed)))
    preview = main.resize((W // 4, H // 4))
    buffer = io.BytesIO()
    main.save(buffer, format="MPO", save_all=True, append_images=[preview])
    return buffer.getvalue()


def mask_png(rects=((0, 0, 800, H),), size=(W, H), mode="L", value=255, alpha=255,
             points=()) -> bytes:
    """Mask with filled rectangles (x1, y1, x2, y2 exclusive) and single pixels."""
    lum = Image.new("L", size, 0)
    draw = ImageDraw.Draw(lum)
    for x1, y1, x2, y2 in rects:
        draw.rectangle((x1, y1, x2 - 1, y2 - 1), fill=value)
    for x, y, v in points:
        lum.putpixel((x, y), v)
    if mode == "LA":
        image = Image.merge("LA", (lum, Image.new("L", size, alpha)))
    elif mode == "L":
        image = lum
    else:
        image = lum.convert(mode)
    buffer = io.BytesIO()
    image.save(buffer, format="PNG")
    return buffer.getvalue()


# Second-tile mask widths: accepted, rejected, exactly half (accepted).
SECOND_TILE_WIDTHS = (300, 200, 256)


def default_mask(index: int) -> bytes:
    width = SECOND_TILE_WIDTHS[index % len(SECOND_TILE_WIDTHS)]
    # board in the first tile, part of the second, and some in the right strip
    return mask_png(rects=((0, 0, 512 + width, 512), (0, 512, 300, H), (1030, 0, W, 100)))


def annotation_text(board: str, rec: str) -> bytes:
    return f"100.5 200.25 80 40 30 IC {board}-{rec}\n600 300 50 50 -45\n".encode("ascii")


def capture_members(board: str, n_rec: int, index: int, annot: str = "present",
                    image=None, mask=None) -> list[tuple[str, bytes | None]]:
    members = [(f"{board}/", None)]
    number = int(board[3:])
    for r in range(1, n_rec + 1):
        rec = f"rec{r}"
        if annot != "absent":
            members.append((f"{board}/{rec}-annot.txt", annotation_text(board, rec)))
        members.append((f"{board}/{rec}-mask.png",
                        mask(board, rec) if mask else default_mask(index + r)))
        members.append((f"{board}/{rec}.jpg",
                        image(board, rec) if image else jpeg_bytes(number * 100 + r)))
    return members


def write_zip(path: Path, members: list[tuple[str, bytes | None]]) -> None:
    with zipfile.ZipFile(path, "w") as bundle:
        for name, data in members:
            if data is None:
                bundle.writestr(zipfile.ZipInfo(name), b"")
            else:
                method = zipfile.ZIP_STORED if name.endswith("-annot.txt") else \
                    zipfile.ZIP_DEFLATED
                bundle.writestr(name, data, compress_type=method)


def poison_annotations(path: Path) -> list[str]:
    """Set an unsupported compression method on every annotation member.

    Both the local and the central header are patched, so any attempt to read
    the member through zipfile raises NotImplementedError.
    """
    data = bytearray(path.read_bytes())
    poisoned = []
    with zipfile.ZipFile(io.BytesIO(bytes(data))) as bundle:
        infos = [i for i in bundle.infolist() if i.filename.endswith("-annot.txt")]
        start = bundle.start_dir
    for info in infos:
        assert data[info.header_offset:info.header_offset + 4] == b"PK\x03\x04"
        struct.pack_into("<H", data, info.header_offset + 8, UNSUPPORTED_METHOD)
    offset = start
    while data[offset:offset + 4] == b"PK\x01\x02":
        name_len, extra_len, comment_len = struct.unpack_from("<HHH", data, offset + 28)
        name = bytes(data[offset + 46:offset + 46 + name_len]).decode("ascii")
        if name.endswith("-annot.txt"):
            struct.pack_into("<H", data, offset + 10, UNSUPPORTED_METHOD)
            poisoned.append(name)
        offset += 46 + name_len + extra_len + comment_len
    path.write_bytes(bytes(data))
    return poisoned


def make_dataset(directory: Path, layout: dict[str, dict[str, int]], annot: str = "present",
                 reverse_members: bool = False, image=None, mask=None) -> Path:
    """Create ``directory`` with one ZIP per entry of ``layout``.

    ``layout`` maps archive name -> {board: number of recordings}. ``annot`` is
    "present", "absent" or "unreadable".
    """
    directory.mkdir(parents=True)
    index = 0
    for archive, boards in layout.items():
        members = []
        for board, n_rec in boards.items():
            members += capture_members(board, n_rec, index, annot, image, mask)
            index += n_rec
        if reverse_members:
            members.reverse()
        path = directory / archive
        write_zip(path, members)
        if annot == "unreadable":
            poison_annotations(path)
    return directory


SMALL_LAYOUT = {
    "cvl_pcb_dslr_1.zip": {"pcb1": 3, "pcb2": 4, "pcb10": 3},
    "cvl_pcb_dslr_2.zip": {"pcb3": 4, "pcb4": 3, "pcb5": 4},
}


def file_tree(root: Path) -> dict[str, bytes]:
    """Relative path -> bytes for every regular file under ``root``."""
    return {str(p.relative_to(root)): p.read_bytes()
            for p in sorted(root.rglob("*")) if p.is_file()}
