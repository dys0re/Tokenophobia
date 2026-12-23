"""Shared 64-byte POD envelope. See ABI.md for C++ field offsets.

CRC covers the WHOLE image with the CRC field zeroed, including the header.
No native-endian fields, pointers, pickle, implicit padding or GPU layouts.
"""
from pathlib import Path
import struct
import zlib

HEADER = struct.Struct("<8sIIIIQQ24s")
VERSION = 1
ALIGNMENT = 256


def align(value, alignment=ALIGNMENT):
    return (value + alignment - 1) // alignment * alignment


def write_image(path, magic, payload, flags=0):
    return write_chunks(path, magic, [payload], len(payload), flags)


def write_chunks(path, magic, chunks, payload_size, flags=0):
    path = Path(path)
    header = HEADER.pack(magic, VERSION, HEADER.size, flags, 0,
                         payload_size, HEADER.size + payload_size, bytes(24))
    crc = zlib.crc32(header)
    with path.open("wb") as f:
        f.write(header)
        written = 0
        for chunk in chunks:
            written += len(chunk)
            crc = zlib.crc32(chunk, crc)
            f.write(chunk)
        if written != payload_size:
            raise ValueError("payload size mismatch")
        f.seek(20)
        f.write(struct.pack("<I", crc & 0xFFFFFFFF))
    return path


def validate_image(path, magic):
    """Stream CRC validation, including multi-GiB .tpweights images."""
    path = Path(path)
    with path.open("rb") as f:
        raw = f.read(HEADER.size)
        if len(raw) != HEADER.size:
            raise ValueError("truncated image header")
        m, version, size, flags, crc, payload_size, file_size, reserved = HEADER.unpack(raw)
        if (m != magic or version != VERSION or size != HEADER.size or flags != 0
                or reserved != bytes(24) or file_size != path.stat().st_size
                or payload_size != file_size - size):
            raise ValueError("invalid image header or length")
        calculated = zlib.crc32(raw[:20] + bytes(4) + raw[24:])
        for chunk in iter(lambda: f.read(8 * 1024 * 1024), b""):
            calculated = zlib.crc32(chunk, calculated)
        if calculated & 0xFFFFFFFF != crc:
            raise ValueError("CRC32 mismatch")
    return payload_size


def read_image(path, magic):
    validate_image(path, magic)
    with Path(path).open("rb") as f:
        f.seek(HEADER.size)
        return f.read()
