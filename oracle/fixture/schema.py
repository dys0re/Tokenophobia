"""TPFIXT01 wire ABI. All offsets are absolute except names (string-relative).

Header offsets: table=24, metadata=40, strings=56, payload=72,
model fingerprint=88, input fingerprint=104, CRC=120, reserved=124.
NVFP4 dimensions describe logical elements, with ceil(elements/2) bytes.
Unused tensor dimensions are zero. Fingerprints are 128-bit BLAKE2b digests.
"""
from dataclasses import dataclass, fields
from enum import IntEnum
import struct

MAGIC = b'TPFIXT01'
VERSION = 1
HEADER_SIZE = RECORD_SIZE = 128
ALIGNMENT = 256
UINT64_MAX = (1 << 64) - 1
HEADER_STRUCT = struct.Struct('<8s4I8Q16s16sII')
RECORD_STRUCT = struct.Struct('<QIHH4QQQII56s')
assert HEADER_STRUCT.size == RECORD_STRUCT.size == 128


class DType(IntEnum):
    BF16 = 0
    FP16 = 1
    FP32 = 2
    FP8_E4M3 = 3
    NVFP4 = 4
    I32 = 5
    U8 = 6
    I64 = 7
    F64 = 8
    U32 = 9
    U64 = 10


ITEMSIZE = {DType.BF16: 2, DType.FP16: 2, DType.FP32: 4,
            DType.FP8_E4M3: 1, DType.I32: 4, DType.U8: 1,
            DType.I64: 8, DType.F64: 8, DType.U32: 4, DType.U64: 8}


def checked_add(a, b):
    if not (0 <= a <= UINT64_MAX and 0 <= b <= UINT64_MAX - a):
        raise ValueError('uint64 addition overflow')
    return a + b


def checked_mul(a, b):
    if not (0 <= a <= UINT64_MAX and 0 <= b <= UINT64_MAX) or (a and b > UINT64_MAX // a):
        raise ValueError('uint64 multiplication overflow')
    return a * b


def payload_size(dtype, dims):
    count = 1
    for d in dims:
        count = checked_mul(count, d)
    if dtype == DType.NVFP4:
        return count // 2 + count % 2
    return checked_mul(count, ITEMSIZE[DType(dtype)])


@dataclass(frozen=True)
class FixtureHeader:
    magic: bytes = MAGIC
    version: int = VERSION
    flags: int = 0
    header_size: int = 128
    tensor_count: int = 0
    table_offset: int = 128
    table_bytes: int = 0
    metadata_offset: int = 128
    metadata_bytes: int = 0
    string_table_offset: int = 128
    string_table_bytes: int = 0
    payload_offset: int = 256
    payload_bytes: int = 0
    model_fingerprint: bytes = bytes(16)
    input_fingerprint: bytes = bytes(16)
    header_crc32: int = 0
    reserved: int = 0

    def pack(self):
        return HEADER_STRUCT.pack(*(getattr(self, f.name) for f in fields(self)))

    @classmethod
    def unpack(cls, data):
        return cls(*HEADER_STRUCT.unpack(data))


@dataclass(frozen=True)
class FixtureTensorRecord:
    name_offset: int
    name_len: int
    dtype: DType
    rank: int
    dims: tuple
    payload_offset: int
    payload_bytes: int
    payload_crc32: int
    flags: int = 0
    reserved: bytes = bytes(56)

    def pack(self):
        return RECORD_STRUCT.pack(self.name_offset, self.name_len, self.dtype, self.rank,
                                  *self.dims, self.payload_offset, self.payload_bytes,
                                  self.payload_crc32, self.flags, self.reserved)

    @classmethod
    def unpack(cls, data):
        v = RECORD_STRUCT.unpack(data)
        return cls(v[0], v[1], DType(v[2]), v[3], tuple(v[4:8]), *v[8:])
