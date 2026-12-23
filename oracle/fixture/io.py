"""Strict zero-pickle TP fixture I/O; reads validate before exposing payloads."""
from dataclasses import dataclass, replace
import hashlib
import json
from pathlib import Path
import zlib
import numpy as np
from .schema import (DType, FixtureHeader, FixtureTensorRecord, MAGIC, checked_add,
                     checked_mul, payload_size)

NUMPY_DTYPES = {DType.BF16: '<u2', DType.FP16: '<f2', DType.FP32: '<f4',
                DType.FP8_E4M3: 'u1', DType.NVFP4: 'u1', DType.I32: '<i4',
                DType.U8: 'u1', DType.I64: '<i8', DType.F64: '<f8',
                DType.U32: '<u4', DType.U64: '<u8'}


@dataclass(frozen=True)
class Tensor:
    dtype: DType
    shape: tuple
    data: bytes

    def __post_init__(self):
        if len(self.shape) > 4 or payload_size(self.dtype, self.shape) != len(self.data):
            raise ValueError('tensor rank/byte size mismatch')

    @classmethod
    def from_array(cls, value):
        a = np.asarray(value)
        lookup = {'float32': DType.FP32, 'float16': DType.FP16, 'float64': DType.F64,
                  'int32': DType.I32, 'uint8': DType.U8, 'int64': DType.I64,
                  'uint32': DType.U32, 'uint64': DType.U64}
        dtype = lookup[a.dtype.name]
        return cls(dtype, a.shape, a.astype(NUMPY_DTYPES[dtype], copy=False).tobytes())

    def numpy(self):
        a = np.frombuffer(self.data, dtype=NUMPY_DTYPES[self.dtype])
        if self.dtype == DType.NVFP4:
            return a  # logical shape can contain an odd element count
        a = a.reshape(self.shape)
        if self.dtype == DType.BF16:
            return (a.astype(np.uint32) << 16).view(np.float32)
        return a


@dataclass(frozen=True)
class Fixture:
    header: FixtureHeader
    metadata: dict
    records: dict
    tensors: dict

    def __getitem__(self, name):
        return self.tensors[name].numpy()


def _align(n):
    return checked_add(n, (-n) % 256)


def _reject_constant(value):
    raise ValueError('non-finite JSON constant: ' + value)


def _check_json_depth(value):
    # Match the C++ reader's stack bound, counting the root as depth zero.
    pending = [(value, 0)]
    while pending:
        node, depth = pending.pop()
        if depth > 256:
            raise ValueError('JSON nesting too deep')
        if isinstance(node, dict):
            pending.extend((v, depth+1) for v in node.values())
        elif isinstance(node, list):
            pending.extend((v, depth+1) for v in node)


def write_fixture(path, tensors, metadata, *, model_fingerprint=None, input_fingerprint=None):
    if not isinstance(metadata, dict):
        raise ValueError('metadata must be a JSON object')
    _check_json_depth(metadata)
    meta = json.dumps(metadata, ensure_ascii=False, allow_nan=False, sort_keys=True,
                      separators=(',', ':')).encode('utf-8')
    values = {k: v if isinstance(v, Tensor) else Tensor.from_array(v) for k, v in tensors.items()}
    names = b''
    name_ranges = []
    for name in values:
        if not isinstance(name, str):
            raise ValueError('tensor name must be str')
        encoded = name.encode('utf-8')
        name_ranges.append((len(names), len(encoded)))
        names += encoded
    tb = checked_mul(len(values), 128)
    mo = checked_add(128, tb)
    so = checked_add(mo, len(meta))
    po = _align(checked_add(so, len(names)))
    end = po
    records = []
    for t, (no, nl) in zip(values.values(), name_ranges):
        end = _align(end)
        records.append(FixtureTensorRecord(no, nl, t.dtype, len(t.shape),
                       tuple(t.shape) + (0,) * (4-len(t.shape)), end, len(t.data), zlib.crc32(t.data)))
        end = checked_add(end, len(t.data))
    mf = model_fingerprint if model_fingerprint is not None else hashlib.blake2b(meta, digest_size=16).digest()
    inf = input_fingerprint if input_fingerprint is not None else hashlib.blake2b(
        b''.join(t.data for t in values.values()), digest_size=16).digest()
    if len(mf) != 16 or len(inf) != 16:
        raise ValueError('fingerprints must contain 16 bytes')
    h = FixtureHeader(tensor_count=len(values), table_bytes=tb, metadata_offset=mo,
                      metadata_bytes=len(meta), string_table_offset=so, string_table_bytes=len(names),
                      payload_offset=po, payload_bytes=end-po, model_fingerprint=mf, input_fingerprint=inf)
    h = replace(h, header_crc32=zlib.crc32(h.pack()))
    out = bytearray(end)
    out[:128] = h.pack()
    for i, r in enumerate(records):
        out[128+i*128:256+i*128] = r.pack()
    out[mo:mo+len(meta)] = meta
    out[so:so+len(names)] = names
    for r, t in zip(records, values.values()):
        out[r.payload_offset:r.payload_offset+r.payload_bytes] = t.data
    Path(path).write_bytes(out)


def read_fixture(source):
    data = Path(source).read_bytes() if isinstance(source, (str, Path)) else bytes(source)
    if len(data) < 128:
        raise ValueError('truncated header')
    h = FixtureHeader.unpack(data[:128])
    if h.magic != MAGIC or h.version != 1 or h.header_size != 128:
        raise ValueError('invalid magic/version/header size')
    if zlib.crc32(replace(h, header_crc32=0).pack()) != h.header_crc32:
        raise ValueError('header CRC32 mismatch')
    if h.table_bytes != checked_mul(h.tensor_count, 128):
        raise ValueError('tensor table size mismatch')
    regions = [(0, 128)]

    def region(offset, size):
        end = checked_add(offset, size)
        if end > len(data):
            raise ValueError('truncated region')
        if size:
            for a, b in regions:
                if offset < b and a < end:
                    raise ValueError('overlapping regions')
            regions.append((offset, end))
        return end

    for o, n in ((h.table_offset, h.table_bytes), (h.metadata_offset, h.metadata_bytes),
                 (h.string_table_offset, h.string_table_bytes), (h.payload_offset, h.payload_bytes)):
        region(o, n)
    if h.payload_offset % 256:
        raise ValueError('misaligned payload region')
    try:
        metadata = json.loads(data[h.metadata_offset:h.metadata_offset+h.metadata_bytes].decode('utf-8'),
                              parse_constant=_reject_constant)
    except (UnicodeError, ValueError, RecursionError) as e:
        raise ValueError('invalid metadata JSON') from e
    if not isinstance(metadata, dict):
        raise ValueError('metadata must be a JSON object')
    _check_json_depth(metadata)
    names = data[h.string_table_offset:h.string_table_offset+h.string_table_bytes]
    records, tensors, occupied = {}, {}, []
    for i in range(h.tensor_count):
        start = h.table_offset+i*128
        r = FixtureTensorRecord.unpack(data[start:start+128])
        ne = checked_add(r.name_offset, r.name_len)
        if ne > len(names):
            raise ValueError('name out of bounds')
        try:
            name = names[r.name_offset:ne].decode('utf-8')
        except UnicodeError as e:
            raise ValueError('invalid UTF-8 tensor name') from e
        if name in records or r.rank > 4:
            raise ValueError('duplicate name or invalid rank')
        if any(r.dims[r.rank:]):
            raise ValueError('nonzero unused dimensions')
        pe = checked_add(r.payload_offset, r.payload_bytes)
        if (r.payload_offset % 256 or r.payload_offset < h.payload_offset or
                pe > checked_add(h.payload_offset, h.payload_bytes)):
            raise ValueError('tensor payload out of bounds/alignment')
        if payload_size(r.dtype, r.dims[:r.rank]) != r.payload_bytes:
            raise ValueError('tensor byte size mismatch')
        if r.payload_bytes:
            for a, b in occupied:
                if r.payload_offset < b and a < pe:
                    raise ValueError('overlapping tensor payloads')
            occupied.append((r.payload_offset, pe))
        raw = data[r.payload_offset:pe]
        if zlib.crc32(raw) != r.payload_crc32:
            raise ValueError('payload CRC32 mismatch')
        records[name] = r
        tensors[name] = Tensor(r.dtype, r.dims[:r.rank], raw)
    return Fixture(h, metadata, records, tensors)
