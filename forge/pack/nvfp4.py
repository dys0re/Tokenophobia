"""Canonical row-major NVFP4. Low nibble is even K, high nibble is odd K.

Reference: W = E2M1(code) * E4M3FN(scale[row, k//16]) * scale_2.
scale_2 is one FP32 multiplicative scalar, shared by fused projection pairs;
it is neither inverted nor applied twice when those pairs are concatenated.
"""
from dataclasses import dataclass
import struct
import numpy as np

E2M1 = np.array([0., .5, 1., 1.5, 2., 3., 4., 6.,
                 -0., -.5, -1., -1.5, -2., -3., -4., -6.], dtype=np.float32)


def e4m3_decode(raw):
    raw = np.asarray(raw, dtype=np.uint8)
    sign, exponent, mantissa = (raw >> 7), ((raw >> 3) & 15), (raw & 7)
    value = np.where(exponent == 0, mantissa.astype(np.float32) * 2. ** -9,
                     (1. + mantissa.astype(np.float32) / 8.) * np.exp2(exponent.astype(np.int32) - 7))
    value = np.where((exponent == 15) & (mantissa == 7), np.nan, value)
    return np.copysign(value, np.where(sign, -1., 1.)).astype(np.float32)


def unpack_nibbles(packed):
    packed = np.asarray(packed, dtype=np.uint8)
    result = np.empty((*packed.shape[:-1], packed.shape[-1] * 2), dtype=np.uint8)
    result[..., 0::2] = packed & 15
    result[..., 1::2] = packed >> 4
    return result


def pack_nibbles(codes):
    codes = np.asarray(codes)
    if codes.ndim == 0 or codes.shape[-1] % 2 or not np.issubdtype(codes.dtype, np.integer):
        raise ValueError("codes require an even final dimension and integer dtype")
    if np.any(codes < 0) or np.any(codes > 15):
        raise ValueError("E2M1 nibble outside [0,15]")
    return (codes[..., 0::2] | (codes[..., 1::2] << 4)).astype(np.uint8)


@dataclass
class NVFP4Matrix:
    weight_packed: np.ndarray
    weight_scale: np.ndarray  # raw E4M3FN bytes, NEVER cast integer scales to float
    weight_scale_2: np.ndarray  # exact FP32 bytes preserved by reversible pack

    def __post_init__(self):
        p, s, s2 = self.weight_packed, self.weight_scale, self.weight_scale_2
        if (p.dtype != np.uint8 or p.ndim != 2 or p.shape[1] % 8 or
                s.dtype != np.uint8 or s.shape != (p.shape[0], p.shape[1] // 8) or
                s2.dtype != np.dtype('<f4') or s2.shape != (1,) or
                not np.isfinite(s2).all() or not (s2 > 0).all()):
            raise ValueError("invalid group-16 NVFP4 matrix")

    @property
    def shape(self):
        return self.weight_packed.shape[0], self.weight_packed.shape[1] * 2

    def pack(self):
        rows, cols = self.shape
        return (struct.pack('<IIII', rows, cols, 16, 1) + self.weight_packed.tobytes()
                + self.weight_scale.tobytes() + self.weight_scale_2.tobytes())

    @classmethod
    def unpack(cls, data):
        if len(data) < 16:
            raise ValueError("truncated NVFP4 matrix")
        rows, cols, group, layout = struct.unpack_from('<IIII', data)
        if not rows or not cols or cols % 16 or group != 16 or layout != 1:
            raise ValueError("invalid NVFP4 layout")
        psize, ssize = rows * cols // 2, rows * cols // 16
        if len(data) != 16 + psize + ssize + 4:
            raise ValueError("NVFP4 matrix length mismatch")
        packed = np.frombuffer(data, np.uint8, count=psize, offset=16).reshape(rows, cols // 2).copy()
        scale = np.frombuffer(data, np.uint8, count=ssize, offset=16 + psize).reshape(rows, cols // 16).copy()
        scale2 = np.frombuffer(data, '<f4', count=1, offset=16 + psize + ssize).copy()
        return cls(packed, scale, scale2)

    def decode(self, start_row=0, end_row=None):
        end_row = self.shape[0] if end_row is None else end_row
        if not 0 <= start_row <= end_row <= self.shape[0]:
            raise ValueError("invalid row range")
        codes = unpack_nibbles(self.weight_packed[start_row:end_row])
        scales = e4m3_decode(self.weight_scale[start_row:end_row])
        if not np.isfinite(scales).all() or (scales < 0).any():
            raise ValueError("invalid NVFP4 block scale")
        return E2M1[codes] * np.repeat(scales, 16, axis=1) * self.weight_scale_2[0]


def read_nvfp4(catalog, projection):
    record = catalog.tensors[projection + '.weight']
    packed = np.frombuffer(catalog.tensor_bytes(record.name), np.uint8).reshape(record.shape).copy()
    sr = catalog.tensors[projection + '.weight_scale']
    scale = np.frombuffer(catalog.tensor_bytes(sr.name), np.uint8).reshape(sr.shape).copy()
    scale2 = np.frombuffer(catalog.tensor_bytes(projection + '.weight_scale_2'), '<f4').copy()
    return NVFP4Matrix(packed, scale, scale2)
