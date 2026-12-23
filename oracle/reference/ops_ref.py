"""Independent NumPy CPU references with FP32 arithmetic and explicit contracts.

FP8 is E4M3FN (bias 7, finite max 448), round-to-nearest ties-to-even.
NVFP4 uses adjacent low/high nibbles and *both* multiplicative scale levels.
M-RoPE interleaves axes, but rotates split halves (not adjacent channels).
GDN state orientation is [..., value_heads, key_dim, value_dim].
"""
import numpy as np

E2M1 = np.array([0., .5, 1., 1.5, 2., 3., 4., 6.,
                 -0., -.5, -1., -1.5, -2., -3., -4., -6.], dtype=np.float32)


def fp8_e4m3_decode(raw):
    u = np.asarray(raw, dtype=np.uint8)
    exponent = ((u >> 3) & 15).astype(np.int32)
    mantissa = (u & 7).astype(np.float32)
    magnitude = np.where(exponent == 0, mantissa * np.float32(2**-9),
                         (1 + mantissa / 8) * np.exp2(exponent - 7)).astype(np.float32)
    magnitude = np.where((u & 127) == 127, np.nan, magnitude)
    return np.copysign(magnitude, np.where((u & 128) != 0, -1., 1.)).astype(np.float32)


def fp8_e4m3_encode(x):
    x = np.asarray(x, dtype=np.float32)
    if not np.all(np.isfinite(x)):
        raise ValueError('FP8 quantization requires finite input')
    levels = fp8_e4m3_decode(np.arange(127, dtype=np.uint8))
    a = np.minimum(np.abs(x), 448.)
    hi = np.minimum(np.searchsorted(levels, a), 126)
    lo = np.maximum(hi - 1, 0)
    dl, dh = a - levels[lo], levels[hi] - a
    index = np.where((dh < dl) | ((dh == dl) & ((hi & 1) == 0)), hi, lo)
    return (index.astype(np.uint8) | (np.signbit(x).astype(np.uint8) << 7))


def decode_nvfp4(packed_u8, block_scales_fp8_e4m3, weight_scale_2, group_size=16):
    packed = np.asarray(packed_u8, dtype=np.uint8)
    if group_size != 16 or packed.ndim == 0 or (packed.shape[-1]*2) % group_size:
        raise ValueError('NVFP4 requires complete group-16 rows')
    scales = np.asarray(block_scales_fp8_e4m3)
    if scales.dtype == np.uint8:
        scales = fp8_e4m3_decode(scales)
    scales = scales.astype(np.float32)
    expected = packed.shape[:-1] + (packed.shape[-1]*2//group_size,)
    if scales.shape != expected:
        raise ValueError('block scales shape mismatch')
    codes = np.stack((packed & 15, packed >> 4), axis=-1).reshape(packed.shape[:-1]+(-1,))
    values = E2M1[codes].reshape(expected+(group_size,))
    return (values * (scales * np.asarray(weight_scale_2, dtype=np.float32))[..., None]).reshape(codes.shape)


def exhaustive_nvfp4_vectors():
    packed = np.arange(256, dtype=np.uint8).reshape(16, 16)
    scales = np.full((16, 2), 0x38, dtype=np.uint8)  # E4M3 1.0
    return {'packed': packed, 'scales': scales, 'scale_2': np.array([1.], np.float32),
            'decoded': decode_nvfp4(packed, scales, 1.)}


def rmsnorm_ref(x, weight, eps, weight_offset=1.0):
    x, w = np.asarray(x, np.float32), np.asarray(weight, np.float32)
    return x / np.sqrt(np.mean(x*x, axis=-1, keepdims=True, dtype=np.float32) + np.float32(eps)) * (w+np.float32(weight_offset))


def mrope_parameters(head_dim=256, mrope_section=(11, 11, 10), partial_rotary_factor=.25,
                     rope_theta=10000000.):
    rotary = int(head_dim * partial_rotary_factor)
    if rotary % 2 or sum(mrope_section) != rotary//2 or rope_theta <= 0:
        raise ValueError('invalid rotary parameters')
    axes = np.zeros(rotary//2, dtype=np.int32)
    for axis in (1, 2):
        axes[axis:mrope_section[axis]*3:3] = axis
    inv = np.power(np.float32(rope_theta), -np.arange(0, rotary, 2, dtype=np.float32)/rotary)
    return axes, inv.astype(np.float32)


def mrope_ref(x, positions_t, positions_h, positions_w, mrope_section=(11, 11, 10),
              partial_rotary_factor=.25, rope_theta=10000000.):
    """x shape [..., tokens, heads, head_dim], positions broadcast to [..., tokens]."""
    x = np.asarray(x, np.float32)
    axes, inv = mrope_parameters(x.shape[-1], mrope_section, partial_rotary_factor, rope_theta)
    positions = np.stack(np.broadcast_arrays(positions_t, positions_h, positions_w), axis=-1)
    angle = np.take(positions, axes, axis=-1).astype(np.float32)*inv
    angle = np.expand_dims(angle, -2)
    n = len(inv)
    left, right = x[..., :n], x[..., n:2*n]
    out = x.copy()
    c, s = np.cos(angle), np.sin(angle)
    out[..., :n] = left*c-right*s
    out[..., n:2*n] = right*c+left*s
    return out


def fp8_kv_quant_dequant_ref(kv, output_dtype='float32'):
    """Return (raw E4M3 bytes, FP16 scales [..., heads, 1], dequantized).

    Scale = RN_FP16(amax/448), clamped to the smallest FP16 subnormal;
    all-zero heads use scale 1. Normalize using the *stored* FP16 scale,
    saturate to finite FP8, then RN-even. This convention is part of R2.
    """
    kv = np.asarray(kv, np.float32)
    if not np.all(np.isfinite(kv)):
        raise ValueError('KV must be finite')
    amax = np.max(np.abs(kv), axis=-1, keepdims=True)
    if np.any(amax/448 > np.finfo(np.float16).max):
        raise ValueError('FP16 scale overflow')
    scale = np.where(amax == 0, 1., np.maximum(amax/448, 2**-24)).astype(np.float16)
    raw = fp8_e4m3_encode(kv/scale.astype(np.float32))
    out = fp8_e4m3_decode(raw)*scale.astype(np.float32)
    if output_dtype == 'bfloat16':
        bits = out.view(np.uint32)
        bits = (bits + np.uint32(0x7fff) + ((bits >> 16) & 1)) & np.uint32(0xffff0000)
        out = bits.view(np.float32)
    elif output_dtype != 'float32':
        raise ValueError('output_dtype must be float32 or bfloat16')
    return raw, scale, out


def sigmoid(x):
    x = np.asarray(x, np.float32)
    z = np.exp(-np.abs(x))
    return np.where(x >= 0, 1/(1+z), z/(1+z)).astype(np.float32)


def silu(x):
    return np.asarray(x, np.float32)*sigmoid(x)


def gdn_step_ref(q, k, v, a, b, A_log, dt_bias, state, *, normalize_qk=True):
    q, k, v, state = [np.asarray(x, np.float32) for x in (q, k, v, state)]
    kh, vh = k.shape[-2], v.shape[-2]
    if q.shape != k.shape or vh % kh or state.shape != v.shape[:-2]+(vh, k.shape[-1], v.shape[-1]):
        raise ValueError('GDN head/state shape mismatch')
    q, k = np.repeat(q, vh//kh, axis=-2), np.repeat(k, vh//kh, axis=-2)
    if normalize_qk:
        q = q/np.sqrt(np.sum(q*q, axis=-1, keepdims=True)+np.float32(1e-6))
        k = k/np.sqrt(np.sum(k*k, axis=-1, keepdims=True)+np.float32(1e-6))
    q = q/np.float32(np.sqrt(q.shape[-1]))
    log_decay = -np.exp(np.asarray(A_log, np.float32))*np.logaddexp(np.float32(0), np.asarray(a, np.float32)+np.asarray(dt_bias, np.float32))
    alpha, beta = np.exp(log_decay), sigmoid(b)
    assert np.all(log_decay <= 0) and np.all((alpha >= 0) & (alpha <= 1))
    assert np.all((beta >= 0) & (beta <= 1))
    decayed = state*alpha[..., None, None]
    prediction = np.sum(decayed*k[..., :, None], axis=-2, dtype=np.float32)
    delta = (v-prediction)*beta[..., None]
    new_state = decayed+k[..., :, None]*delta[..., None, :]
    output = np.sum(new_state*q[..., :, None], axis=-2, dtype=np.float32)
    return output, new_state, {'log_decay': log_decay, 'alpha': alpha, 'beta': beta}


def gdn_causal_conv1d_ref(x, weight, tail=None, *, activation=True):
    """Depthwise cross-correlation [T,C], weights [C,1,4] oldest->newest.

    Tail contains the three previous *unactivated* inputs in chronological order.
    """
    x, weight = np.asarray(x, np.float32), np.asarray(weight, np.float32)
    if x.ndim != 2 or weight.shape not in ((x.shape[1], 1, 4), (x.shape[1], 4)):
        raise ValueError('conv requires [T,C] and [C,1,4]')
    weight = weight.reshape(x.shape[1], 4)
    tail = np.zeros((3, x.shape[1]), np.float32) if tail is None else np.asarray(tail, np.float32)
    if tail.shape != (3, x.shape[1]):
        raise ValueError('invalid conv tail')
    joined = np.concatenate((tail, x), axis=0)
    out = np.empty_like(x)
    for t in range(len(x)):
        out[t] = np.sum(joined[t:t+4]*weight.T, axis=0, dtype=np.float32)
    return (silu(out) if activation else out), joined[-3:].copy()
