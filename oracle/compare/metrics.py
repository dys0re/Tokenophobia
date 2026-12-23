"""Architecture §10.3 gates. Missing discrete evidence never silently passes."""
import numpy as np


def _arrays(actual, ref):
    a, r = np.asarray(actual), np.asarray(ref)
    if a.shape != r.shape or not a.size:
        raise ValueError('metrics require equal, nonempty shapes')
    return a.astype(np.float64), r.astype(np.float64)


def max_abs(actual, ref):
    a, r = _arrays(actual, ref)
    return float(np.max(np.abs(a-r)))


def rel_l2(actual, ref):
    a, r = _arrays(actual, ref)
    n, d = np.linalg.norm(a-r), np.linalg.norm(r)
    return float(n/d) if d else (0. if n == 0 else float('inf'))


def cosine(actual, ref):
    a, r = _arrays(actual, ref)
    a, r = a.ravel(), r.ravel()
    an, rn = np.linalg.norm(a), np.linalg.norm(r)
    if an == 0 or rn == 0:
        return 1. if an == rn == 0 else 0.
    return float(np.clip(np.dot(a/an, r/rn), -1., 1.))


def margin_aware_top1(actual_logits, ref_logits, delta):
    a, r = _arrays(actual_logits, ref_logits)
    if delta < 0 or not np.isfinite(delta) or r.ndim < 1 or r.shape[-1] < 2:
        raise ValueError('invalid margin inputs')
    if not np.all(np.isfinite(a)) or not np.all(np.isfinite(r)):
        raise ValueError('non-finite logits')
    a, r = a.reshape(-1, a.shape[-1]), r.reshape(-1, r.shape[-1])
    top = np.partition(r, -2, axis=-1)[:, -2:]
    margin = top[:, 1]-top[:, 0]
    certain = margin > 2*delta
    match = a.argmax(-1) == r.argmax(-1)
    return {'all_match_rate': float(match.mean()), 'margin_match_rate': float(match[certain].mean()) if certain.any() else 1.,
            'sample_count': len(match), 'margin_sample_count': int(certain.sum())}


def check_gate(level, actual=None, ref=None, *, kind=None, invariants=None, delta=None,
               depth=None, steps=None):
    """Return bool, requiring explicit `invariants=True` for discrete evidence.

    O1 kinds: fp32_gemm, bf16_gemm, nvfp4, fp32_gdn, nvfp4_decode,
    fp8_quant. O3: gdn or fp8_kv. O5: delta or rollback. O7 has no
    numeric proxy: it requires steps>=10000 and the caller's lifecycle audit.
    """
    level = str(level).upper()
    if level not in {f'O{i}' for i in range(8)}:
        raise ValueError('unknown Oracle level')
    if level == 'O7':
        return bool(invariants is True and steps is not None and steps >= 10000)
    a, r = _arrays(actual, ref)
    if not np.all(np.isfinite(a)) or not np.all(np.isfinite(r)):
        return False
    original_a, original_r = np.asarray(actual), np.asarray(ref)
    exact = (original_a.dtype == original_r.dtype and
             original_a.tobytes(order='C') == original_r.tobytes(order='C'))
    if level in ('O0', 'O6'):
        return exact and invariants is True
    if invariants is not True:
        return False
    R = max(1., float(np.max(np.abs(r))))
    ma, rl, co = max_abs(a, r), rel_l2(a, r), cosine(a, r)
    if level == 'O1':
        if kind in ('nvfp4_decode', 'fp8_quant'):
            return exact
        thresholds = {'fp32_gemm': (3e-5, 1e-5), 'bf16_gemm': (.016, .006),
                      'nvfp4': (.02, .008), 'fp32_gdn': (5e-5, 2e-5)}
        if kind not in thresholds:
            raise ValueError('O1 requires an explicit operator kind')
        ab, re = thresholds[kind]
        return ma <= ab*R and rl <= re
    if level == 'O2':
        return ma <= .04*R and rl <= .015 and co >= .9998
    if level == 'O3':
        if kind == 'fp8_kv':
            return exact
        if kind != 'gdn':
            raise ValueError('O3 requires gdn or fp8_kv')
        return rl <= 1e-4
    if level == 'O4':
        if delta is None:
            raise ValueError('O4 requires a logit error bound delta')
        top = margin_aware_top1(a, r, delta)
        return ma <= .08*R and rl <= .03 and co >= .999 and top['margin_match_rate'] == 1. and top['all_match_rate'] >= .995
    if level == 'O5':
        if kind == 'rollback':
            return exact
        if kind != 'delta':
            raise ValueError('O5 requires rollback or delta')
        return bool(depth is not None and 0 <= depth <= 8 and ma <= 2e-4*R and rl <= 5e-5)
    raise AssertionError('unreachable')
