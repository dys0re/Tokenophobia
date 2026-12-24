"""Deterministic native motor alphabet and exact BF16 CompactLexiconHead."""
from dataclasses import dataclass
import json
from pathlib import Path
import struct
import numpy as np

from forge.binary import align, read_image, write_image

MAGIC = b'TPLEXIC\0'
LEXICON_HEADER = struct.Struct('<IIIIQQQQ16s')
SPECIAL_TOKENS = {'<|action_start|>': 248077, '<|action_end|>': 248078,
                  '<|action_sep|>': 248079, '<|thought_start|>': 248080, '<|thought_end|>': 248081}
# OpenSkydive emits case-sensitive names directly after a slice separator
# or after a space in a chord. Individual ASCII letters cannot substitute
# for the corresponding merged BPE rows during greedy readout.
SLICE_KEYS = (
    'LB RB MB Zero One Two Three Four Five Six Seven Eight Nine '
    'Caps Esc Alt Ctrl Shift RAlt RCtrl RShift Space Tab Backspace Enter '
    'PrintScreen Insert Delete Home End PageUp PageDown Left Up Right Down'
).split() + list("ABCDEFGHIJKLMNOPQRSTUVWXYZ;=,-./`[\\]'") + [f'F{i}' for i in range(1, 13)]
KEY_NAMES = ('dx dy wheel S0 S1 S2 S3 S4 S5 left right middle click double_click '
             'button buttons key keys ctrl alt shift super meta enter escape space tab '
             'backspace delete home end pageup pagedown up down insert '
             'Control_L Control_R Alt_L Alt_R Shift_L Shift_R Super_L Super_R '
             'Return Escape BackSpace Delete Home End Page_Up Page_Down Up Down Left Right '
             'Caps_Lock Num_Lock Print Scroll_Lock Pause KP_Enter').split()
PROTOCOL_CORPUS = [chr(i) for i in range(32, 127)] + ['\t', '\n', '\r']
PROTOCOL_CORPUS += KEY_NAMES + [' ' + key for key in KEY_NAMES]
PROTOCOL_CORPUS += SLICE_KEYS + [' ' + key for key in SLICE_KEYS]
PROTOCOL_CORPUS += [f'F{i}' for i in range(1, 25)]
PROTOCOL_CORPUS += [f'<|action_start|>{x} {y} {w}<|action_sep|>{s}:{key}<|action_end|>'
                    for x, y, w in [('-123', '+45', '0'), ('0', '0', '-1')]
                    for s in [f'S{i}' for i in range(6)] for key in ['0', '1', 'ctrl', 'a', 'left']]
PROTOCOL_CORPUS += ['dx dy wheel', 'S0 S1 S2 S3 S4 S5', '0123456789', '-+.,:;[]{}()=/_\\"\' ']


@dataclass
class CompactLexiconHead:
    local_to_global: np.ndarray
    global_to_local: np.ndarray
    weights: np.ndarray  # uint16 bit patterns, NOT a numeric FP16 conversion

    @property
    def weight_bytes(self):
        return self.weights.nbytes

    def validate(self):
        ids, reverse, weights = self.local_to_global, self.global_to_local, self.weights
        if (ids.dtype != np.dtype('<u4') or ids.shape != (512,) or len(set(ids.tolist())) != 512
                or reverse.dtype != np.dtype('<i4') or reverse.shape != (248320,)
                or weights.dtype != np.dtype('<u2') or weights.shape != (512, 4096)
                or np.any(ids >= len(reverse))):
            raise ValueError('invalid CompactLexiconHead dimensions or IDs')
        expected = np.full(248320, -1, dtype='<i4')
        expected[ids] = np.arange(512, dtype='<i4')
        if not np.array_equal(expected, reverse) or not set(SPECIAL_TOKENS.values()) <= set(ids.tolist()):
            raise ValueError('invalid bidirectional lexicon mapping')


def select_token_ids(model_dir):
    from tokenizers import Tokenizer
    path = Path(model_dir) / 'tokenizer.json'
    raw = json.loads(path.read_text())
    tokenizer = Tokenizer.from_file(str(path))
    valid = set(raw['model']['vocab'].values()) | {t['id'] for t in raw['added_tokens']}
    valid = {i for i in valid if 0 <= i < 248320}
    for text, expected in SPECIAL_TOKENS.items():
        if tokenizer.token_to_id(text) != expected:
            raise ValueError(f'special token mismatch {text}')
    selected = set(SPECIAL_TOKENS.values())
    for text in PROTOCOL_CORPUS:
        selected.update(tokenizer.encode(text, add_special_tokens=False).ids)
    if not selected <= valid or len(selected) > 512:
        raise ValueError(f'motor vocabulary exceeds 512 or contains invalid IDs: {len(selected)}')
    for token in sorted(valid - selected):
        if len(selected) == 512:
            break
        selected.add(token)
    if len(selected) != 512:
        raise ValueError('insufficient valid tokenizer IDs')
    return np.array(sorted(selected), dtype='<u4')


def build_lexicon(catalog):
    ids = select_token_ids(catalog.model_dir)
    reverse = np.full(248320, -1, dtype='<i4')
    reverse[ids] = np.arange(512, dtype='<i4')
    record = catalog.tensors['lm_head.weight']
    rows = np.empty((512, 4096), dtype='<u2')
    # Read 4 MiB in total rather than materializing the 1,940 MiB source head.
    with (catalog.model_dir / record.shard).open('rb') as f:
        for local, global_id in enumerate(ids):
            f.seek(record.offset + int(global_id) * 8192)
            data = f.read(8192)
            if len(data) != 8192:
                raise ValueError('truncated lm_head row')
            rows[local] = np.frombuffer(data, '<u2')
    result = CompactLexiconHead(ids, reverse, rows)
    result.validate()
    return result


def write_lexicon(path, lexicon):
    lexicon.validate()
    forward = 256  # absolute file offsets; every data array starts on 256B
    reverse = forward + lexicon.local_to_global.nbytes
    weights = align(reverse + lexicon.global_to_local.nbytes)
    header = LEXICON_HEADER.pack(512, 4096, 248320, 0, forward, reverse, weights,
                                  lexicon.weight_bytes, bytes(16))
    payload = bytearray(weights + lexicon.weight_bytes - 64)
    payload[:64] = header
    for offset, data in ((forward, lexicon.local_to_global), (reverse, lexicon.global_to_local),
                         (weights, lexicon.weights)):
        payload[offset - 64:offset - 64 + data.nbytes] = data.tobytes()
    return write_image(path, MAGIC, payload)


def read_lexicon(path):
    payload = read_image(path, MAGIC)
    if len(payload) < 64:
        raise ValueError('truncated lexicon descriptor')
    count, hidden, vocab, dtype, fwd, rev, weights, size, reserved = LEXICON_HEADER.unpack_from(payload)
    if ((count, hidden, vocab, dtype, fwd, rev) != (512, 4096, 248320, 0, 256, 2304)
            or weights != align(rev + vocab * 4) or size != 512 * 4096 * 2
            or weights + size != len(payload) + 64 or reserved != bytes(16)
            or any(payload[64:fwd - 64])):
        raise ValueError('invalid lexicon descriptor')
    result = CompactLexiconHead(np.frombuffer(payload, '<u4', 512, fwd - 64).copy(),
                                np.frombuffer(payload, '<i4', vocab, rev - 64).copy(),
                                np.frombuffer(payload, '<u2', count * hidden, weights - 64)
                                .reshape(count, hidden).copy())
    result.validate()
    return result
