"""Deterministic offline bundle; POD descriptors followed by UTF-8 model metadata.

The manifest binds every companion artifact by SHA256, size, CRC and kind. The
model fingerprint includes the complete checkpoint, config, index and tokenizer.
Weights remain in hardware-independent checkpoint logical order.
"""
import hashlib
import json
from pathlib import Path
import struct
import zlib

from forge.binary import HEADER, align, read_image, validate_image, write_chunks, write_image
from forge.inspect.model_catalog import DTYPE_BYTES, ModelCatalog, require
from forge.pack.lexicon import build_lexicon, read_lexicon, write_lexicon
from forge.plan.memory_colorer import read_memory, solve_memory, write_memory

MANIFEST_MAGIC = b'TPMANIF\0'
WEIGHTS_MAGIC = b'TPWEIGH\0'
OBJECT_HEADER = struct.Struct('<32sIIIIQQ')
TENSOR_DESCRIPTOR = struct.Struct('<96sIIQQ8II4sQ8s')
ARTIFACT_DESCRIPTOR = struct.Struct('<32s32sQQII40s')
DTYPES = {'BF16': 0, 'F32': 2, 'F8_E4M3': 3, 'U8': 6}
DTYPES_REVERSE = {v: k for k, v in DTYPES.items()}


def sha256_file(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as f:
        for chunk in iter(lambda: f.read(8 << 20), b''):
            digest.update(chunk)
    return digest.digest()


def _cstring(value, size):
    encoded = value.encode('utf-8')
    require(len(encoded) < size and b'\0' not in encoded, 'POD string too long')
    return encoded


def _read_string(raw):
    value, _, tail = raw.partition(b'\0')
    require(bool(value) and not any(tail), 'invalid POD string')
    return value.decode('utf-8')


def _tensor_descriptor(record, shard_index, offset=None, source_bytes=0):
    return TENSOR_DESCRIPTOR.pack(_cstring(record.name, 96), DTYPES[record.dtype], len(record.shape),
                                  record.offset if offset is None else offset, record.nbytes,
                                  *(list(record.shape) + [0] * (8 - len(record.shape))), shard_index, bytes(4), source_bytes, bytes(8))


def _read_tensor(data, offset):
    fields = TENSOR_DESCRIPTOR.unpack_from(data, offset)
    name, dtype, rank, start, size = fields[:5]
    extents, shard, reserved = fields[5:13], fields[13], fields[14]
    require(dtype in DTYPES_REVERSE and 0 < rank <= 8 and not any(reserved)
            and not any(fields[16]) and all(d > 0 for d in extents[:rank]) and not any(extents[rank:]), 'invalid tensor descriptor')
    import math
    dtype = DTYPES_REVERSE[dtype]
    shape = list(extents[:rank])
    require(math.prod(shape) * DTYPE_BYTES[dtype] == size, 'tensor byte count mismatch')
    require(not fields[15] or start <= fields[15] and size <= fields[15] - start, 'source tensor bounds')
    return {'name': _read_string(name), 'dtype': dtype, 'shape': shape,
            'offset': start, 'nbytes': size, 'shard_index': shard, 'source_bytes': fields[15]}


def write_weights(path, catalog, names, fingerprint):
    names = sorted(catalog.tensors if names == 'all' else set(names))
    require(bool(names) and set(names) <= set(catalog.tensors), 'invalid weight slice names')
    records = [catalog.tensors[name] for name in names]
    data_offset = align(256 + len(records) * TENSOR_DESCRIPTOR.size)
    cursor, descriptors, locations = data_offset, [], []
    for record in records:
        cursor = align(cursor)
        descriptors.append(_tensor_descriptor(record, 0, cursor))
        locations.append(cursor)
        cursor += record.nbytes
    prefix = bytearray(data_offset - 64)
    prefix[:64] = OBJECT_HEADER.pack(bytes.fromhex(fingerprint), len(records), 0,
                                   TENSOR_DESCRIPTOR.size, 0, 256, data_offset)
    for i, descriptor in enumerate(descriptors):
        start = 256 - 64 + i * TENSOR_DESCRIPTOR.size
        prefix[start:start + TENSOR_DESCRIPTOR.size] = descriptor

    def chunks():
        yield prefix
        position = data_offset
        for record, location in zip(records, locations):
            yield bytes(location - position)
            with (catalog.model_dir / record.shard).open('rb') as f:
                f.seek(record.offset)
                remaining = record.nbytes
                while remaining:
                    chunk = f.read(min(8 << 20, remaining))
                    require(bool(chunk), 'truncated source weight')
                    yield chunk
                    remaining -= len(chunk)
            position = location + record.nbytes

    return write_chunks(path, WEIGHTS_MAGIC, chunks(), cursor - 64)


def read_weights(path):
    """Validate without materializing a full ~9 GiB weight bundle."""
    validate_image(path, WEIGHTS_MAGIC)
    with Path(path).open('rb') as f:
        f.seek(64)
        raw = f.read(64)
        require(len(raw) == 64, 'truncated weights header')
        fingerprint, count, reserved, descriptor_size, flags, start, data_offset = OBJECT_HEADER.unpack(raw)
        require(count > 0 and not reserved and not flags and descriptor_size == TENSOR_DESCRIPTOR.size
                and start == 256 and data_offset == align(start + count * descriptor_size)
                and data_offset <= Path(path).stat().st_size, 'invalid weights header')
        require(not any(f.read(start - 128)), 'invalid weight header padding')
        descriptors = f.read(count * descriptor_size)
        require(len(descriptors) == count * descriptor_size, 'truncated weight descriptors')
        tensors = [_read_tensor(descriptors, i * descriptor_size) for i in range(count)]
        require(not any(f.read(data_offset - (start + count * descriptor_size))), 'invalid weight descriptor padding')
        cursor = data_offset
        for record in tensors:
            require(record['shard_index'] == 0 and record['offset'] == align(cursor), 'invalid weight offset')
            f.seek(cursor)
            require(not any(f.read(record['offset'] - cursor)), 'invalid weight padding')
            cursor = record['offset'] + record['nbytes']
        require(cursor == Path(path).stat().st_size, 'invalid weights length')
        require(len({r['name'] for r in tensors}) == count, 'duplicate weights')
        require([r['name'] for r in tensors] == sorted(r['name'] for r in tensors), 'weight order')
    return {'fingerprint': fingerprint.hex(), 'tensors': tensors}


def write_manifest(path, catalog, fingerprint, artifact_paths):
    shards = sorted({r.shard for r in catalog.tensors.values()})
    records = [catalog.tensors[n] for n in sorted(catalog.tensors)]
    tensor_offset = 256
    artifact_offset = align(tensor_offset + len(records) * TENSOR_DESCRIPTOR.size)
    json_offset = align(artifact_offset + len(artifact_paths) * ARTIFACT_DESCRIPTOR.size)
    metadata = {'compiler': 'tokenophobia-forge', 'schema_version': 1,
                'shards': [{'name': name, 'bytes': (catalog.model_dir / name).stat().st_size} for name in shards],
                'model': catalog.summary()}
    encoded = json.dumps(metadata, sort_keys=True, separators=(',', ':'), ensure_ascii=True).encode()
    payload = bytearray(json_offset - 64 + len(encoded))
    payload[:64] = OBJECT_HEADER.pack(bytes.fromhex(fingerprint), len(records), len(artifact_paths),
                                    TENSOR_DESCRIPTOR.size, ARTIFACT_DESCRIPTOR.size, tensor_offset, json_offset)
    for i, record in enumerate(records):
        start = tensor_offset - 64 + i * TENSOR_DESCRIPTOR.size
        payload[start:start + TENSOR_DESCRIPTOR.size] = _tensor_descriptor(record, shards.index(record.shard),
                source_bytes=(catalog.model_dir / record.shard).stat().st_size)
    for i, (kind, artifact) in enumerate(artifact_paths):
        artifact = Path(artifact)
        with artifact.open('rb') as f:
            header = HEADER.unpack(f.read(64))
        start = artifact_offset - 64 + i * ARTIFACT_DESCRIPTOR.size
        payload[start:start + ARTIFACT_DESCRIPTOR.size] = ARTIFACT_DESCRIPTOR.pack(
            _cstring(artifact.name, 32), sha256_file(artifact), artifact.stat().st_size,
            header[5], header[4], kind, bytes(40))
    payload[json_offset - 64:] = encoded
    return write_image(path, MANIFEST_MAGIC, payload)


def read_manifest(path, verify_artifacts=True):
    path = Path(path)
    data = read_image(path, MANIFEST_MAGIC)
    require(len(data) >= 192, 'truncated manifest descriptor')
    fingerprint, count, na, ts, ars, tensor_offset, json_offset = OBJECT_HEADER.unpack_from(data)
    artifact_offset = align(tensor_offset + count * ts)
    require(count == 1096 and na in (2, 3) and ts == TENSOR_DESCRIPTOR.size and ars == ARTIFACT_DESCRIPTOR.size
            and tensor_offset == 256 and json_offset == align(artifact_offset + na * ars)
            and json_offset < len(data) + 64, 'invalid manifest descriptor')
    require(not any(data[64:tensor_offset - 64]) and
            not any(data[tensor_offset - 64 + count * ts:artifact_offset - 64]) and
            not any(data[artifact_offset - 64 + na * ars:json_offset - 64]), 'invalid manifest padding')
    metadata = json.loads(data[json_offset - 64:])
    tensors = [_read_tensor(data, tensor_offset - 64 + i * ts) for i in range(count)]
    require(len({r['name'] for r in tensors}) == count, 'duplicate manifest tensor')
    for tensor in tensors:
        require(tensor['shard_index'] < len(metadata['shards']), 'invalid shard reference')
        require(tensor['source_bytes'] == metadata['shards'][tensor['shard_index']]['bytes']
                and tensor['offset'] + tensor['nbytes'] <= tensor['source_bytes'],
                'invalid source tensor bounds')
    artifacts = []
    kinds = []
    for i in range(na):
        name, digest, size, payload_size, crc, kind, reserved = ARTIFACT_DESCRIPTOR.unpack_from(
            data, artifact_offset - 64 + i * ars)
        name = _read_string(name)
        require(Path(name).name == name and kind in (1, 2, 3) and not any(reserved), 'invalid artifact descriptor')
        kinds.append(kind)
        if verify_artifacts:
            artifact = path.parent / name
            require(artifact.is_file() and artifact.stat().st_size == size
                    and sha256_file(artifact) == digest, 'artifact checksum mismatch')
            with artifact.open('rb') as f:
                header = HEADER.unpack(f.read(64))
            require(header[4] == crc and header[5] == payload_size, 'artifact header mismatch')
            if kind == 1:
                read_memory(artifact)
            elif kind == 2:
                read_lexicon(artifact)
            else:
                require(read_weights(artifact)['fingerprint'] == fingerprint.hex(), 'weight fingerprint mismatch')
        artifacts.append({'name': name, 'sha256': digest.hex(), 'bytes': size, 'crc32': crc, 'kind': kind})
    require(sorted(kinds) == ([1, 2] if na == 2 else [1, 2, 3]), 'invalid artifact kinds')
    require(len({a['name'] for a in artifacts}) == na, 'duplicate artifact filename')
    return {'fingerprint': fingerprint.hex(), 'tensors': tensors, 'artifacts': artifacts, 'metadata': metadata}


def emit_bundle(model_dir, output_dir, *, vram_budget, weights=None, catalog=None):
    catalog = catalog or ModelCatalog(model_dir)
    output = Path(output_dir)
    output.mkdir(parents=True, exist_ok=True)
    fingerprint = catalog.fingerprint()
    plan = solve_memory(catalog, vram_budget=vram_budget)
    memory = write_memory(output / 'model.tpmemory', plan, output / 'model.tpmemory.json')
    lexicon = write_lexicon(output / 'model.tplexicon', build_lexicon(catalog))
    artifacts = [(1, memory), (2, lexicon)]
    if weights is not None:
        artifacts.append((3, write_weights(output / 'model.tpweights', catalog, weights, fingerprint)))
    manifest = write_manifest(output / 'model.tpmanifest', catalog, fingerprint, artifacts)
    return {'manifest': str(manifest), 'fingerprint': fingerprint, 'memory': plan.summary()}


def validate_bundle(manifest_path):
    return read_manifest(manifest_path, verify_artifacts=True)
