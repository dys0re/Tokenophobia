"""ARCHITECTURE §5 static arena, with half-open, event-ordered workspace lifetimes.

Phases: 0=vision, 1=projection/dequant, 2=MLP, 3=attention, 4=GDN.
The sequential compute stream must complete each phase before starting the next;
ingress writes only FRAME_RING and egress reads only committed outputs. No
workspace alias assumes that independent CUDA streams are implicitly ordered.
"""
from dataclasses import asdict, dataclass
from enum import IntEnum
import json
from pathlib import Path
import struct

from forge.binary import align, read_image, write_image
from forge.inspect.model_catalog import MIB

MAGIC = b'TPMEMRY\0'
PLAN_HEADER = struct.Struct('<QQQQIIII16s')
TARGET_PROFILE = struct.Struct('<QQQIIIIIIII8s')
REGION_DESCRIPTOR = struct.Struct('<32sQQII8s')
WORKSPACE_DESCRIPTOR = struct.Struct('<32sQQIIII')


class ResidencyPolicy(IntEnum):
    CompactOnly = 1
    FullLmHeadResident = 2
    HotEmbedTiered = 3


@dataclass(frozen=True)
class DeviceSpec:
    vram_bytes: int
    usable_vram_bytes: int = 0
    sm_arch: int = 0
    sm_count: int = 0
    l2_bytes: int = 0
    max_smem_per_block: int = 0
    fp8_tc: int = 0
    fp4_tc: int = 0
    tma_support: int = 0
    bf16_tc: int = 0
    arch_plugin_mask: int = 0


@dataclass(frozen=True)
class TargetProfile:
    vram_budget_bytes: int
    external_reserve: int
    workspace_bytes: int
    max_tape_len: int
    delta_max_nodes: int
    delta_max_depth: int = 8
    frame_ring_slots: int = 4
    residency: ResidencyPolicy = ResidencyPolicy.CompactOnly
    enable_p1_delta: int = 1
    enable_islands: int = 0

    def pack(self):
        return TARGET_PROFILE.pack(self.vram_budget_bytes, self.external_reserve, self.workspace_bytes,
                                   self.max_tape_len, self.delta_max_nodes, self.delta_max_depth,
                                   self.frame_ring_slots, int(self.residency), self.enable_p1_delta,
                                   self.enable_islands, 0, bytes(8))


@dataclass(frozen=True)
class Region:
    name: str
    offset: int
    size: int
    kind: int = 0  # 0=arena allocation, 1=external reserve


@dataclass(frozen=True)
class WorkspaceRegion:
    name: str
    offset: int  # relative to WORKSPACE_COLORED
    size: int
    first_use: int
    last_use: int  # exclusive; strictly ordered completion event
    color: int


def overlap(a, b):
    return a.offset < b.offset + b.size and b.offset < a.offset + a.size


def color_workspace(workspace_bytes):
    # Exact shares of the §5.3 2 GiB baseline, including 1/64 control, 3/64 guard.
    specs = [('WS_VISION', 16, 0, 1), ('WS_GEMM', 8, 0, 5),
             ('WS_DEQUANT', 8, 1, 2), ('WS_MLP', 8, 2, 3),
             ('WS_ATTN', 8, 3, 4), ('WS_GDN', 8, 4, 5),
             ('WS_HIDDEN', 4, 0, 5), ('WS_CONTROL', 1, 0, 5), ('WS_GUARD', 3, 0, 5)]
    colors = []
    assigned = []
    # Weighted interval graph coloring: a color is a fixed-size physical slot.
    for name, fraction, begin, end in sorted(specs, key=lambda s: (-s[1], s[0])):
        size = align(workspace_bytes * fraction // 64)
        chosen = None
        for index, color in enumerate(colors):
            if color['size'] >= size and all(end <= a or b <= begin for a, b in color['intervals']):
                chosen = index
                break
        if chosen is None:
            chosen = len(colors)
            colors.append({'size': size, 'intervals': []})
        colors[chosen]['intervals'].append((begin, end))
        assigned.append((name, size, begin, end, chosen))
    offsets, cursor = [], 0
    for color in colors:
        offsets.append(cursor)
        cursor += color['size']
    if cursor > workspace_bytes:
        raise ValueError('workspace coloring exceeds reservation')
    return sorted([WorkspaceRegion(name, offsets[c], size, begin, end, c)
                   for name, size, begin, end, c in assigned], key=lambda r: r.name)


@dataclass
class MemoryPlan:
    profile: TargetProfile
    regions: list
    workspace_regions: list
    arena_bytes: int
    total_bytes: int
    required_headroom: int

    @property
    def free_bytes(self):
        return self.profile.vram_budget_bytes - self.total_bytes

    def validate(self):
        p = self.profile
        names = ['W_BASE', 'W_LEXICON', 'KV_DATA', 'KV_SCALE', 'FRONTIER_BANKS',
                 'DELTA_PRIMARY', 'DELTA_AUX', 'FRAME_RING', 'WORKSPACE_COLORED',
                 'WEIGHT_LAYOUT_META', 'CONTROL', 'GRAPH_RUNTIME']
        if [r.name for r in self.regions] != names:
            raise ValueError('missing or reordered memory regions')
        if (not 0 < p.max_tape_len <= 262144 or not 0 < p.delta_max_nodes <= 65536 or p.delta_max_depth != 8
                or p.frame_ring_slots != 4 or p.enable_p1_delta != 1 or p.enable_islands not in (0, 1)
                or p.residency not in (ResidencyPolicy.CompactOnly, ResidencyPolicy.FullLmHeadResident)
                or self.required_headroom < 0 or self.free_bytes < self.required_headroom):
            raise ValueError('invalid profile or memory budget')
        end = 0
        for r in self.regions:
            if r.offset != end + (0 if r.kind else 256) or r.offset % 256 or r.size <= 0 or r.size % 256:
                raise ValueError('illegal region alignment/overlap/gap')
            if r.kind != (1 if r.name == 'GRAPH_RUNTIME' else 0):
                raise ValueError('invalid region kind')
            end = r.offset + r.size + (0 if r.kind else 256)
        by_name = {r.name: r for r in self.regions}
        if (end != self.total_bytes or by_name['GRAPH_RUNTIME'].offset != self.arena_bytes
                or by_name['GRAPH_RUNTIME'].size != p.external_reserve
                or by_name['WORKSPACE_COLORED'].size != p.workspace_bytes
                or by_name['KV_DATA'].size != align(p.max_tape_len * 16384)
                or by_name['KV_SCALE'].size != align(p.max_tape_len * 128)
                or by_name['CONTROL'].size != 256
                or by_name['W_LEXICON'].size != 4 * MIB
                or by_name['FRONTIER_BANKS'].size != 104 * MIB
                or by_name['FRAME_RING'].size < p.frame_ring_slots * 3840 * 2160 * 4
                or by_name['DELTA_PRIMARY'].size < p.delta_max_nodes * (789504 + 256)):
            raise ValueError('region/profile mismatch')
        if len({r.name for r in self.workspace_regions}) != len(self.workspace_regions):
            raise ValueError('duplicate workspace region')
        if self.workspace_regions != color_workspace(p.workspace_bytes):
            raise ValueError('noncanonical workspace lifetimes or sizes')
        for i, r in enumerate(self.workspace_regions):
            if (r.offset % 256 or r.size % 256 or r.offset < 0
                    or r.offset + r.size > p.workspace_bytes or r.first_use >= r.last_use):
                raise ValueError('invalid workspace region')
            for other in self.workspace_regions[i + 1:]:
                simultaneous = r.first_use < other.last_use and other.first_use < r.last_use
                if simultaneous and overlap(r, other):
                    raise ValueError('illegal workspace alias')
        return self

    def summary(self):
        profile = asdict(self.profile)
        profile['residency'] = self.profile.residency.name
        return {'profile': profile, 'arena_bytes': self.arena_bytes, 'arena_MiB': self.arena_bytes / MIB,
                'total_bytes': self.total_bytes, 'total_MiB': self.total_bytes / MIB,
                'free_bytes': self.free_bytes, 'free_MiB': self.free_bytes / MIB,
                'required_headroom_bytes': self.required_headroom,
                'regions': [dict(asdict(r), MiB=r.size / MIB) for r in self.regions],
                'workspace_regions': [asdict(r) for r in self.workspace_regions]}


def solve_memory(catalog, device=None, *, vram_budget=None, max_tape_len=262144,
                 workspace_bytes=None, headroom_fraction=.09, delta_max_nodes=None):
    if vram_budget is None:
        if device is None:
            raise ValueError('DeviceSpec or vram_budget is required')
        vram_budget = device.usable_vram_bytes or device.vram_bytes
    if (not isinstance(vram_budget, int) or vram_budget <= 0 or not 0 <= headroom_fraction < 1
            or not 0 < max_tape_len <= 262144):
        raise ValueError('invalid budget, headroom or tape capacity')
    if device and vram_budget > (device.usable_vram_bytes or device.vram_bytes):
        raise ValueError('budget exceeds DeviceSpec usable capacity')
    # Capacity-derived defaults, independent of GPU brand, SKU or SM architecture.
    if workspace_bytes is None:
        workspace_bytes = min(4096 * MIB, max(2048 * MIB, align(vram_budget // 8, 512 * MIB)))
    if workspace_bytes < 64 * 256 or workspace_bytes % 256:
        raise ValueError('workspace must be positive and 256B aligned')
    if delta_max_nodes is None:
        delta_max_nodes = 64 if workspace_bytes <= 2048 * MIB else 128
    if delta_max_nodes <= 0:
        raise ValueError('delta_max_nodes must be positive')
    base_bytes = catalog.summary()['total_bytes'] - catalog.tensors['lm_head.weight'].nbytes
    headroom = align(int(vram_budget * headroom_fraction))
    external = 512 * MIB
    primary = align(delta_max_nodes * (789504 + 256), 16 * MIB)
    auxiliary = align(delta_max_nodes * 256 * 1024, 16 * MIB)

    def sizes(policy, length):
        weights = base_bytes + (catalog.tensors['lm_head.weight'].nbytes
                                if policy == ResidencyPolicy.FullLmHeadResident else 0)
        return [('W_BASE', align(weights)), ('W_LEXICON', 4 * MIB),
                ('KV_DATA', align(length * 16384)), ('KV_SCALE', align(length * 128)),
                ('FRONTIER_BANKS', 104 * MIB), ('DELTA_PRIMARY', primary), ('DELTA_AUX', auxiliary),
                ('FRAME_RING', 128 * MIB), ('WORKSPACE_COLORED', workspace_bytes),
                ('WEIGHT_LAYOUT_META', 256 * MIB), ('CONTROL', 256), ('GRAPH_RUNTIME', external)]

    policy = ResidencyPolicy.CompactOnly
    if sum(size for _, size in sizes(ResidencyPolicy.FullLmHeadResident, max_tape_len)) + 11 * 512 + headroom <= vram_budget:
        policy = ResidencyPolicy.FullLmHeadResident
    # Monotonic byte-accurate bisection also handles partial tapes under tight budgets.
    lo, hi = 0, max_tape_len
    while lo < hi:
        mid = (lo + hi + 1) // 2
        if sum(size for _, size in sizes(policy, mid)) + 11 * 512 + headroom <= vram_budget:
            lo = mid
        else:
            hi = mid - 1
    if lo == 0:
        raise ValueError('budget cannot fit fixed regions and one tape token')
    regions, cursor = [], 0
    for name, size in sizes(policy, lo):
        external_region = name == 'GRAPH_RUNTIME'
        regions.append(Region(name, cursor + (0 if external_region else 256), size, int(external_region)))
        cursor += size + (0 if external_region else 512)
    profile = TargetProfile(vram_budget, external, workspace_bytes, lo, delta_max_nodes, residency=policy)
    return MemoryPlan(profile, regions, color_workspace(workspace_bytes), cursor - external,
                      cursor, headroom).validate()


def write_memory(path, plan, json_path=None):
    plan.validate()
    payload = bytearray(PLAN_HEADER.pack(plan.arena_bytes, plan.total_bytes, plan.required_headroom,
                                        plan.free_bytes, len(plan.regions), len(plan.workspace_regions),
                                        256, 0, bytes(16)))
    payload.extend(plan.profile.pack())
    for r in plan.regions:
        payload.extend(REGION_DESCRIPTOR.pack(r.name.encode(), r.offset, r.size, r.kind, 256, bytes(8)))
    for r in plan.workspace_regions:
        payload.extend(WORKSPACE_DESCRIPTOR.pack(r.name.encode(), r.offset, r.size,
                                                 r.first_use, r.last_use, r.color, 0))
    write_image(path, MAGIC, payload)
    if json_path:
        Path(json_path).write_text(json.dumps(plan.summary(), indent=2) + '\n')
    return Path(path)


def _name(raw):
    name, _, padding = raw.partition(b'\0')
    if not name or any(padding):
        raise ValueError('invalid POD descriptor name')
    return name.decode('ascii')


def read_memory(path):
    data = read_image(path, MAGIC)
    if len(data) < 128:
        raise ValueError('truncated memory descriptor')
    arena, total, headroom, free, nr, nw, alignment, flags, reserved = PLAN_HEADER.unpack_from(data)
    if alignment != 256 or flags or any(reserved) or len(data) != 128 + (nr + nw) * 64:
        raise ValueError('invalid memory descriptor')
    fields = TARGET_PROFILE.unpack_from(data, 64)
    if fields[-2] != 0 or any(fields[-1]):
        raise ValueError('invalid TargetProfile reserved bytes')
    profile = TargetProfile(*fields[:7], ResidencyPolicy(fields[7]), *fields[8:10])
    regions, workspace = [], []
    offset = 128
    for _ in range(nr):
        name, start, size, kind, alignment, reserved = REGION_DESCRIPTOR.unpack_from(data, offset)
        if alignment != 256 or any(reserved):
            raise ValueError('invalid region descriptor')
        regions.append(Region(_name(name), start, size, kind))
        offset += 64
    for _ in range(nw):
        name, start, size, begin, end, color, reserved = WORKSPACE_DESCRIPTOR.unpack_from(data, offset)
        if reserved:
            raise ValueError('invalid workspace descriptor')
        workspace.append(WorkspaceRegion(_name(name), start, size, begin, end, color))
        offset += 64
    plan = MemoryPlan(profile, regions, workspace, arena, total, headroom).validate()
    if free != plan.free_bytes:
        raise ValueError('memory free byte mismatch')
    return plan
