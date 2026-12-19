#!/usr/bin/env python3
"""Stage candidate pure-CT 3D streaming inference (official-crop compliant).

Inference contract:
  * Each forward sees one native 3D CT crop of shape 80x128x128 voxels. At
    8-9.6 um voxel spacing this is <= 0.75 x 1.23 x 1.23 mm (<= 2.5 mm/side).
  * Only voxels inside that crop are used; robust_mad normalization is computed
    from the crop; no mesh/segmentation/external channel is read.
  * Overlapping adjacent crops (stride 40/64/64 native voxels) are blended with
    a fixed separable Hann window; same weights/settings for every volume.
  * Output code.zarr/0 is Zarr v2 uint8, chunks 32^3, code =
    clip(floor(10*logit)+128, 1, 255), missing/outside-ROI chunks = 0.
    Global shape is the full native volume shape; only 32-aligned blocks that
    intersect the requested --origin/--shape (or --z-range) ROI are written
    (sparse native-grid z-ROI). .stream-meta records params, block box, per-block
    chunk/codes SHA256 and completion; --resume/--repair supported.
This is a stage engineering candidate; no read-text/gold/heldout claim.
"""
from __future__ import annotations
import argparse, bisect, hashlib, json, math, os, sys, time
from collections import OrderedDict
from itertools import product
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent
CROP_SHAPE = (80, 128, 128)
STRIDE = (40, 64, 64)
CHUNKS = (32, 32, 32)
META_VERSION = 1


def sha_bytes(b):
    return hashlib.sha256(b).hexdigest()


def sha_file(p):
    h = hashlib.sha256()
    with open(p, 'rb') as f:
        for b in iter(lambda: f.read(1 << 20), b''):
            h.update(b)
    return h.hexdigest()


def robust_mad_normalize(x, lower=1.0, upper=99.0):
    """Reimplementation of vc_reader Normalize('robust') used in training."""
    x = np.asarray(x, dtype=np.float32)
    p1, p99 = [float(v) for v in np.percentile(x, [lower, upper])]
    p1f, p99f = np.float32(p1), np.float32(p99)
    xc = np.clip(x, p1f, p99f).astype(np.float32)
    med = np.float32(np.median(xc))
    mad = np.float32(np.median(np.abs(xc - med).astype(np.float32)))
    scale = np.float32(1.4826 * mad)
    if not (np.isfinite(scale) and float(scale) >= 1e-6):
        std = float(np.asarray(x, dtype=np.float64).std())
        span = float(p99f) - float(p1f)
        scale = np.float32(abs(std) if abs(std) >= 1e-6
                           else (abs(span) / 2 if abs(span) / 2 >= 1e-6 else 1.0))
    return ((xc - med) / scale).astype(np.float32)


def axis_origins(length, patch, stride):
    length, patch, stride = int(length), int(patch), int(stride)
    if length < patch:
        raise ValueError(f'volume axis length {length} < crop {patch}')
    last = length - patch
    out = list(range(0, last + 1, stride))
    if out[-1] != last:
        out.append(last)
    return out


def hann_window(shape):
    ws = []
    for n in shape:
        i = np.arange(n, dtype=np.float64)
        w = 0.5 - 0.5 * np.cos(2.0 * np.pi * (i + 0.5) / n)
        w = np.maximum(w, 1e-3)
        ws.append(w)
    win = ws[0][:, None, None] * ws[1][None, :, None] * ws[2][None, None, :]
    return (win / win.max()).astype(np.float64)


def align_block_box(origin, shape, out_shape, bs=32):
    box = []
    for d in range(3):
        lo = max(0, int(origin[d]) // bs * bs)
        hi = min(int(out_shape[d]), ((int(origin[d] + shape[d]) + bs - 1) // bs) * bs)
        box.append((lo, hi))
    return tuple(box)


class ZarrV2Reader:
    """Local Zarr v2 reader with arbitrary bbox reads and bounded chunk LRU."""

    def __init__(self, root, lru_chunks=256, missing_policy='fill'):
        self.root = Path(root)
        meta = json.loads((self.root / '.zarray').read_text())
        if int(meta.get('zarr_format', 2)) != 2:
            raise ValueError('only zarr v2 supported')
        self.shape = tuple(int(v) for v in meta['shape'])
        self.chunks = tuple(int(v) for v in meta['chunks'])
        self.dtype = np.dtype(meta['dtype'])
        self.fill_value = meta.get('fill_value', 0)
        self.compressor = meta.get('compressor')
        self.missing_policy = missing_policy
        self.missing_chunks = 0
        self._cache = OrderedDict()
        self._lru = int(lru_chunks)
        self._chunk_bytes = int(np.prod(self.chunks)) * self.dtype.itemsize

    def _load_chunk(self, cz, cy, cx):
        key = (cz, cy, cx)
        if key in self._cache:
            self._cache.move_to_end(key)
            return self._cache[key]
        p = self.root / str(cz) / str(cy) / str(cx)
        if not p.is_file():
            if self.missing_policy == 'error':
                raise FileNotFoundError(f'missing zarr chunk {p}')
            self.missing_chunks += 1
            arr = np.full(self.chunks, self.fill_value, dtype=self.dtype)
        else:
            raw = p.read_bytes()
            cid = self.compressor.get('id') if isinstance(self.compressor, dict) else None
            if cid is None:
                if len(raw) != self._chunk_bytes:
                    raise RuntimeError(f'chunk size mismatch {p}: {len(raw)} != {self._chunk_bytes}')
                arr = np.frombuffer(raw, dtype=self.dtype).reshape(self.chunks)
            elif cid == 'blosc':
                from numcodecs import blosc
                buf = blosc.decompress(raw)
                if len(buf) != self._chunk_bytes:
                    raise RuntimeError(f'decoded chunk size mismatch {p}')
                arr = np.frombuffer(buf, dtype=self.dtype).reshape(self.chunks)
            else:
                raise RuntimeError(f'unsupported compressor {self.compressor!r}')
        self._cache[key] = arr
        if len(self._cache) > self._lru:
            self._cache.popitem(last=False)
        return arr

    def read_bbox(self, z0, z1, y0, y1, x0, x1):
        if not (0 <= z0 < z1 <= self.shape[0] and 0 <= y0 < y1 <= self.shape[1]
                and 0 <= x0 < x1 <= self.shape[2]):
            raise ValueError(f'bbox outside reader shape {self.shape}: {(z0,z1,y0,y1,x0,x1)}')
        out = np.full((z1 - z0, y1 - y0, x1 - x0), self.fill_value, dtype=self.dtype)
        starts = (z0, y0, x0); stops = (z1, y1, x1)
        ranges = [range(starts[d] // self.chunks[d], (stops[d] - 1) // self.chunks[d] + 1)
                  for d in range(3)]
        for cz, cy, cx in product(*ranges):
            chunk = self._load_chunk(cz, cy, cx)
            cstart = (cz * self.chunks[0], cy * self.chunks[1], cx * self.chunks[2])
            lo = [max(starts[d], cstart[d]) for d in range(3)]
            hi = [min(stops[d], cstart[d] + self.chunks[d]) for d in range(3)]
            out[lo[0] - z0:hi[0] - z0, lo[1] - y0:hi[1] - y0, lo[2] - x0:hi[2] - x0] = chunk[
                lo[0] - cstart[0]:hi[0] - cstart[0],
                lo[1] - cstart[1]:hi[1] - cstart[1],
                lo[2] - cstart[2]:hi[2] - cstart[2]]
        return out


class NativeSparseCodeWriter:
    """Sparse native-grid code.zarr writer with O(1) journal metadata."""

    def __init__(self, root, params, out_shape, block_box, resume=False, repair=False,
                 fsync_chunks=False, fsync_meta=False):
        self.root = Path(root)
        self.store = self.root / 'code.zarr'
        self.arrdir = self.store / '0'
        self.meta_path = self.root / '.stream-meta'
        self.journal_path = self.root / 'stream-journal.jsonl'
        self.params = params
        self.params_sha = hashlib.sha256(
            json.dumps(params, sort_keys=True, separators=(',', ':')).encode()).hexdigest()
        self.out_shape = tuple(int(v) for v in out_shape)
        self.block_size = int(params['block_size'])
        self.block_box = tuple((int(a), int(b)) for a, b in block_box)
        self.fsync_chunks = bool(fsync_chunks)
        self.fsync_meta = bool(fsync_meta)
        self.blocks = {}
        self.complete = False
        if resume or repair:
            self._resume(repair)
        else:
            if self.root.exists() and any(self.root.iterdir()):
                raise FileExistsError(f'non-empty output dir {self.root}')
            self._init_new()

    def _chunk_path(self, cz, cy, cx):
        return self.arrdir / str(cz) / str(cy) / str(cx)

    def _expected_blocks(self):
        bs = self.block_size
        for lo in product(*[range(lo, hi, bs) for lo, hi in self.block_box]):
            hi = tuple(min(lo[d] + bs, self.out_shape[d]) for d in range(3))
            yield 'z%d-%d_y%d-%d_x%d-%d' % (lo[0], hi[0], lo[1], hi[1], lo[2], hi[2]), lo, hi

    def _init_new(self):
        self.arrdir.mkdir(parents=True, exist_ok=True)
        (self.store / '.zgroup').write_text(json.dumps({'zarr_format': 2}) + '\n')
        (self.store / '.zattrs').write_text(json.dumps({}) + '\n')
        meta = {'chunks': list(CHUNKS), 'compressor': None, 'dimension_separator': '/',
                'dtype': '|u1', 'fill_value': 0, 'filters': None, 'order': 'C',
                'shape': list(self.out_shape), 'zarr_format': 2}
        (self.arrdir / '.zarray').write_text(json.dumps(meta, indent=2) + '\n')
        attrs = {'axis_order': 'ZYX', 'voxel_size_um': self.params['native_spacing_um'],
                 'output_index_mapping': 'native level grid index (voxel centres)',
                 'encoding': 'uint8 = clip(floor(10*logit)+128, 1, 255); 0 = no_prediction',
                 'model': self.params['model_id'],
                 'checkpoint_sha256': self.params['weights_sha256'],
                 'roi_origin': self.params['roi_origin'], 'roi_shape': self.params['roi_shape'],
                 'block_box': [list(x) for x in self.block_box]}
        (self.arrdir / '.zattrs').write_text(json.dumps(attrs, indent=2, sort_keys=True) + '\n')
        self.journal_path.write_text('')
        self._save_meta()

    def _save_meta(self):
        tmp = self.root / '.stream-meta.tmp'
        payload = {'version': 2, 'params': self.params, 'params_sha256': self.params_sha,
                   'output_shape': list(self.out_shape), 'chunks': list(CHUNKS),
                   'block_size': self.block_size, 'block_box': [list(x) for x in self.block_box],
                   'blocks_written': len(self.blocks), 'journal': self.journal_path.name,
                   'complete': bool(self.complete), 'updated_at': time.time()}
        with open(tmp, 'w') as f:
            json.dump(payload, f, indent=2, sort_keys=True)
            if self.fsync_meta:
                f.flush(); os.fsync(f.fileno())
        os.replace(tmp, self.meta_path)

    def _append_block(self, key, rec):
        with open(self.journal_path, 'a', encoding='utf-8') as f:
            f.write(json.dumps({'key': key, 'rec': rec}, separators=(',', ':')) + '\n')
            if self.fsync_meta:
                f.flush(); os.fsync(f.fileno())

    def _compact_journal(self):
        tmp = self.journal_path.with_name(self.journal_path.name + '.tmp')
        with open(tmp, 'w', encoding='utf-8') as f:
            for k, rec in self.blocks.items():
                f.write(json.dumps({'key': k, 'rec': rec}, separators=(',', ':')) + '\n')
            if self.fsync_meta:
                f.flush(); os.fsync(f.fileno())
        os.replace(tmp, self.journal_path)

    def _resume(self, repair):
        if not self.meta_path.is_file():
            raise FileNotFoundError(f'no metadata {self.meta_path}')
        meta = json.loads(self.meta_path.read_text())
        if meta.get('version') != 2:
            raise ValueError('metadata version mismatch')
        if meta.get('params_sha256') != self.params_sha:
            raise ValueError('parameter mismatch on resume/repair')
        if tuple(meta.get('output_shape', [])) != self.out_shape:
            raise ValueError('output_shape mismatch')
        if tuple(tuple(int(v) for v in x) for x in meta.get('block_box', [])) != self.block_box:
            raise ValueError('block_box mismatch')
        self.complete = bool(meta.get('complete', False))
        blocks = {}
        if self.journal_path.is_file():
            for line in self.journal_path.read_text(encoding='utf-8').splitlines():
                if not line.strip():
                    continue
                try:
                    row = json.loads(line)
                    blocks[str(row['key'])] = row['rec']
                except Exception:
                    continue
        expected = {k for k, _, _ in self._expected_blocks()}
        for k in list(blocks):
            if k not in expected:
                raise ValueError(f'unexpected block {k}')
        bad = []
        for key, rec in blocks.items():
            try:
                for ck, chash, _ in rec.get('chunks', []):
                    cz, cy, cx = (int(v) for v in ck.split('/'))
                    p = self._chunk_path(cz, cy, cx)
                    if not p.is_file() or sha_file(p) != chash:
                        raise ValueError(f'bad chunk {ck}')
            except Exception:
                bad.append(key)
        if bad:
            self.complete = False
            if not repair:
                raise ValueError(f'corrupt/missing blocks: {bad[:5]} count={len(bad)}')
            for k in bad:
                blocks.pop(k, None)
        self.blocks = blocks
        if repair:
            self._compact_journal()
        self._save_meta()

    def write_block(self, lo, hi, codes, coverage=None):
        lo = tuple(int(v) for v in lo); hi = tuple(int(v) for v in hi)
        size = tuple(hi[d] - lo[d] for d in range(3))
        codes = np.ascontiguousarray(codes, dtype=np.uint8)
        key = 'z%d-%d_y%d-%d_x%d-%d' % (lo[0], hi[0], lo[1], hi[1], lo[2], hi[2])
        recs = []
        for cz in range(lo[0] // 32, (hi[0] + 31) // 32):
            for cy in range(lo[1] // 32, (hi[1] + 31) // 32):
                for cx in range(lo[2] // 32, (hi[2] + 31) // 32):
                    c0 = (cz * 32, cy * 32, cx * 32); c1 = tuple(x + 32 for x in c0)
                    i0 = tuple(max(c0[d], lo[d]) for d in range(3))
                    i1 = tuple(min(c1[d], hi[d]) for d in range(3))
                    if any(i0[d] >= i1[d] for d in range(3)):
                        continue
                    buf = np.zeros(CHUNKS, dtype=np.uint8)
                    buf[i0[0] - c0[0]:i1[0] - c0[0], i0[1] - c0[1]:i1[1] - c0[1],
                        i0[2] - c0[2]:i1[2] - c0[2]] = codes[
                        i0[0] - lo[0]:i1[0] - lo[0], i0[1] - lo[1]:i1[1] - lo[1],
                        i0[2] - lo[2]:i1[2] - lo[2]]
                    p = self._chunk_path(cz, cy, cx)
                    p.parent.mkdir(parents=True, exist_ok=True)
                    raw = buf.tobytes(order='C')
                    tmp = p.with_name(p.name + '.tmp')
                    with open(tmp, 'wb') as f:
                        f.write(raw)
                        if self.fsync_chunks:
                            f.flush(); os.fsync(f.fileno())
                    os.replace(tmp, p)
                    recs.append((f'{cz}/{cy}/{cx}', sha_bytes(raw), int(buf.size)))
        rec = {
            'origin': list(lo), 'shape': list(size), 'count': int(codes.size),
            'covered': int(coverage.sum()) if coverage is not None else int(codes.size),
            'codes_sha256': sha_bytes(codes.tobytes(order='C')), 'chunks': recs,
            'written_at': time.time()}
        self.blocks[key] = rec
        self.complete = False
        self._append_block(key, rec)
        return key

    def verify(self):
        expected = {k for k, _, _ in self._expected_blocks()}
        missing = sorted(expected - set(self.blocks))
        bad = []
        for key, rec in self.blocks.items():
            for ck, chash, _ in rec.get('chunks', []):
                cz, cy, cx = (int(v) for v in ck.split('/'))
                p = self._chunk_path(cz, cy, cx)
                if not p.is_file() or sha_file(p) != chash:
                    bad.append(key); break
        return {'complete': bool(self.complete and not missing and not bad),
                'blocks_written': len(self.blocks), 'expected_blocks': len(expected),
                'missing_blocks': len(missing), 'bad_blocks': len(bad),
                'output_shape': list(self.out_shape), 'block_box': [list(x) for x in self.block_box]}

    def finalize(self):
        st = self.verify()
        if st['missing_blocks'] or st['bad_blocks']:
            self.complete = False; self._save_meta()
            raise ValueError(f"cannot finalize missing={st['missing_blocks']} bad={st['bad_blocks']}")
        self.complete = True; self._save_meta()
        return self.verify()

def load_candidate_model(config_path, weights_path, device, villa_root=None):
    import torch
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.enabled = False
    villa_root = villa_root or os.environ.get('VESUVIUS_VILLA_SRC')
    if villa_root:
        src = str(Path(villa_root) / 'vesuvius' / 'src')
        if src not in sys.path:
            sys.path.insert(0, src)
    import json as _json
    from vesuvius.ink_detection.config import InkConfig
    from vesuvius.ink_detection.models.model import make_model
    from vesuvius.ink_detection.models.checkpoint import load_model_state
    with open(config_path, 'r', encoding='utf-8') as f:
        authored = _json.load(f)
    ink_config = InkConfig.from_mapping(authored)
    model = make_model(ink_config)
    payload = torch.load(str(weights_path), map_location='cpu', weights_only=False)
    state = payload.get('model') if isinstance(payload, dict) and 'model' in payload else payload
    load_model_state(model, state)
    model.to(device).eval()
    model.requires_grad_(False)
    return model, ink_config.data.normalization


def run(args):
    if args.repair and not args.resume:
        raise ValueError('--repair requires --resume')
    reader = ZarrV2Reader(args.zarr, lru_chunks=args.lru_chunks, missing_policy=args.missing_chunk_policy)
    if args.z_range is not None:
        z0, z1 = int(args.z_range[0]), int(args.z_range[1])
        origin = (z0, 0, 0); shape = (z1 - z0, reader.shape[1], reader.shape[2])
    else:
        origin = tuple(int(v) for v in (args.origin or [0, 0, 0]))
        shape = tuple(int(v) for v in (args.shape or reader.shape))
    for d in range(3):
        if origin[d] < 0 or origin[d] + shape[d] > reader.shape[d]:
            raise ValueError(f'ROI outside reader dim{d}: {origin} {shape} {reader.shape}')
    patch = tuple(CROP_SHAPE); stride = tuple(STRIDE)
    origins_axis = [axis_origins(reader.shape[d], patch[d], stride[d]) for d in range(3)]
    for d in range(3):
        if reader.shape[d] < patch[d]:
            raise ValueError(f'reader dim{d}={reader.shape[d]} < crop {patch[d]}')
    block_box = align_block_box(origin, shape, reader.shape, bs=32)
    grid_weight = hann_window(patch)
    use_amp = bool(getattr(args, 'amp', False))
    if use_amp and not str(args.device).startswith('cuda'):
        raise ValueError('--amp requires a cuda device')
    pitch = float(args.native_spacing_um)
    max_mm = max(patch[d] * pitch for d in range(3)) / 1000.0
    if max_mm > 2.5 + 1e-9:
        raise ValueError(f'crop physical extent {max_mm:.3f} mm exceeds 2.5 mm')
    weights_path = Path(args.weights)
    params = {
        'schema': 'vesuvius_3d_ink_candidate_native_sparse_v1',
        'zarr': str(Path(args.zarr).resolve()), 'reader_shape': list(reader.shape),
        'roi_origin': list(origin), 'roi_shape': list(shape), 'block_size': 32,
        'crop_shape': list(patch), 'stride': list(stride), 'native_spacing_um': pitch,
        'crop_max_extent_mm': round(max_mm, 6), 'window': 'separable_hann_floor_1e-3',
        'weights': str(weights_path.resolve()), 'weights_sha256': sha_file(weights_path),
        'config': str(Path(args.config).resolve()), 'config_sha256': sha_file(args.config),
        'model_id': args.model_id, 'forward': args.forward, 'device': args.device,
        'output_scope': 'native_grid_sparse_roi',
        'amp': use_amp,
    }
    writer = NativeSparseCodeWriter(args.out, params, reader.shape, block_box,
                                    resume=args.resume, repair=args.repair,
                                    fsync_chunks=bool(args.fsync_chunks),
                                    fsync_meta=bool(args.fsync_meta))
    if args.repair and writer.complete:
        writer.complete = False; writer._save_meta()
    if args.forward == 'mock':
        model = None; norm_config = None
        def forward_fn(crop_raw):
            x = robust_mad_normalize(crop_raw)
            return (0.3 * x + 0.1).astype(np.float32)
    else:
        model, norm_config = load_candidate_model(args.config, weights_path, args.device, args.villa_root)
        import torch
        if str(args.device).startswith('cuda'):
            torch.cuda.reset_peak_memory_stats()
        def forward_fn(crop_raw):
            x = robust_mad_normalize(crop_raw)
            xt = torch.from_numpy(np.ascontiguousarray(x))[None, None].to(args.device)
            with torch.no_grad():
                if use_amp:
                    with torch.autocast('cuda', dtype=torch.float16):
                        out = model(xt)
                else:
                    out = model(xt)
                out = out['ink'] if isinstance(out, dict) else out
            return out[0, 0].detach().float().cpu().numpy()
    tile_cache = OrderedDict()
    tiles_forwarded = 0; blocks_written = 0
    t_start = time.perf_counter()
    for by in range(block_box[1][0], block_box[1][1], 32):
        for bx in range(block_box[2][0], block_box[2][1], 32):
            for bz in range(block_box[0][0], block_box[0][1], 32):
                lo = (bz, by, bx)
                hi = (min(bz + 32, reader.shape[0]), min(by + 32, reader.shape[1]),
                      min(bx + 32, reader.shape[2]))
                key = 'z%d-%d_y%d-%d_x%d-%d' % (lo[0], hi[0], lo[1], hi[1], lo[2], hi[2])
                if key in writer.blocks:
                    continue
                # candidate tile origins intersecting this block
                axis_cands = []
                for d in range(3):
                    oo = origins_axis[d]
                    i0 = bisect.bisect_right(oo, lo[d] - patch[d])
                    i1 = bisect.bisect_left(oo, hi[d])
                    axis_cands.append(oo[i0:i1])
                if any(len(a) == 0 for a in axis_cands):
                    raise RuntimeError(f'no tiles cover block {key}')
                num = np.zeros(tuple(hi[d] - lo[d] for d in range(3)), dtype=np.float64)
                den = np.zeros_like(num)
                for st in product(*axis_cands):
                    st = tuple(int(v) for v in st)
                    if st in tile_cache:
                        tile_cache.move_to_end(st); logits = tile_cache[st]
                    else:
                        crop = reader.read_bbox(st[0], st[0] + patch[0], st[1], st[1] + patch[1],
                                                st[2], st[2] + patch[2])
                        if crop.shape != patch:
                            raise RuntimeError(f'crop shape {crop.shape} != {patch}')
                        logits = np.asarray(forward_fn(crop), dtype=np.float32)
                        if logits.shape != patch or not np.isfinite(logits).all():
                            raise ValueError(f'invalid logits shape={logits.shape}')
                        tiles_forwarded += 1
                        tile_cache[st] = logits
                        if len(tile_cache) > args.lru_tiles:
                            tile_cache.popitem(last=False)
                    a0 = tuple(max(lo[d], st[d]) for d in range(3))
                    a1 = tuple(min(hi[d], st[d] + patch[d]) for d in range(3))
                    if any(a0[d] >= a1[d] for d in range(3)):
                        continue
                    tsl = tuple(slice(a0[d] - st[d], a1[d] - st[d]) for d in range(3))
                    bsl = tuple(slice(a0[d] - lo[d], a1[d] - lo[d]) for d in range(3))
                    wsl = grid_weight[tsl]
                    num[bsl] += logits[tsl].astype(np.float64) * wsl
                    den[bsl] += wsl
                cov = den > 0.0
                if not cov.all():
                    raise RuntimeError(f'uncovered voxels in block {key}: {int((~cov).sum())}')
                avg = (num[cov] / den[cov]).astype(np.float32)
                codes_block = np.zeros(tuple(hi[d] - lo[d] for d in range(3)), dtype=np.uint8)
                scaled = np.floor(10.0 * avg.astype(np.float64)) + 128.0
                codes_block[cov] = np.clip(scaled, 1.0, 255.0).astype(np.uint8)
                writer.write_block(lo, hi, codes_block, cov)
                blocks_written += 1
                if blocks_written % 16 == 0:
                    print(f'block {key} written={blocks_written} tiles_fwd={tiles_forwarded} '
                          f'elapsed={time.perf_counter()-t_start:.1f}s', flush=True)
    stats = writer.finalize()
    elapsed = time.perf_counter() - t_start
    peak_gpu = 0.0
    if args.forward != 'mock' and str(args.device).startswith('cuda'):
        import torch
        peak_gpu = round(torch.cuda.max_memory_allocated() / 2**20, 2)
    manifest = {
        'schema': 'vesuvius_3d_ink_candidate_infer_v1', 'status': 'ready',
        'params': params, 'params_sha256': writer.params_sha,
        'runtime': {'tiles_forwarded': tiles_forwarded, 'blocks_written': blocks_written,
                    'elapsed_s': round(elapsed, 3), 'reader_missing_chunks': reader.missing_chunks,
                    'peak_gpu_mib': peak_gpu, 'fsync_chunks': bool(args.fsync_chunks),
                    'fsync_meta': bool(args.fsync_meta), 'lru_tiles': args.lru_tiles,
                    'amp': use_amp,
                    'block_order': 'y_x_z'},
        'verify': stats,
        'claims': {'training_performed': False, 'read_text_claim': 'NOT_DONE',
                   'real_heldout_verified': False, 'official_attainment_claim': 'NOT_DONE'},
    }
    if args.output_manifest:
        mp = Path(args.output_manifest); mp.parent.mkdir(parents=True, exist_ok=True)
        mp.write_text(json.dumps(manifest, indent=2) + '\n')
    print(json.dumps({'verify': stats, 'runtime': manifest['runtime']}, indent=2), flush=True)
    return 0


def build_parser():
    p = argparse.ArgumentParser(description='Candidate pure-CT native-crop streaming inference')
    p.add_argument('--zarr', required=True)
    p.add_argument('--out', required=True)
    p.add_argument('--origin', nargs=3, type=int, default=None)
    p.add_argument('--shape', nargs=3, type=int, default=None)
    p.add_argument('--z-range', nargs=2, type=int, default=None)
    p.add_argument('--native-spacing-um', type=float, default=9.6)
    p.add_argument('--config', default=str(HERE / 'deploy_model_config.json'))
    p.add_argument('--weights', default=str(HERE / 'weights' / 'candidate_model.pth'))
    p.add_argument('--model-id', default='candidate_pure_ct_unet_v1')
    p.add_argument('--device', default='cpu')
    p.add_argument('--villa-root', default=None)
    p.add_argument('--forward', choices=['model', 'mock'], default='model')
    p.add_argument('--amp', action='store_true', default=False, help='optional CUDA FP16 autocast (default FP32)')
    p.add_argument('--lru-tiles', type=int, default=512)
    p.add_argument('--fsync-chunks', dest='fsync_chunks', action='store_true', default=False)
    p.add_argument('--no-fsync-chunks', dest='fsync_chunks', action='store_false')
    p.add_argument('--fsync-meta', dest='fsync_meta', action='store_true', default=False)
    p.add_argument('--no-fsync-meta', dest='fsync_meta', action='store_false')
    p.add_argument('--lru-chunks', type=int, default=256)
    p.add_argument('--missing-chunk-policy', choices=['fill', 'error'], default='fill')
    p.add_argument('--resume', action='store_true')
    p.add_argument('--repair', action='store_true')
    p.add_argument('--output-manifest', default=None)
    return p


def main(argv=None):
    args = build_parser().parse_args(argv)
    try:
        return run(args)
    except Exception as e:
        print(f'ERROR: {type(e).__name__}: {e}', file=sys.stderr)
        return 1


if __name__ == '__main__':
    raise SystemExit(main())
