#!/usr/bin/env python3
"""Self-contained CPU mock tests for candidate_infer_v2.py (no torch/model needed).

Covers: default --lru-tiles 512, LRU-32 vs LRU-512 byte-identical mock output,
sparse full-shape output metadata, --origin/--shape ROI, --z-range ROI,
--resume on complete output, corrupt/missing chunk detection + --repair,
parameter mismatch rejection, and >2.5 mm crop rejection.
"""
import json, subprocess, sys, tempfile
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent
PKG = HERE.parent
PY = sys.executable


def write_synth(root, shape=(192, 128, 128), chunks=(32, 32, 32)):
    root.mkdir(parents=True, exist_ok=True)
    meta = {'chunks': list(chunks), 'compressor': None, 'dimension_separator': '/',
            'dtype': '<f4', 'fill_value': 0, 'filters': None, 'order': 'C',
            'shape': list(shape), 'zarr_format': 2}
    (root / '.zarray').write_text(json.dumps(meta) + '\n')
    (root / '.zattrs').write_text('{}')
    (root / '.zgroup').write_text(json.dumps({'zarr_format': 2}))
    z, y, x = np.indices(shape, dtype=np.float32)
    vol = (0.5 + 0.4 * np.sin(z / 7) * np.cos(y / 11) * np.sin(x / 13)).astype('<f4')
    for cz in range((shape[0] + 31) // 32):
        for cy in range((shape[1] + 31) // 32):
            for cx in range((shape[2] + 31) // 32):
                buf = np.zeros(chunks, dtype='<f4')
                sub = vol[cz*32:min((cz+1)*32, shape[0]), cy*32:min((cy+1)*32, shape[1]),
                          cx*32:min((cx+1)*32, shape[2])]
                buf[:sub.shape[0], :sub.shape[1], :sub.shape[2]] = sub
                p = root / str(cz) / str(cy) / str(cx)
                p.parent.mkdir(parents=True, exist_ok=True)
                p.write_bytes(buf.tobytes(order='C'))
    return root


def run(args, expect=0):
    cmd = [PY, '-B', str(PKG / 'candidate_infer_v2.py')] + [str(a) for a in args]
    p = subprocess.run(cmd, capture_output=True, text=True)
    if p.returncode != expect:
        print('STDOUT', p.stdout[-2000:]); print('STDERR', p.stderr[-2000:])
        raise AssertionError(f'rc={p.returncode} expected={expect}')
    return p


def chunk_bytes(out):
    arr = out / 'code.zarr' / '0'
    return sorted((p.relative_to(arr), p.read_bytes())
                  for p in arr.rglob('*') if p.is_file() and not p.name.startswith('.'))


def main():
    tmp = Path(tempfile.mkdtemp(prefix='cand_v2_pkg_test_'))
    fix = write_synth(tmp / 'fixture')
    dummy_w = tmp / 'dummy_weights.bin'; dummy_w.write_bytes(b'candidate-v2-mock-weights')
    base = ['--zarr', fix, '--native-spacing-um', '9.6', '--forward', 'mock',
            '--device', 'cpu', '--config', PKG / 'deploy_model_config.json',
            '--weights', dummy_w]
    roi = ['--origin', 0, 0, 0, '--shape', 80, 128, 128]

    # 1) default LRU = 512; output metadata + completeness
    out = tmp / 'out'
    run(base + ['--out', out] + roi + ['--output-manifest', tmp / 'manifest.json'])
    m = json.loads((tmp / 'manifest.json').read_text())
    assert m['runtime']['lru_tiles'] == 512, m['runtime']
    assert m['verify']['complete'] and m['verify']['missing_blocks'] == 0
    assert m['verify']['output_shape'] == [192, 128, 128]
    assert m['runtime']['blocks_written'] == 48 and m['runtime']['tiles_forwarded'] > 1
    assert m['params']['crop_max_extent_mm'] <= 2.5
    assert m['params']['amp'] is False and m['runtime']['amp'] is False
    z = json.loads((out / 'code.zarr' / '0' / '.zarray').read_text())
    assert z['shape'] == [192, 128, 128] and z['chunks'] == [32, 32, 32] and z['dtype'] == '|u1'
    ref = chunk_bytes(out)
    print('PASS v2 mock default lru=512', m['runtime'])

    # 2) LRU-32 vs LRU-512 byte-identical output
    out32 = tmp / 'out32'
    run(base + ['--out', out32, '--lru-tiles', 32] + roi)
    assert chunk_bytes(out32) == ref
    print('PASS v2 LRU32 vs LRU512 byte-identical output')

    # 3) resume on complete output leaves chunks intact
    run(base + ['--out', out, '--resume'] + roi)
    assert chunk_bytes(out) == ref
    print('PASS v2 resume complete')

    # 4) corrupt chunk detection + repair
    arr = out / 'code.zarr' / '0'
    p0 = sorted(p for p in arr.rglob('*') if p.is_file() and not p.name.startswith('.'))[0]
    raw = p0.read_bytes()
    p0.write_bytes(bytes([(raw[0] + 1) % 256]) + raw[1:])
    r = run(base + ['--out', out, '--resume'] + roi, expect=1)
    assert 'corrupt' in (r.stderr + r.stdout).lower()
    run(base + ['--out', out, '--resume', '--repair'] + roi)
    assert p0.read_bytes() == raw
    print('PASS v2 corrupt chunk detected + repair restored bytes')

    # 5) missing chunk detection + repair
    p0.unlink()
    run(base + ['--out', out, '--resume'] + roi, expect=1)
    run(base + ['--out', out, '--resume', '--repair'] + roi)
    assert chunk_bytes(out) == ref
    print('PASS v2 missing chunk detected + repair restored output')

    # 6) parameter mismatch rejected on resume
    r = run(base + ['--out', out, '--resume'] + roi + ['--native-spacing-um', '9.362'], expect=1)
    assert 'parameter mismatch' in (r.stderr + r.stdout).lower()
    print('PASS v2 parameter mismatch rejected')

    # 7) z-range ROI path
    outz = tmp / 'out_zrange'
    run(base + ['--out', outz, '--z-range', 0, 80])
    meta = json.loads((outz / '.stream-meta').read_text())
    assert meta['complete'] and meta['params']['roi_shape'] == [80, 128, 128]
    assert meta['block_box'] == [[0, 96], [0, 128], [0, 128]]
    assert meta['output_shape'] == [192, 128, 128]
    print('PASS v2 z-range sparse ROI')

    # 8) >2.5 mm crop rejection (128 * 0.02 mm = 2.56 mm)
    r = run(base + ['--out', tmp / 'out_bad', '--native-spacing-um', '20']
            + roi, expect=1)
    assert '2.5' in (r.stderr + r.stdout)
    print('PASS v2 >2.5mm rejection')

    # 9) --amp requires CUDA (rejected early on cpu)
    r = run(base + ['--out', tmp / 'out_amp', '--amp'] + roi, expect=1)
    assert 'amp requires a cuda device' in (r.stderr + r.stdout).lower()
    print('PASS v2 --amp cpu rejection')
    print('ALL_V2_TESTS_PASS')


if __name__ == '__main__':
    main()
