#!/usr/bin/env python3
"""Self-contained CPU mock tests for packaged candidate_infer.py."""
import json, shutil, subprocess, sys, tempfile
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

def main():
    tmp = Path(tempfile.mkdtemp(prefix='cand_pkg_test_'))
    try:
        fix = write_synth(tmp / 'fixture')
        dummy_w = tmp / 'dummy_weights.bin'; dummy_w.write_bytes(b'candidate-mock-weights')
        base = ['--zarr', fix, '--native-spacing-um', '9.6', '--forward', 'mock',
                '--device', 'cpu', '--config', PKG / 'deploy_model_config.json',
                '--weights', dummy_w, '--lru-tiles', 8]
        out = tmp / 'out'
        run(base + ['--out', out, '--origin', 0, 0, 0, '--shape', 80, 128, 128,
                    '--output-manifest', tmp / 'manifest.json'])
        m = json.loads((tmp / 'manifest.json').read_text())
        assert m['verify']['complete'] and m['verify']['missing_blocks'] == 0
        assert m['verify']['output_shape'] == [192, 128, 128]
        assert m['runtime']['blocks_written'] == 48 and m['runtime']['tiles_forwarded'] > 1
        assert m['params']['crop_max_extent_mm'] <= 2.5
        z = json.loads((out / 'code.zarr' / '0' / '.zarray').read_text())
        assert z['shape'] == [192, 128, 128] and z['chunks'] == [32, 32, 32] and z['dtype'] == '|u1'
        print('PASS mock streaming run', m['runtime'])
        run(base + ['--out', out, '--origin', 0, 0, 0, '--shape', 80, 128, 128, '--resume'])
        print('PASS resume complete')
        arrdir = out / 'code.zarr' / '0'
        chunks = sorted(p for p in arrdir.rglob('*') if p.is_file() and not p.name.startswith('.'))
        raw = chunks[0].read_bytes(); chunks[0].write_bytes(bytes([(raw[0] + 1) % 256]) + raw[1:])
        p = run(base + ['--out', out, '--origin', 0, 0, 0, '--shape', 80, 128, 128, '--resume'], expect=1)
        run(base + ['--out', out, '--origin', 0, 0, 0, '--shape', 80, 128, 128, '--resume', '--repair'])
        assert chunks[0].read_bytes() == raw
        print('PASS corrupt chunk detected + repair restored bytes')
        chunks[0].unlink()
        run(base + ['--out', out, '--origin', 0, 0, 0, '--shape', 80, 128, 128, '--resume'], expect=1)
        run(base + ['--out', out, '--origin', 0, 0, 0, '--shape', 80, 128, 128, '--resume', '--repair'])
        p = run(base + ['--out', out, '--origin', 0, 0, 0, '--shape', 80, 128, 128,
                        '--native-spacing-um', '9.362', '--resume'], expect=1)
        assert 'parameter mismatch' in (p.stderr + p.stdout).lower()
        print('PASS missing chunk + parameter mismatch')
        out2 = tmp / 'out_zrange'
        run(base + ['--out', out2, '--z-range', 0, 80, '--lru-tiles', 16])
        meta = json.loads((out2 / '.stream-meta').read_text())
        assert meta['complete'] and meta['params']['roi_shape'] == [80, 128, 128]
        assert meta['block_box'] == [[0, 96], [0, 128], [0, 128]]
        print('PASS z-range sparse ROI')
        p = run(base + ['--out', tmp / 'bad', '--origin', 0, 0, 0, '--shape', 80, 128, 128,
                        '--native-spacing-um', '20'], expect=1)
        assert '2.5 mm' in (p.stderr + p.stdout)
        print('PASS >2.5mm crop rejection')
        print('ALL PASS')
    finally:
        shutil.rmtree(tmp, ignore_errors=True)

if __name__ == '__main__':
    main()
