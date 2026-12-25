#!/usr/bin/env python3
"""Reconstruct candidate_model_model_only.pt from base64 parts and verify SHA256.

Parts live in weights/parts/; this script also accepts them flattened next to it.
"""
import base64, hashlib, json, sys
from pathlib import Path
here=Path(__file__).resolve().parent
man=json.loads((here/'manifest.json').read_text())
out=Path(sys.argv[1]) if len(sys.argv)>1 else here/'candidate_model_model_only.pt'
buf=bytearray()
for part in man['parts']:
 p=here/'parts'/part['name']
 if not p.exists():
  p=here/part['name']
 raw=p.read_text().encode()
 assert len(raw)==part['b64_bytes'] and hashlib.sha256(raw).hexdigest()==part['b64_sha256'], part['name']
 dec=base64.b64decode(raw,validate=True)
 assert len(dec)==part['binary_bytes'], part['name']
 buf.extend(dec)
assert hashlib.sha256(buf).hexdigest()==man['model_only_sha256']
out.write_bytes(buf)
print('wrote',out,len(buf),'sha256',hashlib.sha256(buf).hexdigest())
