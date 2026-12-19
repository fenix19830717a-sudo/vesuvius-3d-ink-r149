#!/usr/bin/env python3
"""Fetch the public PHercParis4 w00 ink labels and supervision mask used to train the R149 stage candidate.

Public source (Vesuvius Challenge open data, S3):
  https://vesuvius-challenge-open-data.s3.amazonaws.com/PHercParis4/segments/20231016151002/ink-labels/2.4um-volume-20260411134726/20260918/
Objects: inklabels.zarr/{0..5}/c/0/0 + zarr.json, supervision.zarr/{0..5}/c/0/0 + zarr.json (26 objects, 718,700 bytes total, ~702 KiB).
Local backups in the original workspace matched all 12 chunk hashes and all zarr.json hashes byte-for-byte.

Usage:
  python3 fetch_public_training_data.py --out /path/to/paris4_labels [--proxy http://127.0.0.1:7890]
Output layout:
  <out>/inklabels.zarr/...   (public "inklabels.zarr")
  <out>/supervision.zarr/... (public "supervision.zarr")
No redistribution is asserted here; the files are fetched directly from the challenge public bucket and verified by SHA256.
"""
import argparse, hashlib, json, pathlib, sys, urllib.request

BASE = ("https://vesuvius-challenge-open-data.s3.amazonaws.com/PHercParis4/segments/"
        "20231016151002/ink-labels/2.4um-volume-20260411134726/20260918/")
HASHES = {
    "inklabels/0/c/0/0": "2494e3e73a69e8a8c3030c2d457634460a9424987c150aa8da13489f24ff9c2b",
    "inklabels/0/zarr.json": "95b5f1ce6aefee4971a9ed64104d6285c1ff2ca23a8c781a997848bcf2f77de0",
    "inklabels/1/c/0/0": "fd40f757756e250012cd119ec7d7013c88915d1f5e73db51823186c54379e072",
    "inklabels/1/zarr.json": "91170aa344a239f7dbbae9735d9e32e0186bd4247d2d511b4a5704154748507d",
    "inklabels/2/c/0/0": "6a9a3afdb86a854e489ce16be7432a94a6471ab9a79522b7482329148dd0733c",
    "inklabels/2/zarr.json": "dce79d5f624ad96e7f58a74626dea7e589b9fe8f692daaacf452553b2da3736e",
    "inklabels/3/c/0/0": "e46bec95ea025cb7977076e34f2bfa93f0abf78b1c90b56474f445be8bd3b28b",
    "inklabels/3/zarr.json": "c0bfb27643f7128b893e408c79680c537e95aff868442ad2aaf9d0c20231ccf6",
    "inklabels/4/c/0/0": "945e59ce4a0eb2a1fe30266735ac66f4ac8cbafab87a7b5d93fb5d05b466a27a",
    "inklabels/4/zarr.json": "184e761b5efd733b3dac3934dfb08a8d1cf1b9e4143c216fd4d979d622b244c9",
    "inklabels/5/c/0/0": "29e83490f7625c47a53e0ddd517bae91fe2c608168137e0041a6e8ae5c9a88c4",
    "inklabels/5/zarr.json": "888ad473d8536e34b2ab3ce8ceb72ff6d89a42c26a576dcab8fb2749fe62aedf",
    "inklabels/zarr.json": "20ff63ce86196fd2ff0aa9f5440c076589ee3a4cea3462232a4dd708032575cf",
    "supervision/0/c/0/0": "681ad040f76cba740c76c33147a24587bb9dc06e25c59504e027c39aa16b6df3",
    "supervision/0/zarr.json": "95b5f1ce6aefee4971a9ed64104d6285c1ff2ca23a8c781a997848bcf2f77de0",
    "supervision/1/c/0/0": "c1b4d4a4426bb688434e20152e2f80ae2302df35e41f22da97347668373e0baa",
    "supervision/1/zarr.json": "91170aa344a239f7dbbae9735d9e32e0186bd4247d2d511b4a5704154748507d",
    "supervision/2/c/0/0": "13e29c977a41c187a60dcbbd93ae7e1191bbdb1e0292da679a2fe51f6cdddbe8",
    "supervision/2/zarr.json": "dce79d5f624ad96e7f58a74626dea7e589b9fe8f692daaacf452553b2da3736e",
    "supervision/3/c/0/0": "1fe86fa9f8dc64600342d3a0c0933787a0f3846873a3add0c38c098f4d7e0e11",
    "supervision/3/zarr.json": "c0bfb27643f7128b893e408c79680c537e95aff868442ad2aaf9d0c20231ccf6",
    "supervision/4/c/0/0": "5821342b48026cdadabea3dd2f58eedf5fae90c893885faaa5717359310e5b4e",
    "supervision/4/zarr.json": "184e761b5efd733b3dac3934dfb08a8d1cf1b9e4143c216fd4d979d622b244c9",
    "supervision/5/c/0/0": "b390a59c70eaed5a490eeb8147680dbdfad5dfc9eba7390dd1e42a835803f500",
    "supervision/5/zarr.json": "888ad473d8536e34b2ab3ce8ceb72ff6d89a42c26a576dcab8fb2749fe62aedf",
    "supervision/zarr.json": "47394875d9c8568933b8a934bd835d48b8e9abd50a50d1184c33b19437f64de3"
}
CT_LEVEL2 = ("https://vesuvius-challenge-open-data.s3.amazonaws.com/PHercParis4/volumes/"
             "20260411134726-2.400um-0.2m-78keV-masked.zarr/2/")
MESH = ("https://vesuvius-challenge-open-data.s3.amazonaws.com/PHercParis4/segments/"
        "20231016151002/mesh/20231016151002-on-20260411134726-2.4um.tifxyz/")

def remote_path(rel: str) -> str:
    # rel is "inklabels/..." or "supervision/..."
    z, rest = rel.split("/", 1)
    return z + ".zarr/" + rest

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--proxy", default=None, help="optional HTTP/S proxy URL for downloads")
    ap.add_argument("--print-only", action="store_true", help="print URLs/hashes without downloading")
    args = ap.parse_args()
    if args.proxy:
        opener = urllib.request.build_opener(urllib.request.ProxyHandler({"http": args.proxy, "https": args.proxy}))
    else:
        opener = urllib.request.build_opener()
    out = pathlib.Path(args.out)
    total = 0
    for rel, expected in sorted(HASHES.items()):
        rp = remote_path(rel)
        url = BASE + rp
        dst = out / rp
        if args.print_only:
            print(expected, url, dst); continue
        dst.parent.mkdir(parents=True, exist_ok=True)
        if dst.exists():
            data = dst.read_bytes()
        else:
            with opener.open(url, timeout=60) as r:
                data = r.read()
        got = hashlib.sha256(data).hexdigest()
        if got != expected:
            print(f"HASH MISMATCH {rel}: got {got}, expected {expected}", file=sys.stderr)
            return 2
        dst.write_bytes(data)
        total += len(data)
    if not args.print_only:
        print(json.dumps({"status": "OK", "out": str(out), "files": len(HASHES), "bytes": total}))
    print("CT level2 metadata:", CT_LEVEL2 + ".zarray", "(shape [18946,8174,8174], chunks 128^3, uint8, no compressor)")
    print("Mesh:", MESH)
    print("Download full CT level2 separately with the challenge open-data bucket; it is large and not fetched here.")
    return 0

if __name__ == "__main__":
    raise SystemExit(main())
