"""Check the files pinned by the versioned v8h manifest."""
import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if __name__ == '__main__':
    manifest = json.loads((ROOT/'configs/golden_d.2d-v8h.json').read_text())
    assert manifest['method_id'] == 'golden-d-2d-v8h'
    for item in manifest['locked_files']:
        path = ROOT/item['path']
        if hashlib.sha256(path.read_bytes()).hexdigest() != item['sha256']:
            raise SystemExit(f"v8h file mismatch: {item['path']}")
    print(f"v8h verified {len(manifest['locked_files'])} pinned files.")
