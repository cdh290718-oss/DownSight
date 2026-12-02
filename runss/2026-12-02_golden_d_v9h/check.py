"""Verify the frozen parent and v9h implementation using the standard library."""
from pathlib import Path
import sys
import hashlib
import json

ROOT = Path(__file__).resolve().parents[2]
manifest = json.loads((ROOT/'configs/golden_d.2d-v9h.json').read_text())
parent = json.loads((ROOT/manifest['parent_manifest']).read_text())
if (manifest['method_id'],parent['method_id'])!=('golden-d-2d-v9h','golden-d-2d-v8h'):
    raise SystemExit('unexpected version')
files = parent['locked_files']+manifest['locked_files']
for item in files:
    if hashlib.sha256((ROOT/item['path']).read_bytes()).hexdigest()!=item['sha256']:
        raise SystemExit('SHA-256 mismatch: '+item['path'])
print(f"v9h verified {len(files)} parent and extension file pins")

# Optionally compare a fresh developer replay with the published byte-level reference.
if len(sys.argv)>1:
    replay = json.loads(Path(sys.argv[1]).read_text())
    expected = json.loads((ROOT/manifest['verification']).read_text())['frames'][replay['frame']]
    for k in ('status','v8h_choice','matched_hands','v8h_sha256','v9h_sha256','v8h_trials_sha256','body_input_sha256'):
        if replay[k]!=expected[k]:
            raise SystemExit('reference mismatch: '+k)
    for name in ('v8h','v9h'):
        artifact = Path(sys.argv[1]).parent/(name+'.npy')
        if hashlib.sha256(artifact.read_bytes()).hexdigest()!=replay[name+'_sha256']:
            raise SystemExit('pose artifact mismatch: '+name)
    print(replay['frame'],replay['status'],'verified')
