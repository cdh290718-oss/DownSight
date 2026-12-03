"""Official split and projected joints, with read-only training RGB access."""
import hashlib
import json
import sqlite3
import zipfile
from collections import Counter
from pathlib import Path

import cv2
import numpy as np

RUN = Path(__file__).resolve().parent
ROOT = RUN.parents[1]
BACK = ROOT.parent / 'EgoSMPLX'
CACHE = BACK / 'data/image_cache/egosmplx_training_safe_20260726'
TRAIN_ROOT = BACK / 'data/UnrealEgo_RW_Train'
TEST_ROOT = BACK / 'data/UnrealEgo_RW_Test'
CONFIG = json.loads((RUN / 'config.json').read_text())
INVENTORY = json.loads((RUN.parent / '2026-11-17_rw-a-scale-prep/evidence/inventory.json').read_text())
MAPPING = json.loads((RUN.parent / '2026-11-16_sapiens-unrealego-audit/evidence/audit.json').read_text())['joint_mapping']
JOINTS = [m for m in MAPPING if m['rw_index'] is not None]
NATIVE_IDS = np.array([m['sapiens308_id'] for m in JOINTS])
RW_IDS = np.array([m['rw_index'] for m in JOINTS])


def sha(path):
    digest = hashlib.sha256()
    with path.open('rb') as stream:
        for block in iter(lambda: stream.read(8 * 1024**2), b''):
            digest.update(block)
    return digest.hexdigest()


def write(path, value):
    temporary = path.with_suffix('.tmp')
    temporary.write_text(json.dumps(value, indent=2, allow_nan=False) + '\n')
    temporary.replace(path)


def official_splits():
    path = TRAIN_ROOT / 'official_splits/UnrealEgoData_rw.zip'
    assert sha(path) == INVENTORY['split_sha256']
    with zipfile.ZipFile(path) as archive:
        splits = {s: set(archive.read(f'UnrealEgoData_rw/{s}.txt').decode().splitlines())
                  for s in ('train', 'validation', 'test')}
    assert sum(map(len, splits.values())) == len(set.union(*splits.values()))
    return splits


class Records:
    def __init__(self, split):
        self.split = split
        path = (TRAIN_ROOT if split == 'train' else TEST_ROOT) / 'prepared/samples.npz'
        self.sha256 = sha(path)
        if split == 'train':
            assert self.sha256 == INVENTORY['samples_sha256']
        splits = official_splits()
        with np.load(path, allow_pickle=False) as source:
            sequences = source['source_sequence']
            keep = np.isin(sequences, list(splits[split]))
            if split == 'test':
                assert keep.all()
            else:
                assert set(sequences) == splits['train'] | splits['validation']
            self.sequences = sequences[keep].tolist()
            self.keys = source['image_path'][keep].tolist()
            self.frames = source['frame_index'][keep]
            self.sides = source['camera_side'][keep].tolist()
            self.xy = source['keypoints2d'][keep][:, RW_IDS, :2]
        assert np.isfinite(self.xy).all()
        assert len(self.keys) == len(set(self.keys)) == CONFIG[f'{split}_images']
        assert set(self.sequences) == splits[split]
        pairs = Counter(zip(self.sequences, self.frames))
        assert len(pairs) * 2 == len(self.keys) and set(pairs.values()) == {2}
        assert set(self.sides) == {'left', 'right'}
        assert len(set(zip(self.sequences, self.frames, self.sides))) == len(self.keys)
        self.subjects = [s.split('/')[2] for s in self.sequences]

    def summary(self):
        return dict(images=len(self.keys), pairs=len(self.keys) // 2,
                    sequences=len(set(self.sequences)), subject_images=dict(Counter(self.subjects)),
                    side_images=dict(Counter(self.sides)), label_source_sha256=self.sha256)

    def targets(self, i, width, height):
        joint_xy = self.xy[i]
        valid = ((joint_xy >= 0) & (joint_xy < [width, height])).all(axis=1)
        return joint_xy, valid


class TrainingRGB:
    def __init__(self, keys):
        manifest = CACHE / 'manifest.json'
        assert sha(manifest) == INVENTORY['cache_manifest_sha256'] and not (CACHE / '.building').exists()
        self.shards = json.loads(manifest.read_text())['shards']
        self.indices = [int(hashlib.md5(key.encode()).hexdigest(), 16) % len(self.shards)
                        for key in keys]
        self.keys = keys
        self.connections = {}

    def read(self, i):
        k = self.indices[i]
        if k not in self.connections:
            uri = (CACHE / self.shards[k]).as_uri()
            self.connections[k] = sqlite3.connect(uri + '?mode=ro&immutable=1', uri=True)
        hit = self.connections[k].execute('SELECT data FROM images WHERE key=?', (self.keys[i],)).fetchone()
        if hit is None:
            raise ValueError(f'Training image missing from cache at index {i}')
        raw = hit[0]
        image = cv2.imdecode(np.frombuffer(raw, np.uint8), cv2.IMREAD_COLOR)
        if image is None:
            raise ValueError(f'Training RGB decode failed at index {i}')
        return image, hashlib.sha256(raw).digest()
