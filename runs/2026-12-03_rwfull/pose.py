"""Use the same Sapiens2 configuration and preprocessing as RW20000."""
import sys

import numpy as np
import torch
from safetensors.torch import load_file

from data import BACK

REPO = BACK / 'official_baseline/sapiens2'
BASE = BACK / 'pretrained_models/external_pose/sapiens2_1b_pose.safetensors'


class Pose:
    def __init__(self):
        sys.path[:0] = [str(BACK / '.runtime/sapiens_deps'), str(REPO)]
        from sapiens.engine.config import Config
        from sapiens.engine.datasets import Compose
        from sapiens.pose.datasets import parse_pose_metainfo
        from sapiens.pose.datasets.codecs.udp_heatmap import UDPHeatmap
        from sapiens.registry import MODELS

        config = Config.fromfile(REPO / 'sapiens/pose/configs/keypoints308/shutterstock_goliath_3po'
                                 / 'sapiens2_1b_keypoints308_shutterstock_goliath_3po-1024x768.py')
        self.test_transform = Compose(config.test_pipeline)
        self.training_transform = Compose(config.test_pipeline[:-1] + [
            dict(type='PoseGenerateTarget', encoder=config.codec), config.test_pipeline[-1]])
        self.processor = MODELS.build(config.data_preprocessor).cuda()
        self.codec = UDPHeatmap(**{k: v for k, v in config.codec.items() if k != 'type'})
        self.flip_test = config.val_cfg.get('flip_test', False)
        meta = parse_pose_metainfo(dict(from_file=str(REPO / 'sapiens/pose/configs/_base_/keypoints308.py')))
        self.flip_indices = meta['flip_indices']
        config.model['backbone'].pop('init_cfg', None)
        config.model['backbone']['frozen_stages'] = -1
        self.model = MODELS.build(config.model)
        self.load_weights()
        self.model.cuda()

    def load_weights(self, adapter=None):
        self.model.load_state_dict(load_file(str(BASE)), strict=True)
        if adapter is not None:
            state = load_file(str(adapter))
            required = {name for name, _ in self.model.named_parameters()}
            assert required <= state.keys()
            assert not self.model.load_state_dict(state, strict=False).unexpected_keys

    def prepare(self, image, keypoints=None, mask=None):
        height, width = image.shape[:2]
        sample = dict(img=image, bbox=np.array([[0, 0, width, height]], np.float32),
                      bbox_score=np.ones(1, np.float32))
        if keypoints is not None:
            sample.update(keypoints=keypoints[None], keypoints_visible=mask[None])
            return self.processor(self.training_transform(sample))
        return self.processor(self.test_transform(sample))

    @torch.inference_mode()
    def predict(self, image):
        d = self.prepare(image)
        inputs = d['inputs']
        with torch.autocast('cuda', dtype=torch.bfloat16):
            heatmaps = self.model(inputs)
            if self.flip_test:
                flipped = self.model(inputs.flip(-1)).flip(-1)[:, self.flip_indices]
                heatmaps = (heatmaps + flipped) / 2
        xy, _ = self.codec.decode(heatmaps.float().cpu().numpy()[0])
        meta = d['data_samples']['meta']
        size, scale, center = [np.asarray(meta[key].cpu() if torch.is_tensor(meta[key]) else meta[key])
                               for key in ('input_size', 'bbox_scale', 'bbox_center')]
        return (xy / size * scale + center - 0.5 * scale)[0]
