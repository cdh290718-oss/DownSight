"""Check one RW20000 318-channel training batch with physical visibility weights."""
import argparse
from pathlib import Path
import subprocess
import sys

import cv2
import numpy as np
import torch

from egosmplx_pipeline.io import read, sha, write


RUN = Path(__file__).resolve().parent
ROOT = RUN.parents[1]
SOURCE = ROOT / 'outputs/robomocap_10h_3s_20261208/images'
RW20000 = (ROOT / 'outputs/rw_a20000_training_20261117T152700444455Z'
           / 'results/adapter_01.safetensors')
OLD_CHANNELS, CHANNELS = 308, 318
HEAD_CHANNEL = 317
SEED = 2210
LR = .001


def flip_map(native, mapping):
    result = np.arange(CHANNELS)
    result[:OLD_CHANNELS] = native
    for item in mapping:
        channel, flip_channel = item['channel'], item['horizontal_flip_channel']
        if channel < OLD_CHANNELS:
            assert result[channel] == flip_channel
        result[channel] = flip_channel
    assert np.array_equal(result[result], np.arange(CHANNELS))
    assert result[314] == 314 and result[HEAD_CHANNEL] == HEAD_CHANNEL
    return result


def make_batch(out, pose, flip):
    receipt = read(out / 'label_verification.json')
    path = out / 'targets.npz'
    assert sha(path) == receipt['targets_sha256']
    batch, sizes, records = [], [], []
    with np.load(path, allow_pickle=False) as archive:
        points, masks, pairs = (archive[k] for k in ('xy', 'mask', 'pairs'))
    selected = int(np.argmax(masks.sum(axis=(1, 2))))
    for i, eye in enumerate(('left', 'right')):
        image_path = SOURCE / f'{pairs[selected]}_{eye}.png'
        assert sha(image_path) == receipt['source_image_sha256'][f'{pairs[selected]}_{eye}']
        image = cv2.imread(str(image_path))
        assert image is not None
        xy, mask = points[selected, i].copy(), masks[selected, i].copy()
        mirrored = eye == 'right'
        if mirrored:
            image = cv2.flip(image, 1)
            xy[:, 0] = (image.shape[1] - 1) - xy[:, 0]
            xy, mask = xy[flip], mask[flip]
        xy[~mask] = 0.
        payload = pose.prepare(image, xy, mask.astype(np.float32))
        raw = payload['data_samples']
        target = torch.as_tensor(raw['heatmaps'], device='cuda', dtype=torch.float32)
        weight = torch.as_tensor(raw['keypoint_weights'], device='cuda', dtype=torch.float32).reshape(CHANNELS)
        assert target.shape[0] == CHANNELS
        assert (weight[~torch.as_tensor(mask, device='cuda')] == 0).all()
        assert weight[HEAD_CHANNEL].item() == 0. and weight.sum().item() > 0.
        batch.append((payload['inputs'], target, weight))
        sizes.append(list(image.shape[:2]))
        records.append(dict(pair=str(pairs[selected]), eye=eye, flipped=mirrored, valid_channels=int(weight.sum())))
    inputs, targets, weights = zip(*batch)
    return torch.cat(inputs), torch.stack(targets), torch.stack(weights), records, sizes


def expand(layer):
    assert isinstance(layer, torch.nn.Conv2d) and layer.out_channels == OLD_CHANNELS
    result = torch.nn.Conv2d(layer.in_channels, CHANNELS, layer.kernel_size, layer.stride,
                             layer.padding, layer.dilation, layer.groups, layer.bias is not None,
                             layer.padding_mode, device=layer.weight.device, dtype=layer.weight.dtype)
    with torch.no_grad():
        result.weight[:OLD_CHANNELS].copy_(layer.weight)
        if layer.bias is not None:
            result.bias[:OLD_CHANNELS].copy_(layer.bias)
    assert torch.equal(result.weight[:OLD_CHANNELS], layer.weight)
    if layer.bias is not None:
        assert torch.equal(result.bias[:OLD_CHANNELS], layer.bias)
    return result


def main(out):
    assert torch.cuda.is_available()
    torch.manual_seed(SEED)
    torch.set_num_threads(2)
    cv2.setNumThreads(1)
    torch.cuda.reset_peak_memory_stats()
    sys.path.insert(0, str(ROOT / 'runs/2026-12-03_rwfull'))
    from pose import BASE, REPO, Pose

    checkpoint = read(RW20000.parent / 'best.json')
    expected = checkpoint['base_checkpoint_sha256']
    assert checkpoint['epoch'] == 1 and sha(BASE) == expected
    pose = Pose()
    pose.load_weights(RW20000)
    pose.model.eval().requires_grad_(False)
    mapping = read(out / 'joint_mapping.json')['mapping']
    flip = flip_map(pose.flip_indices, mapping)
    input_images, target, weight, records, sizes = make_batch(out, pose, flip)
    head = pose.model.decode_head
    old = head.conv_pose
    with torch.no_grad(), torch.autocast('cuda', dtype=torch.bfloat16):
        backbone_output = pose.model.backbone(input_images)[0]
        features = head.conv_layers(head.deconv_layers(backbone_output)).float()
    with torch.no_grad():
        before = old(features)
    new = expand(old)
    head.conv_pose = new
    head.out_channels = CHANNELS
    response = new(features)
    assert response.shape == target.shape
    initial_error = (before - response[:, :OLD_CHANNELS]).abs().max().item()
    torch.testing.assert_close(before, response[:, :OLD_CHANNELS], rtol=1e-6, atol=1e-6)
    with torch.no_grad():
        xy, confidence = pose.codec.decode(response[0].detach().cpu().numpy())
        assert xy.shape == (1, CHANNELS, 2) and confidence.shape == (1, CHANNELS)
        assert np.isfinite(xy).all() and np.isfinite(confidence).all()
    optimizer = torch.optim.SGD(new.parameters(), lr=LR)
    prior_weight = new.weight.detach().clone()
    loss = ((response - target).square() * weight[..., None, None]).sum() / (
        weight.sum() * response.shape[-1] * response.shape[-2])
    assert torch.isfinite(loss)
    loss.backward()
    valid = weight.sum(dim=0) > 0
    grad = new.weight.grad.flatten(1).abs().amax(dim=1)
    assert torch.isfinite(grad).all() and (grad[valid] > 0.).all() and (grad[~valid] == 0.).all()
    optimizer.step()
    assert torch.equal(new.weight[~valid], prior_weight[~valid])
    assert (new.weight[valid] - prior_weight[valid]).flatten(1).abs().amax(dim=1).gt(0.).all()
    payload = dict(
        exit_status=0, script_sha256=sha(Path(__file__)), baseline_load_loss_free=True,
        source_checkpoint_sha256=expected, rw20000_adapter_sha256=sha(RW20000),
        sapiens_code_head=subprocess.check_output(['git', '-C', str(REPO), 'rev-parse', 'HEAD'], text=True).strip(),
        batch=records, image_sizes=sizes, original_response_shape=list(before.shape),
        response_shape=list(response.shape), decode_xy_shape=list(xy.shape), decode_scores_shape=list(confidence.shape),
        old_channel_initial_max_abs_difference=float(initial_error), loss=float(loss.item()),
        head_only_optimizer='SGD', head_only_optimizer_steps=1, learning_rate=LR, seed=SEED,
        nonzero_weight_channels=valid.nonzero().ravel().tolist(), all_masked_weight_grad_zero=True,
        head_317_weight_in_batch=weight[:, HEAD_CHANNEL].tolist(),
        head_317_gradient_max=float(grad[HEAD_CHANNEL].item()),
        weight_by_channel=weight.sum(dim=0).tolist(), gradient_max_by_channel=grad.tolist(),
        flip_permutation=flip.tolist(), cuda_peak_allocated_bytes=torch.cuda.max_memory_allocated(),
        torch_version=torch.__version__)
    write(out / 'smoke_verification.json', payload)
    print(f'RW20000 expansion {list(response.shape)} verified. Smoke loss {loss.item():.6f}.', flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('out', type=Path)
    args = parser.parse_args()
    args.out.relative_to(ROOT / 'outputs')
    main(args.out)
