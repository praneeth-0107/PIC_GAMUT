"""Map one or more sRGB images to Adobe RGB using a saved checkpoint.

Command line:  python inference.py photo.jpg --checkpoint outputs/best.pt
The functions load_model, read_srgb and map_image are also used by app.py.
"""
import argparse
from io import BytesIO
from pathlib import Path

import numpy as np
import torch
from PIL import Image, ImageCms

from models.display_model import DisplayModel, apply_fields
from models.network import DIRECT_ARCHS, build_net


def load_model(checkpoint='outputs/best.pt', device='auto', width=32):
    """Load the network, display model and Adobe RGB ICC profile from a checkpoint."""
    device = torch.device('cuda' if device == 'auto' and torch.cuda.is_available()
                          else ('cpu' if device == 'auto' else device))
    state = torch.load(checkpoint, map_location=device, weights_only=False)
    cfg = state.get('config', {})
    modelcfg = cfg.get('model', {})
    arch = state.get('architecture', 'pic')
    net = build_net(arch, modelcfg, width).to(device)
    net.load_state_dict(state['model'])
    net.eval()
    display = DisplayModel(modelcfg.get('target_matrix'),
                           bisection_steps=modelcfg.get('boundary_bisection_steps', 12)).to(device)
    data_root = Path(cfg.get('data', {}).get('root', 'dataset_split'))
    profile_path = next((data_root / 'train' / 'target').glob('*.tif'), None)
    icc = None
    if profile_path:
        with Image.open(profile_path) as ref:
            icc = ref.info.get('icc_profile')
    return {'net': net, 'display': display, 'arch': arch, 'device': device, 'icc': icc}


def read_srgb(im, name='image'):
    """Return an image as float32 sRGB in [0, 1], converting any embedded ICC profile to sRGB."""
    icc_in = im.info.get('icc_profile')
    rgb = im.convert('RGB')
    if icc_in:
        try:
            rgb = ImageCms.profileToProfile(rgb, ImageCms.ImageCmsProfile(BytesIO(icc_in)),
                                            ImageCms.createProfile('sRGB'), outputMode='RGB')
        except Exception as e:
            raise ValueError(f'{name}: unable to convert embedded ICC profile to sRGB: {e}') from e
    else:
        print(f'warning: {name} has no ICC profile; assuming sRGB')
    return np.asarray(rgb, dtype=np.float32) / 255


def map_image(model, x, tile=512, overlap=64, progress=None):
    """Map an sRGB float image (H, W, 3) to 8-bit Adobe RGB values, tile by tile."""
    if tile <= 0 or overlap < 0 or overlap * 2 >= tile:
        raise ValueError('tile-size must be positive and overlap must be less than half the tile size')
    net, display, arch, device = model['net'], model['display'], model['arch'], model['device']
    height, width = x.shape[:2]
    out = np.empty((height, width, 3), dtype=np.uint8)
    tiles = [(y0, x0) for y0 in range(0, height, tile) for x0 in range(0, width, tile)]
    with torch.no_grad():
        for i, (y0, x0) in enumerate(tiles):
            y1 = min(y0 + tile, height); iy0 = max(0, y0 - overlap); iy1 = min(height, y1 + overlap)
            x1 = min(x0 + tile, width); ix0 = max(0, x0 - overlap); ix1 = min(width, x1 + overlap)
            patch = torch.from_numpy(x[iy0:iy1, ix0:ix1].transpose(2, 0, 1).copy()).unsqueeze(0).to(device)
            if arch in DIRECT_ARCHS:
                result = net(patch)
            else:
                fields = net(patch)
                result, _ = apply_fields(display, patch, fields)
            crop = result[0, :, y0 - iy0:y1 - iy0, x0 - ix0:x1 - ix0].clamp(0, 1).cpu().permute(1, 2, 0).numpy()
            out[y0:y1, x0:x1] = (crop * 255 + 0.5).astype(np.uint8)
            if progress:
                progress((i + 1) / len(tiles))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('input', nargs='+')
    ap.add_argument('--checkpoint', default='outputs/best.pt')
    ap.add_argument('--output-dir', default='outputs/inference')
    ap.add_argument('--width', type=int, default=32)
    ap.add_argument('--device', default='auto')
    ap.add_argument('--tile-size', type=int, default=512)
    ap.add_argument('--overlap', type=int, default=64)
    a = ap.parse_args()
    model = load_model(a.checkpoint, a.device, a.width)
    out = Path(a.output_dir)
    out.mkdir(parents=True, exist_ok=True)
    for path in a.input:
        p = Path(path)
        with Image.open(p) as im:
            x = read_srgb(im, str(p))
        rgb = map_image(model, x, a.tile_size, a.overlap)
        dest = out / (p.stem + '_AdobeRGB.png')
        Image.fromarray(rgb).save(dest, icc_profile=model['icc'])
        if model['icc'] is None:
            print('warning: target ICC profile unavailable; output PNG has untagged Adobe RGB values')
        print(dest)


if __name__ == '__main__':
    main()
