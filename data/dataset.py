"""Lazy paired loader. Source pixels remain sRGB; target pixels remain Adobe RGB."""
from pathlib import Path
import io
import random
import numpy as np
import torch
from torch.utils.data import Dataset
from PIL import Image, ImageCms


def _profile_name(blob):
    if not blob: return None
    try: return ImageCms.getProfileDescription(ImageCms.ImageCmsProfile(io.BytesIO(blob))).strip()
    except Exception: return None


def _read_rgb(path, expected_profile, target=False):
    with Image.open(path) as im:
        profile = im.info.get('icc_profile')
        name = _profile_name(profile)
        if expected_profile and name != expected_profile:
            raise ValueError(f'{path}: expected ICC profile {expected_profile!r}, found {name!r}')
        if target and getattr(im, 'n_frames', 1) == 1:
            try:
                import tifffile
                arr = tifffile.imread(path)
                if arr.ndim == 3 and arr.shape[0] in (3,4) and arr.shape[-1] not in (3,4):
                    arr = np.moveaxis(arr, 0, -1)
                if arr.ndim == 2: arr = np.repeat(arr[..., None], 3, axis=2)
                arr = arr[..., :3]
                scale = float(np.iinfo(arr.dtype).max) if np.issubdtype(arr.dtype, np.integer) else 1.0
                return np.asarray(arr, dtype=np.float32) / scale, im.size
            except ImportError:
                pass
        arr = np.asarray(im.convert('RGB'), dtype=np.float32) / 255.0
        return arr, im.size


class PairedGamutDataset(Dataset):
    def __init__(self, root='dataset_split', split='train', crop_size=256,
                 resize=None, subset=None, input_profile='sRGB IEC61966-2.1',
                 target_profile='Adobe RGB (1998)', seed=17):
        self.root=Path(root); self.split=split; self.crop_size=crop_size; self.resize=resize
        self.input_profile=input_profile; self.target_profile=target_profile; self.seed=seed
        input_dir=self.root/split/'input'; target_dir=self.root/split/'target'
        inputs={p.stem:p for p in input_dir.iterdir() if p.is_file()}
        targets={p.stem:p for p in target_dir.iterdir() if p.is_file()}
        missing_targets=sorted(inputs.keys()-targets.keys()); missing_inputs=sorted(targets.keys()-inputs.keys())
        if missing_targets or missing_inputs:
            raise ValueError(f'{split}: unpaired images; missing targets={missing_targets}, missing inputs={missing_inputs}')
        self.pairs=[(inputs[k],targets[k]) for k in sorted(inputs)]
        if subset: self.pairs=self.pairs[:int(subset)]
        if not self.pairs: raise ValueError(f'No paired files found in {input_dir} and {target_dir}')

    def __len__(self): return len(self.pairs)

    def __getitem__(self,index):
        src_path,tgt_path=self.pairs[index]
        src,src_size=_read_rgb(src_path,self.input_profile,False)
        tgt,tgt_size=_read_rgb(tgt_path,self.target_profile,True)
        if src_size != tgt_size or src.shape[:2] != tgt.shape[:2]:
            raise ValueError(f'Pair dimensions differ: {src_path} {src_size}, {tgt_path} {tgt_size}')
        h,w=src.shape[:2]
        if self.resize:
            import torch.nn.functional as F
            nh,nw=(self.resize,self.resize) if isinstance(self.resize,int) else self.resize
            src=F.interpolate(torch.from_numpy(src.transpose(2,0,1)).unsqueeze(0),size=(nh,nw),mode='bicubic',align_corners=False,antialias=True)[0].permute(1,2,0).numpy()
            tgt=F.interpolate(torch.from_numpy(tgt.transpose(2,0,1)).unsqueeze(0),size=(nh,nw),mode='bicubic',align_corners=False,antialias=True)[0].permute(1,2,0).numpy()
            h,w=nh,nw
        if self.crop_size and h >= self.crop_size and w >= self.crop_size:
            if self.split=='train':
                top=random.randrange(h-self.crop_size+1); left=random.randrange(w-self.crop_size+1)
            else:
                top=(h-self.crop_size)//2; left=(w-self.crop_size)//2
            src=src[top:top+self.crop_size,left:left+self.crop_size]
            tgt=tgt[top:top+self.crop_size,left:left+self.crop_size]
        src=torch.from_numpy(np.ascontiguousarray(src.transpose(2,0,1))).float()
        tgt=torch.from_numpy(np.ascontiguousarray(tgt.transpose(2,0,1))).float()
        return {'input':src,'target':tgt,'name':src_path.stem}
