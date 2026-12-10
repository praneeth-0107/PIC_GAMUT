"""Export full-resolution test inputs, targets, and predictions for review."""
from pathlib import Path
import shutil
import json
import os
import numpy as np
import torch
import yaml
from PIL import Image

from data.dataset import _profile_name
from models.network import PICGamutNet, DirectRGBNet
from models.display_model import DisplayModel


def predict_tiled(image,net,display,device,tile_size=512,context=64):
    """Run native-resolution inference with overlapping context around each tile."""
    _,_,height,width=image.shape
    core=tile_size-2*context
    result=image.new_empty((1,3,height,width))
    y_starts=list(range(0,height,core)); x_starts=list(range(0,width,core))
    total=len(y_starts)*len(x_starts); completed=0
    for top in y_starts:
        bottom=min(top+core,height)
        for left in x_starts:
            right=min(left+core,width)
            y0=max(0,top-context); y1=min(height,bottom+context)
            x0=max(0,left-context); x1=min(width,right+context)
            tile=image[:,:,y0:y1,x0:x1].to(device)
            if isinstance(net,DirectRGBNet):
                mapped=net(tile)
            else:
                fields=net(tile)
                mapped,_=display(tile,fields['eotf'],fields['curvature'])
            result[:,:,top:bottom,left:right]=mapped[:,:,top-y0:bottom-y0,left-x0:right-x0].to(result.device)
            completed+=1
            if completed%20==0 or completed==total:
                print(f'    tiles {completed}/{total}',flush=True)
    return result


def main():
    cfg=yaml.safe_load(Path('config.yaml').read_text(encoding='utf-8'))
    checkpoint=Path('outputs/best.pt')
    output=Path('outputs/comparison')
    device=torch.device('cuda' if cfg['train']['device']=='auto' and torch.cuda.is_available()
                        else ('cpu' if cfg['train']['device']=='auto' else cfg['train']['device']))
    test_dir=Path(cfg['data']['root'])/'test'
    input_dir=test_dir/'input'; target_dir=test_dir/'target'
    inputs={p.stem:p for p in input_dir.iterdir() if p.is_file()}
    targets={p.stem:p for p in target_dir.iterdir() if p.is_file()}
    if inputs.keys()!=targets.keys():
        raise ValueError(f'Test input/target files do not pair: inputs_only={sorted(inputs.keys()-targets.keys())}, targets_only={sorted(targets.keys()-inputs.keys())}')
    pairs=[(name,inputs[name],targets[name]) for name in sorted(inputs)]
    state=torch.load(checkpoint,map_location=device,weights_only=False)
    architecture=state.get('architecture','pic')
    net=(DirectRGBNet(cfg['model']['width']) if architecture=='direct' else
        PICGamutNet(cfg['model']['width'],cfg['model']['curvature_max'],
        tuple(cfg['model']['eotf_exponent_range']))).to(device)
    net.load_state_dict(state['model']); net.eval()
    display=DisplayModel(cfg['model'].get('target_matrix'),
        bisection_steps=cfg['model']['boundary_bisection_steps']).to(device)
    for folder in ('input','target','generated'):
        path=output/folder
        path.mkdir(parents=True,exist_ok=True)
    manifest_path=output/'generation_manifest.json'
    if manifest_path.is_file():
        try: manifest=json.loads(manifest_path.read_text(encoding='utf-8'))
        except (OSError,json.JSONDecodeError): manifest={}
    else: manifest={}
    if manifest.get('inference')!='native_resolution_tiled': manifest={'inference':'native_resolution_tiled','completed':{}}
    for i,(stem,input_path,target_path) in enumerate(pairs,1):
        with Image.open(input_path) as im:
            profile=im.info.get('icc_profile')
            if cfg['data'].get('input_profile') and _profile_name(profile)!=cfg['data']['input_profile']:
                raise ValueError(f'{input_path}: unexpected input ICC profile {_profile_name(profile)!r}')
            source=np.asarray(im.convert('RGB'),dtype=np.float32)/255.0
        with Image.open(target_path) as im:
            target_profile=im.info.get('icc_profile')
            if cfg['data'].get('target_profile') and _profile_name(target_profile)!=cfg['data']['target_profile']:
                raise ValueError(f'{target_path}: unexpected target ICC profile {_profile_name(target_profile)!r}')
            target_size=im.size
        if (source.shape[1],source.shape[0])!=target_size:
            raise ValueError(f'{stem}: input/target dimensions differ')
        input_copy=output/'input'/input_path.name; target_copy=output/'target'/target_path.name
        if not input_copy.exists() or input_copy.stat().st_size!=input_path.stat().st_size: shutil.copy2(input_path,input_copy)
        if not target_copy.exists() or target_copy.stat().st_size!=target_path.stat().st_size: shutil.copy2(target_path,target_copy)
        generated_path=output/'generated'/f'{stem}.png'
        expected_size=[source.shape[1],source.shape[0]]
        if manifest.get('completed',{}).get(stem)==expected_size and generated_path.is_file():
            print(f'[{i}/{len(pairs)}] already generated {stem}',flush=True)
            continue
        x=torch.from_numpy(np.ascontiguousarray(source.transpose(2,0,1))).unsqueeze(0)
        with torch.no_grad():
            prediction=predict_tiled(x,net,display,device)
        pixels=(prediction[0].detach().cpu().clamp(0,1).permute(1,2,0).numpy()*255.0+0.5).astype(np.uint8)
        generated=Image.fromarray(pixels,mode='RGB')
        temp_path=generated_path.with_name(generated_path.stem+'.tmp.png')
        generated.save(temp_path,format='PNG',icc_profile=target_profile)
        os.replace(temp_path,generated_path)
        manifest.setdefault('completed',{})[stem]=expected_size
        manifest_tmp=manifest_path.with_suffix('.tmp')
        manifest_tmp.write_text(json.dumps(manifest,indent=2),encoding='utf-8')
        os.replace(manifest_tmp,manifest_path)
        print(f'[{i}/{len(pairs)}] exported {stem} ({source.shape[1]}x{source.shape[0]})',flush=True)
    print(f'Exported {len(pairs)} native-resolution test image triplets to {output.resolve()}')


if __name__=='__main__':
    main()
