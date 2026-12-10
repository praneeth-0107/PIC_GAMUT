"""Audit pair integrity, dimensions, ICC profiles, modes and TIFF bit depth."""
import argparse, json, sys
from pathlib import Path
from PIL import Image
from data.dataset import _profile_name

def main():
    ap=argparse.ArgumentParser(); ap.add_argument('--root',default='dataset_split'); ap.add_argument('--limit',type=int,default=None); ap.add_argument('--output',default='outputs/dataset_audit.json'); a=ap.parse_args()
    root=Path(a.root); report={'root':str(root.resolve()),'splits':{},'errors':[]}; split_names={}
    for split in ('train','val','test'):
        idir=root/split/'input'; tdir=root/split/'target'
        ins={p.stem:p for p in idir.glob('*') if p.is_file()}; tgts={p.stem:p for p in tdir.glob('*') if p.is_file()}
        result={'input_count':len(ins),'target_count':len(tgts),'pairs':0,'profiles':{},'input_modes':{},'target_modes':{},'target_bit_depths':{},'dimension_mismatches':[],'bad_files':[]}
        report['splits'][split]=result
        for k in sorted(ins.keys()-tgts.keys()): report['errors'].append(f'{split}/{k}: missing target')
        for k in sorted(tgts.keys()-ins.keys()): report['errors'].append(f'{split}/{k}: missing input')
        paired=sorted(ins.keys()&tgts.keys())
        split_names[split]=set(paired)
        if a.limit: paired=paired[:a.limit]
        for k in paired:
            try:
                with Image.open(ins[k]) as im:
                    im.verify()
                with Image.open(tgts[k]) as im:
                    im.verify()
                with Image.open(ins[k]) as src, Image.open(tgts[k]) as target:
                    result['pairs']+=1
                    if src.size != target.size: result['dimension_mismatches'].append({'name':k,'input':src.size,'target':target.size})
                    for label,img in (('input',src),('target',target)):
                        result[label+'_modes'][img.mode]=result[label+'_modes'].get(img.mode,0)+1
                        profile=_profile_name(img.info.get('icc_profile')); result['profiles'][str(profile)]=result['profiles'].get(str(profile),0)+1
                    bits=target.tag_v2.get(258) if hasattr(target,'tag_v2') else None
                    result['target_bit_depths'][str(bits)]=result['target_bit_depths'].get(str(bits),0)+1
            except Exception as e: result['bad_files'].append({'name':k,'error':str(e)})
        for mismatch in result['dimension_mismatches']: report['errors'].append(f'{split}/{mismatch["name"]}: dimension mismatch')
        for bad in result['bad_files']: report['errors'].append(f'{split}/{bad["name"]}: {bad["error"]}')
    for left,right in (('train','val'),('train','test'),('val','test')):
        overlap=sorted(split_names.get(left,set()) & split_names.get(right,set()))
        if overlap: report['errors'].append(f'image leakage between {left} and {right}: {overlap}')
    out=Path(a.output); out.parent.mkdir(parents=True,exist_ok=True); out.write_text(json.dumps(report,indent=2),encoding='utf-8')
    print(json.dumps(report,indent=2)); return 1 if report['errors'] else 0
if __name__=='__main__': sys.exit(main())
