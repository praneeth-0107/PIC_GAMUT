"""Held-out test metrics and comparisons for PIC-Gamut and its baselines."""
import argparse, json, time
from pathlib import Path
import numpy as np
import torch, yaml
from torch.utils.data import DataLoader
from data.dataset import PairedGamutDataset
from models.network import build_net
from models.display_model import DisplayModel, apply_fields
PIC_ARCHS = ("pic", "pic_v2")
from utils.color_utils import adobe_to_linear, linear_adobe_to_xyz, xyz_to_oklab, delta_e_2000
from losses import xyz_to_lab
from utils.visualization import save_comparison


def metrics(pred,target):
    p=pred.clamp(0,1); t=target.clamp(0,1); p_lin=adobe_to_linear(p); t_lin=adobe_to_linear(t)
    mse=(p-t).square().mean().item(); psnr=99.0 if mse==0 else -10*np.log10(mse)
    mu_p=p.mean((2,3),keepdim=True); mu_t=t.mean((2,3),keepdim=True)
    var_p=((p-mu_p)**2).mean((2,3),keepdim=True); var_t=((t-mu_t)**2).mean((2,3),keepdim=True)
    cov=((p-mu_p)*(t-mu_t)).mean((2,3),keepdim=True)
    ssim=(((2*mu_p*mu_t+0.01**2)*(2*cov+0.03**2))/((mu_p**2+mu_t**2+0.01**2)*(var_p+var_t+0.03**2))).mean().item()
    xyzp=linear_adobe_to_xyz(p_lin); xyzt=linear_adobe_to_xyz(t_lin)
    de_map=delta_e_2000(xyz_to_lab(xyzp),xyz_to_lab(xyzt))[:,0]; de=de_map.mean().item()
    okp=xyz_to_oklab(xyzp); okt=xyz_to_oklab(xyzt)
    hp=torch.atan2(okp[:,2],okp[:,1]); ht=torch.atan2(okt[:,2],okt[:,1])
    dh=torch.atan2(torch.sin(hp-ht),torch.cos(hp-ht)).abs().mean().item()*180/np.pi
    cp=torch.sqrt(okp[:,1]**2+okp[:,2]**2); ct=torch.sqrt(okt[:,1]**2+okt[:,2]**2)
    clipping=((p_lin<=1e-5)|(p_lin>=1-1e-5)).any(1).float().mean().item()
    headroom=torch.minimum(t_lin,1-t_lin).amin(1)
    strata={}
    for key,mask in (('interior',headroom>0.12),('intermediate',(headroom>=0.03)&(headroom<=0.12)),('near_boundary',headroom<0.03)):
        strata[key]=float(de_map[mask].mean()) if mask.any() else None
    return {'delta_e00':de,'psnr':float(psnr),'ssim_global':ssim,'hue_error_degrees':dh,
        'chroma_expansion_ratio':float((cp.mean()/(ct.mean()+1e-8)).item()),'gamut_clipping_rate':clipping,
        'physical_validity_rate':float(((p_lin>=0)&(p_lin<=1)).all(1).float().mean().item()),
        'boundary_delta_e00':strata}


def evaluate_checkpoint(cfg,checkpoint,output,max_images=None,split='test'):
    device=torch.device('cuda' if cfg['train']['device']=='auto' and torch.cuda.is_available() else ('cpu' if cfg['train']['device']=='auto' else cfg['train']['device']))
    ds=PairedGamutDataset(cfg['data']['root'],split,cfg['data'].get('crop_size',256),cfg['data'].get('resize'),
        max_images,cfg['data'].get('input_profile'),cfg['data'].get('target_profile'))
    dl=DataLoader(ds,batch_size=1,shuffle=False)
    display=DisplayModel(cfg['model'].get('target_matrix'),bisection_steps=cfg['model']['boundary_bisection_steps']).to(device)
    state=torch.load(checkpoint,map_location=device,weights_only=False); arch=state.get('architecture','pic')
    net=build_net(arch,cfg['model']).to(device)
    net.load_state_dict(state['model']); net.eval()
    trajectory_names=('fixed_curvature','logarithmic_spiral','archimedean_spiral','spline','boundary_dependent','boundary_normal_tangential')
    outputs={k:[] for k in ('analytical','straight','physics_no_curvature','boundary_aware','full_pic','direct_rgb',*trajectory_names)}
    timings={k:0. for k in outputs}; counts=0; out=Path(output); out.mkdir(parents=True,exist_ok=True)
    with torch.no_grad():
        for i,batch in enumerate(dl):
            x=batch['input'].to(device); target=batch['target'].to(device)
            tic=time.perf_counter(); analytical,_=display(x,None,None,boundary_aware=False); timings['analytical']+=time.perf_counter()-tic
            tic=time.perf_counter(); straight,_=display(x,None,None,boundary_aware=True,trajectory='straight'); timings['straight']+=time.perf_counter()-tic
            if arch in PIC_ARCHS:
                tic=time.perf_counter(); fields=net(x); network_seconds=time.perf_counter()-tic
                no_curve_fields={**fields,'curvature':torch.zeros_like(fields['curvature'])}
                tic=time.perf_counter(); no_curve,_=apply_fields(display,x,no_curve_fields,trajectory='straight'); no_curve_seconds=time.perf_counter()-tic
                tic=time.perf_counter(); aware,_=apply_fields(display,x,fields,trajectory='learned_curvature'); aware_seconds=time.perf_counter()-tic
                outputs['physics_no_curvature'].append(metrics(no_curve,target)); outputs['boundary_aware'].append(metrics(aware,target)); outputs['full_pic'].append(metrics(aware,target))
                timings['physics_no_curvature']+=network_seconds+no_curve_seconds
                timings['boundary_aware']+=network_seconds+aware_seconds; timings['full_pic']+=network_seconds+aware_seconds
                for trajectory in trajectory_names:
                    tic=time.perf_counter(); mapped,_=display(x,trajectory=trajectory); timings[trajectory]+=time.perf_counter()-tic
                    outputs[trajectory].append(metrics(mapped,target))
            else:
                tic=time.perf_counter(); direct=net(x); timings['direct_rgb']+=time.perf_counter()-tic
                outputs['direct_rgb'].append(metrics(direct,target))
            outputs['analytical'].append(metrics(analytical,target)); outputs['straight'].append(metrics(straight,target))
            if i<8: save_comparison(batch['input'][0],batch['target'][0],(aware if arch in PIC_ARCHS else direct)[0],out/f'{batch["name"][0]}.pdf')
            counts+=1
    parameter_count=sum(p.numel() for p in net.parameters() if p.requires_grad)
    summary={}
    for name,rows in outputs.items():
        if rows:
            summary[name]={}
            for key in rows[0]:
                if key=='boundary_delta_e00':
                    summary[name][key]={g:(float(np.nanmean([r[key][g] for r in rows if r[key][g] is not None])) if any(r[key][g] is not None for r in rows) else None) for g in ('interior','intermediate','near_boundary')}
                else: summary[name][key]=float(np.mean([r[key] for r in rows]))
    summary['trainable_parameters']=parameter_count; summary['images']=counts
    summary['evaluation_split']=split; summary['crop_size']=cfg['data'].get('crop_size')
    summary['mean_inference_seconds_per_image']={k:v/max(counts,1) for k,v in timings.items()}
    (out/'metrics.json').write_text(json.dumps(summary,indent=2),encoding='utf-8')
    return summary


def main():
    parser=argparse.ArgumentParser(); parser.add_argument('--config',default='config.yaml')
    parser.add_argument('--checkpoint',default='outputs/best.pt'); parser.add_argument('--output',default='outputs/evaluation')
    parser.add_argument('--limit',type=int,default=None); args=parser.parse_args()
    cfg=yaml.safe_load(Path(args.config).read_text(encoding='utf-8'))
    result=evaluate_checkpoint(cfg,args.checkpoint,args.output,args.limit)
    print(json.dumps(result,indent=2))

if __name__=='__main__': main()
