"""Resumable PIC-Gamut training with per-batch atomic checkpoints."""
import argparse, json, os, random, time
from pathlib import Path
import numpy as np
import torch
import yaml
from torch import nn
from torch.utils.data import DataLoader, Sampler
from data.dataset import PairedGamutDataset
from models.network import DIRECT_NETS, build_net
from models.display_model import DisplayModel, apply_fields
from losses import total_loss
from utils.visualization import save_comparison


class OrderedSampler(Sampler):
    """Sampler over a stored epoch permutation, with a resumable offset."""
    def __init__(self, order): self.order=order
    def __iter__(self): return iter(self.order)
    def __len__(self): return len(self.order)


def seed_all(seed):
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
    if torch.cuda.is_available(): torch.cuda.manual_seed_all(seed)


def rng_state():
    state={'python':random.getstate(),'numpy':np.random.get_state(),'torch':torch.get_rng_state()}
    if torch.cuda.is_available(): state['cuda']=torch.cuda.get_rng_state_all()
    return state


def restore_rng(state):
    if not state: return
    random.setstate(state['python']); np.random.set_state(state['numpy']); torch.set_rng_state(state['torch'])
    if 'cuda' in state and torch.cuda.is_available(): torch.cuda.set_rng_state_all(state['cuda'])


def save_atomic(path, state):
    path=Path(path); path.parent.mkdir(parents=True,exist_ok=True)
    temp=path.with_name(path.name+'.tmp')
    torch.save(state,temp)
    # On Windows a sync client (e.g. OneDrive) or antivirus can briefly lock the destination;
    # retry instead of crashing the run.
    for attempt in range(40):
        try:
            os.replace(temp,path); return
        except PermissionError:
            if attempt==39: raise
            time.sleep(0.25*(attempt+1))


def resolve_device(value):
    if value=='auto': return torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    return torch.device(value)


def make_dataset(cfg,split,subset_override=None):
    d=cfg['data']
    subset=subset_override if subset_override is not None else d.get('subset')
    return PairedGamutDataset(d['root'],split,d.get('crop_size'),d.get('resize'),subset,
        d.get('input_profile'),d.get('target_profile'),cfg['train']['seed'])


def make_loader(dataset,cfg,order=None):
    d=cfg['data']; batch_size=d['batch_size']
    kwargs={'dataset':dataset,'batch_size':batch_size,'num_workers':d.get('workers',0),
        'pin_memory':bool(d.get('pin_memory',True) and torch.cuda.is_available()),
        'drop_last':False}
    if order is None: kwargs['shuffle']=False
    else: kwargs['sampler']=OrderedSampler(order)
    return DataLoader(**kwargs)


def make_order(length,seed,epoch):
    generator=torch.Generator(); generator.manual_seed(int(seed)+int(epoch))
    return torch.randperm(length,generator=generator).tolist()


def run_epoch(net,display,data,optimizer,device,weights,scaler,amp,training,
              log_interval=20,initial_totals=None,initial_count=0,start_step=0,on_batch=None,max_batches=None):
    net.train(training); totals=dict(initial_totals or {}); count=int(initial_count); start=time.perf_counter(); processed=0; skipped=0
    for step,batch in enumerate(data,start=start_step):
        if max_batches is not None and processed>=max_batches: break
        x=batch['input'].to(device,non_blocking=True); y=batch['target'].to(device,non_blocking=True)
        if training: optimizer.zero_grad(set_to_none=True)
        with torch.set_grad_enabled(training), torch.autocast(device_type=device.type,enabled=amp and device.type=='cuda'):
            if isinstance(net,DIRECT_NETS):
                pred=net(x); zero=pred[:,:1]*0; fields={'eotf':zero,'curvature':zero}; aux={'xyz':display.source_xyz(x)}
            else:
                fields=net(x); pred,aux=apply_fields(display,x,fields)
            active_weights=({'rgb':weights.get('rgb',1.0),'delta_e':weights.get('delta_e',0.05),
                'physical':0,'curve':0,'smooth':0} if isinstance(net,DIRECT_NETS) else weights)
            loss,parts=total_loss(pred,y,aux,fields,active_weights)
            if isinstance(net,DIRECT_NETS): parts['physical']=pred.new_zeros(())
        # A single unstable batch must never poison the resumable checkpoint.
        finite_loss=bool(torch.isfinite(loss).all()) and all(bool(torch.isfinite(v).all()) for v in parts.values())
        if not finite_loss:
            skipped+=1
            print(f'  skipped batch {step+1}: non-finite loss/component',flush=True)
            if on_batch is not None: on_batch(step+1,totals,count)
            processed+=1
            continue
        if training:
            scaler.scale(loss).backward(); scaler.unscale_(optimizer)
            grad_norm=torch.nn.utils.clip_grad_norm_(net.parameters(),1.0)
            grads_finite=bool(torch.isfinite(grad_norm)) and all(p.grad is None or bool(torch.isfinite(p.grad).all()) for p in net.parameters())
            if grads_finite:
                scaler.step(optimizer); scaler.update()
            else:
                optimizer.zero_grad(set_to_none=True); skipped+=1
                print(f'  skipped batch {step+1}: non-finite gradients',flush=True)
        n=x.shape[0]; count+=n
        processed+=1
        for key,value in parts.items(): totals[key]=totals.get(key,0.0)+float(value.detach())*n
        if on_batch is not None: on_batch(step+1,totals,count)
        if training and (step+1)%log_interval==0:
            print(f'  step {step+1}/{len(data)} loss={float(loss.detach()):.5f}',flush=True)
    return {k:v/max(count,1) for k,v in totals.items()} | {'seconds':time.perf_counter()-start,'samples':count,'batches':processed,'skipped_batches':skipped}


def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('--config',default='config.yaml'); ap.add_argument('--resume',default=None)
    ap.add_argument('--init-from',default=None,help='Initialize model weights from a checkpoint while starting a fresh optimizer/run')
    ap.add_argument('--subset',type=int,default=None); ap.add_argument('--epochs',type=int,default=None)
    ap.add_argument('--smoke',action='store_true'); ap.add_argument('--architecture',choices=('pic','pic_v2','direct','direct_unet'),default='pic')
    ap.add_argument('--output-dir',default=None); ap.add_argument('--stop-after-batches',type=int,default=None)
    ap.add_argument('--test-limit',type=int,default=None)
    args=ap.parse_args()
    cfg=yaml.safe_load(Path(args.config).read_text(encoding='utf-8'))
    resume_state=torch.load(args.resume,map_location='cpu',weights_only=False) if args.resume else None
    if resume_state and resume_state.get('config'): cfg=resume_state['config']
    seed_all(cfg['train']['seed'])
    if args.subset is not None: cfg['data']['subset']=args.subset
    if args.smoke:
        cfg['data'].update(subset=args.subset if args.subset is not None else 2,crop_size=64,batch_size=1)
        cfg['train']['epochs']=1
        if args.test_limit is None: args.test_limit=1
    if args.epochs is not None: cfg['train']['epochs']=args.epochs
    if args.output_dir: cfg['train']['output_dir']=args.output_dir
    device=resolve_device(cfg['train']['device']); out=Path(cfg['train']['output_dir']); out.mkdir(parents=True,exist_ok=True)
    train_set=make_dataset(cfg,'train'); val_set=make_dataset(cfg,'val')
    if len(train_set)!=80 and cfg['data'].get('subset') is None:
        raise ValueError(f"Expected all 80 training pairs from the configured split; found {len(train_set)}")
    if len(val_set)!=10 and cfg['data'].get('subset') is None:
        raise ValueError(f"Expected all 10 validation pairs from the configured split; found {len(val_set)}")
    net=build_net(args.architecture,cfg['model']).to(device)
    if args.init_from:
        init_state=torch.load(args.init_from,map_location='cpu',weights_only=False)
        init_arch=init_state.get('architecture',args.architecture)
        if init_arch=='pic' and args.architecture=='pic_v2':
            # Warm start v2 from a v1 checkpoint: copy the shared backbone, keep v2's zero head
            # (neutral fields), so training starts from the straight boundary compression.
            backbone={k:v for k,v in init_state['model'].items() if not k.startswith('head.')}
            missing,unexpected=net.load_state_dict(backbone,strict=False)
            if unexpected or any(not k.startswith('head.') for k in missing):
                raise ValueError(f'Backbone mismatch: missing={missing}, unexpected={unexpected}')
        elif init_arch!=args.architecture:
            raise ValueError(f"Initialization checkpoint architecture is {init_arch!r}; pass matching --architecture")
        else:
            net.load_state_dict(init_state['model'])
        if any(not torch.isfinite(p).all() for p in net.parameters()):
            raise ValueError('Initialization checkpoint contains non-finite weights.')
        print(f"Initialized model weights from {args.init_from}; optimizer and 100-epoch run start fresh.",flush=True)
    display=DisplayModel(cfg['model'].get('target_matrix'),bisection_steps=cfg['model']['boundary_bisection_steps']).to(device)
    optimizer=torch.optim.Adam(net.parameters(),lr=cfg['train']['learning_rate'],weight_decay=cfg['train']['weight_decay'])
    scheduler=torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer,mode='min',factor=0.5,patience=2)
    scaler=torch.amp.GradScaler('cuda',enabled=cfg['train']['amp'] and device.type=='cuda')
    epoch=1; next_batch=0; best=float('inf'); stale=0; phase='train'; order=None
    totals={}; count=0
    if args.resume:
        state=resume_state
        if state.get('architecture',args.architecture)!=args.architecture:
            raise ValueError(f"Checkpoint architecture is {state.get('architecture')!r}; pass matching --architecture")
        net.load_state_dict(state['model'])
        if any(not torch.isfinite(p).all() for p in net.parameters()):
            raise ValueError('Checkpoint model has non-finite weights; refusing to resume corrupted state.')
        optimizer.load_state_dict(state['optimizer'])
        if state.get('scheduler'): scheduler.load_state_dict(state['scheduler'])
        if state.get('scaler'): scaler.load_state_dict(state['scaler'])
        epoch=state.get('epoch',1); next_batch=state.get('next_batch',0); best=state.get('best_val',best)
        stale=state.get('stale',0); phase=state.get('phase','train'); order=state.get('epoch_order')
        totals=state.get('epoch_totals',{}); count=state.get('epoch_samples',0); restore_rng(state.get('rng'))
        if state.get('config'): cfg=state['config']
        print(f'Resuming {phase} at epoch {epoch}, next batch {next_batch}',flush=True)
    else:
        order=make_order(len(train_set),cfg['train']['seed'],epoch)
        save_atomic(out/'last.pt',{'epoch':epoch,'next_batch':0,'phase':'train','epoch_order':order,
            'epoch_totals':{},'epoch_samples':0,'best_val':best,'stale':stale,'model':net.state_dict(),
            'optimizer':optimizer.state_dict(),'scheduler':scheduler.state_dict(),'scaler':scaler.state_dict(),
            'rng':rng_state(),'config':cfg,'architecture':args.architecture})
    trainable=sum(p.numel() for p in net.parameters() if p.requires_grad)
    print(f'device={device} train_pairs={len(train_set)} val_pairs={len(val_set)} epochs={cfg["train"]["epochs"]} trainable_parameters={trainable}',flush=True)
    history=out/'training.jsonl'; interrupted=False
    while epoch<=cfg['train']['epochs'] and phase=='train':
        if order is None: order=make_order(len(train_set),cfg['train']['seed'],epoch)
        full_train_loader=make_loader(train_set,cfg,order)
        step_size=cfg['data']['batch_size']; remaining_order=order[next_batch*step_size:]
        train_loader=make_loader(train_set,cfg,remaining_order)
        print(f'epoch {epoch}/{cfg["train"]["epochs"]}: training on {len(train_set)} pairs; validating on {len(val_set)} pairs',flush=True)
        def checkpoint_batch(step,partial_totals,partial_count):
            interval=max(1,int(cfg['train'].get('checkpoint_every_steps',1)))
            if step%interval: return
            save_atomic(out/'last.pt',{'epoch':epoch,'next_batch':step,'phase':'train','epoch_order':order,
                'epoch_totals':partial_totals,'epoch_samples':partial_count,'best_val':best,'stale':stale,
                'model':net.state_dict(),'optimizer':optimizer.state_dict(),'scheduler':scheduler.state_dict(),
                'scaler':scaler.state_dict(),'rng':rng_state(),'config':cfg,'architecture':args.architecture})
        tr=run_epoch(net,display,train_loader,optimizer,device,cfg['loss'],scaler,cfg['train']['amp'],True,
            cfg['train']['log_interval'],totals,count,next_batch,checkpoint_batch,args.stop_after_batches)
        if args.stop_after_batches is not None and tr['batches'] < len(train_loader):
            print(f'Stopped after requested {args.stop_after_batches} batches; resume with --resume {out / "last.pt"}',flush=True)
            interrupted=True; break
        # Always persist the end-of-epoch training state before validation.
        order=order; train_totals={k:v for k,v in tr.items() if k not in ('seconds','samples')}
        save_atomic(out/'last.pt',{'epoch':epoch,'next_batch':len(full_train_loader),'phase':'train','epoch_order':order,
            'epoch_totals':{k:v*tr['samples'] for k,v in train_totals.items()},'epoch_samples':tr['samples'],
            'best_val':best,'stale':stale,'model':net.state_dict(),'optimizer':optimizer.state_dict(),
            'scheduler':scheduler.state_dict(),'scaler':scaler.state_dict(),'rng':rng_state(),
            'config':cfg,'architecture':args.architecture})
        val_loader=make_loader(val_set,cfg)
        va=run_epoch(net,display,val_loader,None,device,cfg['loss'],scaler,False,False)
        score=sum(cfg['loss'].get(k,0)*v for k,v in va.items() if k in cfg['loss']); scheduler.step(score)
        row={'epoch':epoch,'train':tr,'validation':va,'validation_total':score,'lr':optimizer.param_groups[0]['lr']}
        with history.open('a',encoding='utf-8') as f: f.write(json.dumps(row)+'\n')
        if score<best:
            best=score; stale=0
            best_state={'epoch':epoch,'model':net.state_dict(),'best_val':best,'config':cfg,'architecture':args.architecture}
            save_atomic(out/'best.pt',best_state)
            batch=next(iter(val_loader)); x=batch['input'].to(device)
            with torch.no_grad():
                if isinstance(net,DIRECT_NETS): pred=net(x)
                else:
                    fields=net(x); pred,_=apply_fields(display,x,fields)
            save_comparison(batch['input'][0],batch['target'][0],pred[0].cpu(),out/f'validation_epoch_{epoch:03}.pdf')
        else: stale+=1
        print(json.dumps(row),flush=True)
        epoch+=1; next_batch=0; order=None; totals={}; count=0
        next_phase='test' if stale>=cfg['train']['patience'] or epoch>cfg['train']['epochs'] else 'train'
        save_atomic(out/'last.pt',{'epoch':epoch,'next_batch':0,'phase':next_phase,'epoch_order':None,
            'epoch_totals':{},'epoch_samples':0,'best_val':best,'stale':stale,'model':net.state_dict(),
            'optimizer':optimizer.state_dict(),'scheduler':scheduler.state_dict(),'scaler':scaler.state_dict(),
            'rng':rng_state(),'config':cfg,'architecture':args.architecture})
        if next_phase=='test':
            if stale>=cfg['train']['patience']: print('early stopping',flush=True)
            break
    if interrupted: return
    if phase=='done':
        print('Training and final test already completed; checkpoint is up to date.',flush=True); return
    # The held-out test set is evaluated only once, after training has ended.
    save_atomic(out/'last.pt',{'epoch':epoch,'next_batch':0,'phase':'test','best_val':best,'stale':stale,
        'model':net.state_dict(),'optimizer':optimizer.state_dict(),'scheduler':scheduler.state_dict(),
        'scaler':scaler.state_dict(),'rng':rng_state(),'config':cfg,'architecture':args.architecture})
    from evaluate import evaluate_checkpoint
    result=evaluate_checkpoint(cfg,out/'best.pt',out/'test_evaluation',max_images=args.test_limit)
    (out/'test_metrics.json').write_text(json.dumps(result,indent=2),encoding='utf-8')
    save_atomic(out/'last.pt',{'epoch':epoch,'next_batch':0,'phase':'done','best_val':best,'stale':stale,
        'model':net.state_dict(),'optimizer':optimizer.state_dict(),'scheduler':scheduler.state_dict(),
        'scaler':scaler.state_dict(),'rng':rng_state(),'config':cfg,'architecture':args.architecture,
        'test_metrics':result})
    print(f'Training and final test complete. Best validation loss={best:.6f}. Outputs: {out}',flush=True)

if __name__=='__main__': main()
