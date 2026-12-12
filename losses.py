"""Configurable reconstruction, perceptual, physical and field regularizers."""
import torch
from torch.nn import functional as F
from utils.color_utils import (adobe_to_linear, linear_adobe_to_xyz, xyz_to_oklab,
    oklab_to_xyz, LMS_TO_OK, XYZ_TO_OK, delta_e_2000)


def xyz_to_lab(xyz):
    # CIELAB D65 reference white (0.95047, 1, 1.08883).
    white=xyz.new_tensor([0.95047,1.0,1.08883]).view(1,3,1,1)
    t=xyz/white; d=6/29
    f=torch.where(t>d**3,t.clamp_min(1e-10).pow(1/3),t/(3*d*d)+4/29)
    fx,fy,fz=f.unbind(1)
    return torch.stack((116*fy-16,500*(fx-fy),200*(fy-fz)),dim=1)


def total_loss(pred,target,aux,fields,weights):
    rgb=F.l1_loss(pred,target)
    pred_xyz=linear_adobe_to_xyz(adobe_to_linear(pred.clamp(0,1)))
    target_xyz=linear_adobe_to_xyz(adobe_to_linear(target.clamp(0,1)))
    de=delta_e_2000(xyz_to_lab(pred_xyz),xyz_to_lab(target_xyz),stable=bool(weights.get('stable_de',False))).mean()/100.0
    desired_xyz=linear_adobe_to_xyz(adobe_to_linear(target.clamp(0,1)))
    physical=F.l1_loss(aux['xyz'],desired_xyz)
    # Hue-changing fields are penalised towards zero (v1: curvature; v2 also hue rotation).
    curve=sum((fields[k].square()).mean() for k in ('curvature','hue') if k in fields)
    # Anisotropic total variation of every predicted field keeps the corrections smooth.
    smooth=sum((f[:,:,1:,:]-f[:,:,:-1,:]).abs().mean()+(f[:,:,:,1:]-f[:,:,:,:-1]).abs().mean()
               for f in fields.values())
    parts={'rgb':rgb,'delta_e':de,'physical':physical,'curve':curve,'smooth':smooth}
    loss=sum(float(weights.get(k,0))*v for k,v in parts.items())
    return loss,parts
