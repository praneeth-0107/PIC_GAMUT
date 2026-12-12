"""Differentiable D65 display model for sRGB input and Adobe RGB output."""
import torch
from torch import nn
from utils.color_utils import (srgb_to_linear, linear_to_adobe, linear_srgb_to_xyz,
                               linear_adobe_to_xyz, xyz_to_linear_adobe, xyz_to_oklab,
                               oklab_to_xyz, in_adobe_gamut)


class DisplayModel(nn.Module):
    def __init__(self, target_matrix=None, bisection_steps=12, final_projection=True):
        super().__init__()
        matrix = torch.tensor(target_matrix or [[0.5767309,0.1855540,0.1881852],
            [0.2973769,0.6273491,0.0752741],[0.0270343,0.0706872,0.9911085]], dtype=torch.float32)
        self.register_buffer('target_matrix', matrix)
        self.register_buffer('source_matrix', torch.tensor([[0.4124564,0.3575761,0.1804375],
            [0.2126729,0.7151522,0.0721750],[0.0193339,0.1191920,0.9503041]], dtype=torch.float32))
        self.bisection_steps = bisection_steps
        self.final_projection = final_projection
        # OKLab (1,0,0) decodes to a target RGB slightly above 1 (about 1.0002 in red), so the
        # largest lightness whose neutral colour is in gamut is just below 1.
        grey = torch.linalg.inv(matrix) @ oklab_to_xyz(torch.tensor([1.0, 0.0, 0.0]).view(1, 3, 1, 1)).flatten()
        self.l_max = float(grey.max()) ** (-1.0 / 3.0) * (1 - 1e-6)

    def source_xyz(self, srgb, exponent_delta=None):
        lin = srgb_to_linear(srgb)
        if exponent_delta is not None:
            # Learned bounded EOTF adjustment, neutral at zero.
            lin = lin.clamp_min(1e-8).pow((1.0 + exponent_delta).clamp(0.85, 1.15))
        return torch.einsum('ij,bjhw->bihw', self.source_matrix, lin)

    @staticmethod
    def xyz_to_chromaticity(xyz):
        denom=xyz.sum(dim=1,keepdim=True).clamp_min(1e-8)
        return torch.cat((xyz[:,0:1]/denom,xyz[:,1:2]/denom),dim=1)

    def _gamut_limit(self, L, a, b, tol=1e-5):
        # Find maximum in-gamut chroma on the constant-lightness, constant-hue ray.
        lo = torch.zeros_like(L); hi = torch.full_like(L, 0.5)
        for _ in range(self.bisection_steps):
            mid = (lo + hi) * 0.5
            lab = torch.cat((L, a * mid, b * mid), dim=1)
            xyz=oklab_to_xyz(lab)
            rgb=torch.einsum('ij,bjhw->bihw',torch.linalg.inv(self.target_matrix),xyz)
            ok=((rgb>=-tol)&(rgb<=1+tol)).all(dim=1,keepdim=True)
            lo = torch.where(ok, mid, lo); hi = torch.where(ok, hi, mid)
        return lo

    def forward(self, srgb, eotf_field=None, curvature=None, boundary_aware=True, trajectory='learned_curvature',
                lightness=None, chroma_gain=None, hue=None):
        xyz = self.source_xyz(srgb, eotf_field)
        lab = xyz_to_oklab(xyz)
        L, a, b = lab[:, :1], lab[:, 1:2], lab[:, 2:3]
        # PIC-Gamut v2 fields (all neutral at zero), applied in OKLab before the boundary search:
        # a lightness offset, a chroma gain 2**chroma_gain and a hue rotation in radians.
        if lightness is not None:
            L = L + lightness
        if boundary_aware and self.final_projection:
            L = L.clamp(0, self.l_max)
        elif lightness is not None:
            L = L.clamp(0, 1)
        if chroma_gain is not None:
            gain = torch.exp2(chroma_gain)
            a, b = a * gain, b * gain
        if hue is not None:
            ch, sh = torch.cos(hue), torch.sin(hue)
            a, b = a * ch - b * sh, a * sh + b * ch
        chroma = torch.sqrt(a*a+b*b+1e-12)
        if boundary_aware:
            max_c = self._gamut_limit(L, a/(chroma+1e-8), b/(chroma+1e-8))
            # Soft shoulder leaves interior colors near their source chroma.
            k = 2.0 + curvature.clamp(0, 0.2) * 20 if curvature is not None else 2.0
            compressed = max_c * (1 - torch.exp(-chroma / (max_c / k + 1e-6)))
            scale = torch.minimum(torch.ones_like(chroma), compressed / (chroma + 1e-8))
        else:
            scale = torch.ones_like(chroma)
        # All bends are bounded; t is normalized progress toward the gamut boundary.
        t=(chroma/(max_c+1e-6)).clamp(0,1) if boundary_aware else torch.zeros_like(chroma)
        if trajectory=='straight':
            angle=torch.zeros_like(chroma)
        elif trajectory=='fixed_curvature':
            angle=0.06*scale
        elif trajectory=='logarithmic_spiral':
            angle=0.08*torch.tanh(torch.log1p(chroma/(max_c+1e-6)))
        elif trajectory=='archimedean_spiral':
            angle=0.08*t
        elif trajectory=='spline':
            angle=0.08*(3*t.square()-2*t.pow(3))
        elif trajectory in ('boundary_dependent','boundary_normal_tangential'):
            if trajectory=='boundary_dependent':
                angle=0.12*torch.sigmoid((t-0.75)*8)*scale
            else:
                # Move tangentially only in the outer boundary band.
                angle=0.12*((t-0.68)/0.32).clamp(0,1).square()*scale
        elif trajectory=='learned_curvature':
            angle=curvature.clamp(-0.2,0.2)*0.5*scale*t.square() if curvature is not None else torch.zeros_like(chroma)
        else:
            raise ValueError(f'Unknown trajectory {trajectory!r}')
        ca,sa=torch.cos(angle),torch.sin(angle)
        a2=scale*(a*ca-b*sa); b2=scale*(a*sa+b*ca)
        if boundary_aware and self.final_projection:
            # The bend changes the hue after the boundary was found at the original hue, so the
            # boundary is searched again at the final hue and chroma is capped there (strict test).
            c2 = torch.sqrt(a2*a2+b2*b2+1e-12)
            max_c2 = self._gamut_limit(L, a2/(c2+1e-8), b2/(c2+1e-8), tol=0.0)
            cap = torch.minimum(torch.ones_like(c2), max_c2/(c2+1e-8))
            a2, b2 = a2*cap, b2*cap
        mapped_xyz = oklab_to_xyz(torch.cat((L, a2, b2), dim=1))
        linear_target = torch.einsum('ij,bjhw->bihw', torch.linalg.inv(self.target_matrix), mapped_xyz)
        # The encoding x**(256/563) has an infinite derivative at x = 0. Pure black pixels whose
        # lightness the field clips to 0 reach exactly 0 here and would give NaN gradients
        # (inf * 0); flooring at 1e-10 changes the output by < 3e-5 (far below one 8-bit step).
        encoded = linear_to_adobe(linear_target.clamp_min(1e-10))
        return encoded.clamp(0, 1), {'xyz': mapped_xyz, 'chromaticity':self.xyz_to_chromaticity(mapped_xyz), 'linear_target': linear_target,
            'gamut_mask': ((linear_target >= 0) & (linear_target <= 1)).all(1, keepdim=True),
            'eotf_field': eotf_field, 'curvature': curvature, 'trajectory':trajectory}


def apply_fields(display, srgb, fields, **kwargs):
    """Run the display model with every field a PIC network predicts (v1: eotf, curvature;
    v2 adds lightness, chroma_gain and hue)."""
    return display(srgb, fields['eotf'], fields['curvature'], lightness=fields.get('lightness'),
                   chroma_gain=fields.get('chroma_gain'), hue=fields.get('hue'), **kwargs)
