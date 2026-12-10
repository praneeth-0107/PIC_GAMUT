"""Compact U-Net predicting interpretable EOTF and curvature fields."""
import torch
from torch import nn


class Block(nn.Module):
    def __init__(self, c):
        super().__init__()
        self.net = nn.Sequential(nn.Conv2d(c,c,3,padding=1), nn.GELU(),
            nn.Conv2d(c,c,3,padding=1), nn.GELU())
    def forward(self, x): return x + self.net(x) * 0.5


class PICGamutNet(nn.Module):
    def __init__(self, width=32, curvature_max=0.12, exponent_range=(0.85,1.15)):
        super().__init__(); self.curvature_max=curvature_max; self.exponent_range=exponent_range
        self.enc1=nn.Sequential(nn.Conv2d(3,width,3,padding=1),nn.GELU(),Block(width))
        self.down1=nn.Conv2d(width,width*2,3,stride=2,padding=1)
        self.enc2=nn.Sequential(nn.GELU(),Block(width*2))
        self.down2=nn.Conv2d(width*2,width*4,3,stride=2,padding=1)
        self.mid=nn.Sequential(nn.GELU(),Block(width*4),Block(width*4))
        self.up2=nn.Conv2d(width*4,width*2,1); self.dec2=nn.Sequential(Block(width*2),Block(width*2))
        self.up1=nn.Conv2d(width*2,width,1); self.dec1=nn.Sequential(Block(width),Block(width))
        self.head=nn.Conv2d(width,2,3,padding=1)
        nn.init.zeros_(self.head.weight); nn.init.zeros_(self.head.bias)

    def _raw(self, image):
        """U-Net backbone followed by the output head (shared with DirectUNet)."""
        x1=self.enc1(image); x2=self.enc2(self.down1(x1)); xm=self.mid(self.down2(x2))
        y2=torch.nn.functional.interpolate(xm,size=x2.shape[-2:],mode='bilinear',align_corners=False)
        y2=self.dec2(self.up2(y2)+x2)
        y1=torch.nn.functional.interpolate(y2,size=x1.shape[-2:],mode='bilinear',align_corners=False)
        return self.head(self.dec1(self.up1(y1)+x1))

    def forward(self, image):
        raw=self._raw(image)
        lo,hi=self.exponent_range
        eotf=(hi+lo)/2 + (hi-lo)/2*torch.tanh(raw[:,0:1])
        # Represent adjustment as exponent-1 for display_model's neutral-at-zero convention.
        eotf=eotf-1.0
        curvature=self.curvature_max*torch.tanh(raw[:,1:2])
        return {'eotf':eotf, 'curvature':curvature}


class PICGamutV2Net(PICGamutNet):
    """PIC-Gamut (five fields): same backbone, three more bounded, interpretable OKLab fields.

    Besides the EOTF exponent e and curvature kappa of v1 it predicts a lightness offset
    dL in [-lightness_max, lightness_max], a chroma gain g = 2**c with c in
    [-log2_gain_max, log2_gain_max] and a hue rotation in [-hue_max, hue_max] rad. The head
    is zero-initialised, so training starts from the v1 neutral mapping, and the exact
    Adobe RGB boundary compression is still applied afterwards, so the output stays in gamut.
    """
    def __init__(self, width=32, curvature_max=0.12, exponent_range=(0.85,1.15),
                 lightness_max=0.08, log2_gain_max=0.5, hue_max=0.10):
        super().__init__(width, curvature_max, exponent_range)
        self.lightness_max, self.log2_gain_max, self.hue_max = lightness_max, log2_gain_max, hue_max
        self.head=nn.Conv2d(width,5,3,padding=1)
        nn.init.zeros_(self.head.weight); nn.init.zeros_(self.head.bias)

    def forward(self, image):
        raw=self._raw(image)
        lo,hi=self.exponent_range
        eotf=(hi+lo)/2 + (hi-lo)/2*torch.tanh(raw[:,0:1]) - 1.0
        return {'eotf':eotf,
                'curvature':self.curvature_max*torch.tanh(raw[:,1:2]),
                'lightness':self.lightness_max*torch.tanh(raw[:,2:3]),
                'chroma_gain':self.log2_gain_max*torch.tanh(raw[:,3:4]),
                'hue':self.hue_max*torch.tanh(raw[:,4:5])}


class DirectRGBNet(nn.Module):
    """Baseline for direct RGB regression."""
    def __init__(self, width=32):
        super().__init__()
        self.net=nn.Sequential(nn.Conv2d(3,width,3,padding=1),nn.GELU(),Block(width),
            nn.Conv2d(width,width,3,padding=1),nn.GELU(),Block(width),nn.Conv2d(width,3,1),nn.Sigmoid())
    def forward(self,x): return self.net(x)


class DirectUNet(PICGamutNet):
    """Parameter-matched learned baseline: PIC-Gamut's U-Net, but regressing Adobe RGB directly.

    The backbone is identical to PICGamutNet; only the head differs (3 RGB channels instead of
    2 fields, +289 parameters). The network predicts a bounded residual on top of the
    colorimetric sRGB->Adobe RGB conversion and has no display model, EOTF, gamut boundary
    or physical constraint. The output is not clamped, so its out-of-gamut rate is measurable.
    """
    def __init__(self, width=32, max_residual=0.5):
        super().__init__(width)
        self.max_residual=max_residual
        self.head=nn.Conv2d(width,3,3,padding=1)
        nn.init.zeros_(self.head.weight); nn.init.zeros_(self.head.bias)   # starts at colorimetric

    def forward(self, image):
        from utils.color_utils import (srgb_to_linear, linear_srgb_to_xyz,
                                       xyz_to_linear_adobe, linear_to_adobe)
        base=linear_to_adobe(xyz_to_linear_adobe(linear_srgb_to_xyz(srgb_to_linear(image))))
        return base+self.max_residual*torch.tanh(self._raw(image))


DIRECT_NETS=(DirectRGBNet, DirectUNet)
DIRECT_ARCHS=('direct', 'direct_unet')


def build_net(arch, modelcfg, width=32):
    """Construct the network for a checkpoint architecture name."""
    w=modelcfg.get('width', width)
    if arch=='direct': return DirectRGBNet(w)
    if arch=='direct_unet': return DirectUNet(w)
    if arch=='pic_v2':
        return PICGamutV2Net(w, modelcfg.get('curvature_max', .12), tuple(modelcfg.get('eotf_exponent_range', (.85, 1.15))),
                             modelcfg.get('lightness_max', .08), modelcfg.get('log2_gain_max', .5), modelcfg.get('hue_max', .10))
    return PICGamutNet(w, modelcfg.get('curvature_max', .12), tuple(modelcfg.get('eotf_exponent_range', (.85, 1.15))))
