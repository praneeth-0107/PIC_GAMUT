"""Differentiable RGB/XYZ/OKLab utilities (D65 white point)."""
import torch

SRGB_TO_XYZ = ((0.4124564, 0.3575761, 0.1804375),
               (0.2126729, 0.7151522, 0.0721750),
               (0.0193339, 0.1191920, 0.9503041))
# Adobe RGB (1998), D65, 2 degree observer.
ADOBE_TO_XYZ = ((0.5767309, 0.1855540, 0.1881852),
                (0.2973769, 0.6273491, 0.0752741),
                (0.0270343, 0.0706872, 0.9911085))
XYZ_TO_OK = ((0.8189330101, 0.3618667424, -0.1288597137),
             (0.0329845436, 0.9293118715, 0.0361456387),
             (0.0482003018, 0.2643662691, 0.6338517070))
LMS_TO_OK = ((0.2104542553, 0.7936177850, -0.0040720468),
             (1.9779984951, -2.4285922050, 0.4505937099),
             (0.0259040371, 0.7827717662, -0.8086757660))
OK_TO_LMS = ((1.0, 0.3963377774, 0.2158037573),
             (1.0, -0.1055613458, -0.0638541728),
             (1.0, -0.0894841775, -1.2914855480))
LMS_TO_XYZ = ((1.2270138511, -0.5577999807, 0.2812561490),
              (-0.0405801784, 1.1122568696, -0.0716766787),
              (-0.0763812845, -0.4214819784, 1.5861632204))


def _mat(matrix, x):
    m = matrix.to(device=x.device, dtype=x.dtype) if isinstance(matrix, torch.Tensor) else x.new_tensor(matrix)
    return torch.einsum('ij,bjhw->bihw', m, x)


def srgb_to_linear(x):
    x = x.clamp(0, 1)
    return torch.where(x <= 0.04045, x / 12.92, ((x + 0.055) / 1.055).clamp_min(1e-8).pow(2.4))


def linear_to_srgb(x):
    x = x.clamp_min(0)
    return torch.where(x <= 0.0031308, 12.92 * x, 1.055 * x.clamp_min(1e-8).pow(1 / 2.4) - 0.055)


def adobe_to_linear(x):
    # Adobe RGB (1998) uses a 563/256 ~= 2.19921875 encoding exponent.
    return x.clamp(0, 1).pow(563.0 / 256.0)


def linear_to_adobe(x):
    return x.clamp_min(0).pow(256.0 / 563.0)


def linear_srgb_to_xyz(x): return _mat(SRGB_TO_XYZ, x)
def xyz_to_linear_srgb(x): return _mat(torch.linalg.inv(x.new_tensor(SRGB_TO_XYZ)), x)
def linear_adobe_to_xyz(x): return _mat(ADOBE_TO_XYZ, x)
def xyz_to_linear_adobe(x): return _mat(torch.linalg.inv(x.new_tensor(ADOBE_TO_XYZ)), x)


def xyz_to_oklab(xyz):
    lms = _mat(XYZ_TO_OK, xyz).clamp_min(1e-10).pow(1 / 3)
    return _mat(LMS_TO_OK, lms)


def oklab_to_xyz(lab):
    lms = _mat(OK_TO_LMS, lab).pow(3)
    return _mat(LMS_TO_XYZ, lms)


def in_adobe_gamut(xyz, tolerance=1e-5):
    rgb = xyz_to_linear_adobe(xyz)
    return ((rgb >= -tolerance) & (rgb <= 1 + tolerance)).all(dim=1, keepdim=True)


def delta_e_2000(lab1, lab2, stable=False):
    """CIEDE2000 on CIELAB tensors in channel-first layout; white D65."""
    L1, a1, b1 = lab1.unbind(1); L2, a2, b2 = lab2.unbind(1)
    C1 = torch.sqrt(a1*a1 + b1*b1 + 1e-12); C2 = torch.sqrt(a2*a2 + b2*b2 + 1e-12)
    Cbar = (C1+C2)/2
    eps7 = 1e-12 if stable else 0.0  # Cbar**7 underflows to 0 at neutral pixels; sqrt'(0) is infinite
    G = 0.5 * (1 - torch.sqrt(Cbar.pow(7)/(Cbar.pow(7)+25.0**7+1e-12)+eps7))
    ap1=(1+G)*a1; ap2=(1+G)*a2
    cp1=torch.sqrt(ap1*ap1+b1*b1+1e-12); cp2=torch.sqrt(ap2*ap2+b2*b2+1e-12)
    # atan2 has an undefined derivative at (0, 0), which occurs for neutral
    # pixels. A tiny positive a-channel offset defines the neutral hue and
    # keeps the CIEDE2000 gradient finite without changing perceptible colors.
    hue_eps=1e-6
    h1=torch.remainder(torch.atan2(b1,ap1+hue_eps),2*torch.pi); h2=torch.remainder(torch.atan2(b2,ap2+hue_eps),2*torch.pi)
    dL=L2-L1; dC=cp2-cp1; dh=h2-h1
    dh=torch.where(dh>torch.pi,dh-2*torch.pi,dh); dh=torch.where(dh < -torch.pi,dh+2*torch.pi,dh)
    dh=torch.where(cp1*cp2 < 1e-12,torch.zeros_like(dh),dh)
    dH=2*torch.sqrt(cp1*cp2)*torch.sin(dh/2)
    Lbar=(L1+L2)/2; cpbar=(cp1+cp2)/2
    hsum=h1+h2; hdiff=torch.abs(h1-h2)
    hbar=torch.where(cp1*cp2 < 1e-12,hsum,torch.where(hdiff<=torch.pi,hsum/2,torch.where(hsum<2*torch.pi,(hsum+2*torch.pi)/2,(hsum-2*torch.pi)/2)))
    T=1-0.17*torch.cos(hbar-torch.deg2rad(torch.tensor(30.,device=lab1.device)) )+0.24*torch.cos(2*hbar)+0.32*torch.cos(3*hbar+torch.deg2rad(torch.tensor(6.,device=lab1.device)))-0.20*torch.cos(4*hbar-torch.deg2rad(torch.tensor(63.,device=lab1.device)))
    dtheta=torch.deg2rad(torch.tensor(30.,device=lab1.device))*torch.exp(-((torch.rad2deg(hbar)-275)/25)**2)
    Rc=2*torch.sqrt(cpbar.pow(7)/(cpbar.pow(7)+25.0**7+1e-12)+eps7)
    Sl=1+0.015*(Lbar-50)**2/torch.sqrt(20+(Lbar-50)**2); Sc=1+0.045*cpbar; Sh=1+0.015*cpbar*T
    Rt=-torch.sin(2*dtheta)*Rc
    x=dL/Sl; y=dC/Sc; z=dH/Sh
    return torch.sqrt((x*x+y*y+z*z+Rt*y*z).clamp_min(0)+1e-12).unsqueeze(1)
