"""Small dependency-free training/evaluation image comparisons."""
from pathlib import Path
import numpy as np
from PIL import Image, ImageDraw

def _adobe_to_srgb(image):
    x=np.asarray(image,dtype=np.float32)/255.0
    linear=np.power(np.clip(x,0,1),563.0/256.0)
    adobe_to_xyz=np.array([[.5767309,.1855540,.1881852],[.2973769,.6273491,.0752741],[.0270343,.0706872,.9911085]],dtype=np.float32)
    xyz_to_srgb=np.linalg.inv(np.array([[.4124564,.3575761,.1804375],[.2126729,.7151522,.0721750],[.0193339,.1191920,.9503041]],dtype=np.float32))
    srgb_linear=np.einsum('ij,...j->...i',xyz_to_srgb,np.einsum('ij,...j->...i',adobe_to_xyz,linear))
    srgb=np.where(srgb_linear<=.0031308,12.92*srgb_linear,1.055*np.maximum(srgb_linear,0)**(1/2.4)-.055)
    return Image.fromarray((np.clip(srgb,0,1)*255+.5).astype(np.uint8),'RGB')

def _to_image(t):
    x=t.detach().cpu().float().clamp(0,1).numpy().transpose(1,2,0)
    return Image.fromarray((x*255+0.5).astype(np.uint8),'RGB')

def save_comparison_triplet(source,target,prediction,directory,stem):
    """Save aligned source, target, and prediction images in displayable sRGB."""
    directory=Path(directory)
    for name,image in (
        ('input',_to_image(source)),
        ('target',_adobe_to_srgb(_to_image(target))),
        ('generated',_adobe_to_srgb(_to_image(prediction))),
    ):
        folder=directory/name
        folder.mkdir(parents=True,exist_ok=True)
        image.save(folder/f'{stem}.png')

def save_comparison(source,target,prediction,path,error=None):
    imgs=[_to_image(source),_adobe_to_srgb(_to_image(target)),_adobe_to_srgb(_to_image(prediction))]
    if error is None:
        err=np.abs(np.asarray(imgs[1],dtype=np.float32)-np.asarray(imgs[2],dtype=np.float32)).mean(2)
    else: err=error.detach().cpu().numpy().squeeze()
    err=np.clip(err/(np.percentile(err,99)+1e-6),0,1)
    heat=np.stack((err,np.zeros_like(err),1-err),axis=-1)
    imgs.append(Image.fromarray((heat*255).astype(np.uint8),'RGB'))
    labels=('Source sRGB','Target Adobe RGB','PIC-Gamut prediction','Error map')
    path=Path(path).with_suffix('.pdf')
    from pdf_figures import save_comparison_pdf
    save_comparison_pdf(path,list(zip(labels,imgs)),title=path.stem)
