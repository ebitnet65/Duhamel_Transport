"""Approximate digitization of grey laser area in Mueller Fig. 1d.
Input: page 2 rendered at 1250 x 1636 pixels, full page, no crop.
Output: relative intensity, NOT original experimental numbers.
"""
import argparse
from pathlib import Path
from PIL import Image
import numpy as np
from scipy.ndimage import median_filter
p=argparse.ArgumentParser()
p.add_argument('page_png',type=Path)
a=p.parse_args()
page=Image.open(a.page_png).convert('RGB')
assert page.size==(1250,1636), "Recalibrate pixel bounds for alternate rendering"
pixels=np.asarray(page.crop((297,485,587,651)))
x=np.arange(15,287)
energy=1.8+(x-15)*.8/271
intensity=np.zeros(len(x))
for k,i in enumerate(x):
    if 75<=i<=185:
        rgb=pixels[13:163,i].astype(int)
        gray=(np.ptp(rgb,axis=1)<=4)&(rgb.mean(axis=1)>105)&(rgb.mean(axis=1)<170)
        ys=np.flatnonzero(gray)
        if len(ys)>=3: intensity[k]=(163-(ys[0]+13))/151
intensity=np.maximum(0,median_filter(intensity,size=3)-.02)
intensity/=intensity.max()
out=Path(__file__).resolve().parent.parent/'data/processed/mueller_laser_digitized.csv'
np.savetxt(out,np.c_[energy,intensity],delimiter=',',header='energy_eV,relative_intensity',comments='')
