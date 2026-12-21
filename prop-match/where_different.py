"""Where does the render look different from the photo? DISTS on a 4x6 grid, drawn as a heat map.
usage: python3 where_different.py photo render out.jpg [exposure_gain_rgb_json]"""
import sys, json; import os; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np, photomatch as pm, piq, torch
from PIL import Image, ImageDraw, ImageFont
P=pm.load_rgb(sys.argv[1],(1360,765)); R=pm.load_rgb(sys.argv[2],(1360,765)); out=sys.argv[3]
g=np.array(json.loads(sys.argv[4])) if len(sys.argv)>4 else np.ones(3)
R=(pm.lin_to_srgb(pm.srgb_to_lin(R)*g)*255+0.5).astype(np.uint8)
d=pm._make_dists(piq); gy,gx=4,6; H,W=765,1360; S=np.zeros((gy,gx))
for i in range(gy):
  for j in range(gx):
    a=P[i*H//gy:(i+1)*H//gy, j*W//gx:(j+1)*W//gx]; b=R[i*H//gy:(i+1)*H//gy, j*W//gx:(j+1)*W//gx]
    t=lambda u: torch.nn.functional.interpolate(torch.from_numpy(u.astype(np.float32)/255).permute(2,0,1)[None],size=(192,192),mode='bilinear',antialias=True)
    with torch.no_grad(): S[i,j]=float(d(t(a),t(b))[0])
im=Image.fromarray(np.hstack([P,R])).convert('RGB'); dr=ImageDraw.Draw(im,'RGBA'); f=ImageFont.truetype('/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf',22)
for i in range(gy):
  for j in range(gx):
    v=S[i,j]; c=(int(255*min(1,v/0.35)),int(255*(1-min(1,v/0.35))),0,90)
    box=[W+j*W//gx, i*H//gy, W+(j+1)*W//gx-1, (i+1)*H//gy-1]; dr.rectangle(box,fill=c,outline=(255,255,255,160)); dr.text((box[0]+6,box[1]+6),f'{v:.2f}',fill=(255,255,255,255),font=f)
im.resize((1360,383)).save(out,quality=88); print(np.round(S,2))
