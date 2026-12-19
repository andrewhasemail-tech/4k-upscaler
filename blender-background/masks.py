"""Person masks for every frame -> masks/mXXXX.png (255 = person, dilated)."""
import sys,glob,os,cv2,numpy as np
from ultralytics import YOLO
src,out=sys.argv[1],sys.argv[2]; os.makedirs(out,exist_ok=True)
m=YOLO("yolov8x-seg.pt")
for p in sorted(glob.glob(f"{src}/f*.png")):
    im=cv2.imread(p); H,W=im.shape[:2]; M=np.zeros((H,W),np.uint8)
    r=m(im,verbose=False,retina_masks=True,classes=[0,15,16],conf=0.2)[0]
    if r.masks is not None:
        for k in r.masks.data.cpu().numpy(): M|=(cv2.resize(k,(W,H))>0.5).astype(np.uint8)*255
    M=cv2.dilate(M,np.ones((15,15),np.uint8))
    cv2.imwrite(f"{out}/m{os.path.basename(p)[1:]}",M)
print("done")
