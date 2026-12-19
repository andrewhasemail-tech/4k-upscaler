import cv2, mediapipe as mp, json, sys, math, os, numpy as np
from mediapipe.tasks import python as mpt
from mediapipe.tasks.python import vision
D0=os.path.dirname(os.path.abspath(__file__))
pose=vision.PoseLandmarker.create_from_options(vision.PoseLandmarkerOptions(base_options=mpt.BaseOptions(model_asset_path=os.environ.get("POSE_MODEL",D0+"/pose_heavy.task"))))
hand=vision.HandLandmarker.create_from_options(vision.HandLandmarkerOptions(base_options=mpt.BaseOptions(model_asset_path=os.environ.get("HAND_MODEL",D0+"/hand.task")),num_hands=1,min_hand_detection_confidence=0.3))
N=dict(nose=0,l_eye=2,r_eye=5,m_l=9,m_r=10,l_sh=11,r_sh=12,l_elb=13,r_elb=14,l_wri=15,r_wri=16,l_hip=23,r_hip=24,l_knee=25,r_knee=26,l_ank=27,r_ank=28,l_heel=29,r_heel=30,l_toe=31,r_toe=32)
def mpimg(a): return mp.Image(image_format=mp.ImageFormat.SRGB,data=cv2.cvtColor(a,cv2.COLOR_BGR2RGB).copy())
def dist(a,b): return math.hypot(a[0]-b[0],a[1]-b[1])
def mid(a,b): return ((a[0]+b[0])/2,(a[1]+b[1])/2,min(a[2],b[2]))
def hand_len(img,wr):
    h,w=img.shape[:2]; r=int(0.075*h); x0,y0=max(0,int(wr[0]-r)),max(0,int(wr[1]-r*0.6)); x1,y1=min(w,int(wr[0]+r)),min(h,int(wr[1]+r*1.4))
    c=img[y0:y1,x0:x1]; 
    if c.size==0: return None
    s=4; c=cv2.resize(c,None,fx=s,fy=s,interpolation=cv2.INTER_CUBIC)
    res=hand.detect(mpimg(c))
    if not res.hand_landmarks: return None
    L=res.hand_landmarks[0]; ch,cw=c.shape[:2]
    p=lambda i:(L[i].x*cw/s,L[i].y*ch/s)
    # wrist -> middle fingertip along finger chain (robust to bend)
    chain=[0,9,10,11,12]
    return sum(dist(p(chain[i]),p(chain[i+1])) for i in range(4))
def measure(img, kind):
    r=pose.detect(mpimg(img))
    if not r.pose_landmarks: return None
    h,w=img.shape[:2]; L=r.pose_landmarks[0]
    P={k:(L[i].x*w,L[i].y*h,L[i].visibility) for k,i in N.items()}
    heel=mid(P["l_heel"],P["r_heel"]); 
    S=heel[1]-P["nose"][1]
    o={"S_px":S}
    V=lambda *ks: all(P[k][2]>0.5 for k in ks)
    if kind!="back": o["eye_mouth"]=dist(mid(P["l_eye"],P["r_eye"]),mid(P["m_l"],P["m_r"]))/S
    if kind in("front","back"):
        o["shoulder_w"]=dist(P["l_sh"],P["r_sh"])/S; o["hip_w"]=dist(P["l_hip"],P["r_hip"])/S
    o["sh_to_hip_v"]=(mid(P["l_hip"],P["r_hip"])[1]-mid(P["l_sh"],P["r_sh"])[1])/S
    o["hip_to_heel_v"]=(heel[1]-mid(P["l_hip"],P["r_hip"])[1])/S
    for s in "lr":
        if V(f"{s}_sh",f"{s}_elb"): o.setdefault("upper_arm",[]).append(dist(P[f"{s}_sh"],P[f"{s}_elb"])/S)
        if V(f"{s}_elb",f"{s}_wri"): o.setdefault("forearm",[]).append(dist(P[f"{s}_elb"],P[f"{s}_wri"])/S)
        if V(f"{s}_hip",f"{s}_knee"): o.setdefault("thigh",[]).append(dist(P[f"{s}_hip"],P[f"{s}_knee"])/S)
        if V(f"{s}_knee",f"{s}_ank"): o.setdefault("shin",[]).append(dist(P[f"{s}_knee"],P[f"{s}_ank"])/S)
        if kind=="profile" and V(f"{s}_heel",f"{s}_toe"): o.setdefault("foot",[]).append(dist(P[f"{s}_heel"],P[f"{s}_toe"])/S)
        if P[f"{s}_wri"][2]>0.5:
            hl=hand_len(img,P[f"{s}_wri"])
            if hl: o.setdefault("hand",[]).append(hl/S)
    for k,v in list(o.items()):
        if isinstance(v,list): o[k]=float(np.mean(v))
    return {k:round(v,4) for k,v in o.items()}
if __name__=="__main__":
    out={}
    for a in sys.argv[1:]:
        path,kind=a.split(":"); out[os.path.basename(path)]=measure(cv2.imread(path),kind)
    print(json.dumps(out))
