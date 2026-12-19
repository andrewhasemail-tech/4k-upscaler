import cv2, mediapipe as mp, json, sys, math
from mediapipe.tasks import python as mpt
from mediapipe.tasks.python import vision
det=vision.PoseLandmarker.create_from_options(vision.PoseLandmarkerOptions(base_options=mpt.BaseOptions(model_asset_path="" + __import__("os").environ.get("POSE_MODEL","pose_landmarker_heavy.task") + ""),running_mode=vision.RunningMode.IMAGE))
IDX=dict(nose=0,l_eye=2,r_eye=5,mouth_l=9,mouth_r=10,l_sh=11,r_sh=12,l_elb=13,r_elb=14,l_wri=15,r_wri=16,l_hip=23,r_hip=24)
def lms(img):
    r=det.detect(mp.Image(image_format=mp.ImageFormat.SRGB,data=cv2.cvtColor(img,cv2.COLOR_BGR2RGB).copy()))
    if not r.pose_landmarks: return None
    h,w=img.shape[:2]; L=r.pose_landmarks[0]
    return {k:(L[i].x*w,L[i].y*h,L[i].visibility) for k,i in IDX.items()}
def D(a,b): return math.hypot(a[0]-b[0],a[1]-b[1])
def mid(a,b): return ((a[0]+b[0])/2,(a[1]+b[1])/2)
def ratios(p, view):
    em=D(mid(p["l_eye"],p["r_eye"]),mid(p["mouth_l"],p["mouth_r"]))
    out={"eye_mouth_px":round(em,1)}
    if view in("front",):
        out["shoulder_w"]=D(p["l_sh"],p["r_sh"])/em
    if view in("front","threequarter"):
        out["sh_to_hip"]=(mid(p["l_hip"],p["r_hip"])[1]-mid(p["l_sh"],p["r_sh"])[1])/em
    for s in "lr":
        if p[f"{s}_elb"][2]>0.5: out[f"{s}_upperarm"]=D(p[f"{s}_sh"],p[f"{s}_elb"])/em
        if p[f"{s}_wri"][2]>0.5 and p[f"{s}_elb"][2]>0.5: out[f"{s}_forearm"]=D(p[f"{s}_elb"],p[f"{s}_wri"])/em
    out["vis"]={k:round(v[2],2) for k,v in p.items()}
    return {k:(round(v,2) if isinstance(v,float) else v) for k,v in out.items()}
if __name__=="__main__":
    res={}
    for arg in sys.argv[1:]:
        path,view,*crop=arg.split(":")
        img=cv2.imread(path)
        if crop: x0,y0,x1,y1=map(int,crop[0].split(",")); img=img[y0:y1,x0:x1]
        p=lms(img); res[path.split('/')[-1]+":"+view]=ratios(p,view) if p else None
    print(json.dumps(res,indent=1))
