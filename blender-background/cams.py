import json, numpy as np
def quat_to_R(q):
    w,x,y,z=q
    return np.array([[1-2*(y*y+z*z),2*(x*y-w*z),2*(x*z+w*y)],[2*(x*y+w*z),1-2*(x*x+z*z),2*(y*z-w*x)],[2*(x*z-w*y),2*(y*z+w*x),1-2*(x*x+y*y)]])
def load(track_dir):
    d=json.load(open(f"{track_dir}/camera_path.json"))
    W,H=d["camera"]["resolution"]; f=d["camera"]["lens_mm"]/d["camera"]["sensor_width_mm"]*W
    cams={fr["frame"]:(np.array(fr["position_m"]),quat_to_R(fr["rotation_quat_wxyz"])) for fr in d["frames"]}
    return d,W,H,f,cams
def load_ply(p):
    L=open(p).read().split("end_header\n")[1].split("\n")
    a=np.array([list(map(float,l.split())) for l in L if l.strip()]); return a[:,:3],a[:,3:6]
def project(X,C,R,f,W,H):
    Xc=(X-C)@R      # = R^T (X-C)
    z=-Xc[:,2]; u=W/2+f*Xc[:,0]/z; v=H/2-f*Xc[:,1]/z
    return u,v,z
