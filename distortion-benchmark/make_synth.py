import cv2, numpy as np, sys
src, out_soft, out_wob = sys.argv[1:4]
cap = cv2.VideoCapture(src); fps = cap.get(5)
cap.set(cv2.CAP_PROP_POS_FRAMES, int(fps))
ws = cv2.VideoWriter(out_soft, cv2.VideoWriter_fourcc(*'mp4v'), fps, (3840, 2160))
ww = cv2.VideoWriter(out_wob, cv2.VideoWriter_fourcc(*'mp4v'), fps, (3840, 2160))
yy, xx = np.mgrid[0:2160, 0:3840].astype(np.float32)
for k in range(int(6 * fps)):
    ok, f = cap.read()
    if not ok: break
    s = cv2.resize(cv2.resize(f, (960, 540), interpolation=cv2.INTER_AREA), (3840, 2160), interpolation=cv2.INTER_CUBIC)
    ws.write(s)
    ph = k / fps * 2.0  # pattern drifts as time passes, like a wrong surface under a moving camera
    A = 4.0
    mx = xx + A * np.sin(yy / 260.0 + ph) * np.cos(xx / 410.0 - 0.7 * ph)
    my = yy + A * np.sin(xx / 300.0 - ph) * np.cos(yy / 380.0 + 0.5 * ph)
    ww.write(cv2.remap(f, mx, my, cv2.INTER_CUBIC))
ws.release(); ww.release()
