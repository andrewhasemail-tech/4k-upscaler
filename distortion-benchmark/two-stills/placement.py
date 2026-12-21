# Map A: where the close-up still puts things vs where the main still puts them.
# Both are aligned with the same single homography the house scene uses; whatever
# that homography cannot explain is disagreement, in main-still pixels.
import sys, cv2, numpy as np
house = cv2.imread('/mnt/project-files/house in the water 4k.png')
cu = cv2.imread('/mnt/project-files/upscale4k/window-closeup/best/window_closeup_4k_v2.png')
H = np.load('H_closeup_to_still.npy')
X0, Y0, X1, Y1 = 1860, 1580, 2905, 2205
K = 2  # work at 2x the main still's resolution
w, h = (X1 - X0) * K, (Y1 - Y0) * K
S = np.array([[K, 0, -X0 * K], [0, K, -Y0 * K], [0, 0, 1]])
shift = np.array(sys.argv[1:3], float) if len(sys.argv) > 2 else np.zeros(2)  # test: known shift (still px)
T = np.array([[1, 0, shift[0] * K], [0, 1, shift[1] * K], [0, 0, 1]])
cuw = cv2.warpPerspective(cu, T @ S @ H, (w, h), flags=cv2.INTER_AREA)
valid = cv2.warpPerspective(np.ones(cu.shape[:2], np.uint8), T @ S @ H, (w, h), flags=cv2.INTER_NEAREST)
st = cv2.resize(house[Y0:Y1, X0:X1], (w, h), interpolation=cv2.INTER_CUBIC)
# match sharpness: the close-up is ~3.7x sharper than the still, blur it to the still's level
cub = cv2.GaussianBlur(cuw, (0, 0), K * 0.8)
ga = cv2.cvtColor(st, cv2.COLOR_BGR2GRAY); gb = cv2.cvtColor(cub, cv2.COLOR_BGR2GRAY)
# equalise local brightness so colour differences don't read as motion
def norm(g):
    g = g.astype(np.float32); m = cv2.GaussianBlur(g, (0, 0), 25); s = np.sqrt(cv2.GaussianBlur((g - m) ** 2, (0, 0), 25)) + 4
    return np.clip((g - m) / s * 40 + 128, 0, 255).astype(np.uint8)
ga, gb = norm(ga), norm(gb)
dis = cv2.DISOpticalFlow_create(cv2.DISOPTICAL_FLOW_PRESET_ULTRAFAST)
dis.setFinestScale(0); dis.setPatchSize(16); dis.setPatchStride(4); dis.setGradientDescentIterations(25)
dis.setVariationalRefinementIterations(5); dis.setVariationalRefinementAlpha(20)
fw = dis.calc(ga, gb, None); bw = dis.calc(gb, ga, None)
yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
bw_at = cv2.remap(bw, xx + fw[..., 0], yy + fw[..., 1], cv2.INTER_LINEAR)
fb = np.linalg.norm(fw + bw_at, axis=2)
# confidence: textured, consistent both ways, inside the close-up, and where content matches
grad = cv2.GaussianBlur(np.abs(cv2.Laplacian(ga.astype(np.float32), cv2.CV_32F)), (0, 0), 6)
lw = cv2.GaussianBlur(cuw.astype(np.float32), (0, 0), 30); lu = cv2.GaussianBlur(st.astype(np.float32), (0, 0), 30)
same = np.abs(lw - lu).max(2) < 28
conf = (fb < 1.0 * K) & (grad > 6) & (cv2.erode(valid, np.ones((41, 41), np.uint8)) > 0) & same
off = np.linalg.norm(fw, axis=2) / K  # in main-still pixels
np.save('placement_offset.npy', np.where(conf, off, np.nan).astype(np.float32))
np.save('placement_flow.npy', (fw / K).astype(np.float32))
v = off[conf]
print(f'shift_in={shift} confident share {conf.mean():.2f} median {np.median(v):.2f} p90 {np.percentile(v,90):.2f} share>2px {(v>2).mean():.2f} mean_dx {np.median(fw[...,0][conf])/K:+.2f} mean_dy {np.median(fw[...,1][conf])/K:+.2f}')
cv2.imwrite('placement_still.jpg', st); cv2.imwrite('placement_closeup.jpg', cub)
