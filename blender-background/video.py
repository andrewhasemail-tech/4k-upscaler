"""python video.py RENDER_DIR SRC_DIR OUT.mp4 : original | Blender render, and below a 50/50 mix | difference x3"""
import sys, glob, os, cv2, numpy as np, subprocess
rd, sd, out = sys.argv[1:4]; tmp = out + "_frames"; os.makedirs(tmp, exist_ok=True)
for rp in sorted(glob.glob(f"{rd}/r*.png")):
    fr = int(os.path.basename(rp)[1:5]); r = cv2.imread(rp); s = cv2.imread(f"{sd}/f{fr:04d}.png")
    diff = np.clip(cv2.absdiff(r, s).astype(int) * 3, 0, 255).astype(np.uint8)
    g = np.vstack([np.hstack([s, r]), np.hstack([cv2.addWeighted(s, .5, r, .5, 0), diff])])
    for t, (x, y) in [("Seedance original", (20, 40)), ("Blender render, tracked camera", (1300, 40)), ("50/50 mix", (20, 760)), ("difference x3", (1300, 760))]:
        cv2.putText(g, t, (x, y), cv2.FONT_HERSHEY_SIMPLEX, 1.1, (0, 0, 0), 5, cv2.LINE_AA); cv2.putText(g, t, (x, y), cv2.FONT_HERSHEY_SIMPLEX, 1.1, (255, 255, 255), 2, cv2.LINE_AA)
    cv2.putText(g, f"frame {fr}", (20, 700), cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 255, 255), 2, cv2.LINE_AA)
    cv2.imwrite(f"{tmp}/g{fr:04d}.png", g)
subprocess.run(["ffmpeg", "-v", "error", "-y", "-framerate", "24", "-i", f"{tmp}/g%04d.png", "-vf", "scale=1920:-2", "-c:v", "libx264", "-crf", "20", "-pix_fmt", "yuv420p", out], check=True)
