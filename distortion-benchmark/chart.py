import json, glob, numpy as np, matplotlib
matplotlib.use('Agg'); import matplotlib.pyplot as plt
R = {p.split('/')[-1][:-5]: json.load(open(p)) for p in glob.glob('results/*.json') if 'calib' not in p}
fig, ax = plt.subplots(figsize=(7.2, 4.4), dpi=200)
for s in ['top', 'right']: ax.spines[s].set_visible(False)
for s in ['left', 'bottom']: ax.spines[s].set_color('#bbbbbb')
ax.tick_params(colors='#666666', labelsize=9)
ax.grid(axis='y', color='#eeeeee', lw=0.8); ax.set_axisbelow(True)
real = [k for k in R if k.startswith('real_')]
for k in real:
    ser = np.array(R[k]['detail_series']); t = ser[:, 0] - ser[0, 0]; v = ser[:, 1] / R[k]['detail_start'] * 100
    ax.plot(t, v, color='#b5b5b5', lw=1.2, zorder=1)
ax.text(4.6, 124, 'Real 4K footage (12 clips)', color='#666666', fontsize=9, va='center')
ours = [('ours_house_pushin', 'House push-in', '#257de0'),
        ('ours_house_pushin_two_stills', 'House push-in, two stills', '#f47230')]
ends = []
for k, lab, c in ours:
    ser = np.array(R[k]['detail_series']); t = ser[:, 0] - ser[0, 0]; v = ser[:, 1] / R[k]['detail_start'] * 100
    ax.plot(t, v, color=c, lw=2.2, zorder=3)
    ends.append((t[-1], v[-1], lab, c))
off = {'House push-in': -4, 'House push-in, two stills': 4, 'Seedance zoom, upscaled': 0}
for t, v, lab, c in ends:
    ax.text(t + 0.08, v + off[lab], lab, color='#191919', fontsize=9, va='center')
    ax.plot([t], [v], 'o', color=c, ms=5, zorder=4)
ax.axhline(100, color='#888888', lw=0.8, ls=(0, (3, 3)))
ax.set_xlim(0, 6.2); ax.set_ylim(0, 130)
ax.set_xlabel('Seconds into the shot', color='#666666', fontsize=9)
ax.set_ylabel('Fine detail, % of the first frame', color='#666666', fontsize=9)
ax.set_title('Real footage keeps its fine detail as the camera moves.\nOur push-ins lose about a third of it every second.', loc='left', fontsize=11, color='#191919')
plt.tight_layout(); plt.savefig('viz/chart_detail_over_time.png'); print('ok')
