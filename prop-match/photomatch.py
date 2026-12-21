"""Photo match benchmark: how close is a rendered object to the same object in a reference photo?

Measures, per object (photo region vs render region):
  colour      median CIEDE2000 difference and colour-distribution distance, after matching
              exposure/white balance on a neutral reference surface (e.g. a wall)
  texture     detail contrast, texture scale (which spatial frequencies carry the detail),
              grain direction, and DISTS (a texture-tolerant perceptual similarity, 0 = same)
  gloss       share of the surface in highlights and how bright the highlights are
  shading     how brightness changes across the object: light direction from surface normals
              (needs a normal map from the renderer) and falloff across the object in image space
  shadow      contact shadow depth on the floor next to the object (needs a floor mask)
  silhouette  mask overlap (IoU) and edge agreement, only when photo and render share one camera

Every metric gets a status (pass / close / fail) against thresholds set from two AI renders of the
same room (the furnished and the empty photo), which is our yardstick for "the same material,
drawn twice". Each failed metric comes with a concrete correction (e.g. "albedo x0.82 in red").
"""
import json, math
import numpy as np
from PIL import Image
from scipy import ndimage as ndi
from skimage import color as skcolor
from skimage.morphology import binary_erosion, disk

# ---------- io helpers ----------
def load_rgb(path, size=None):
    im = Image.open(path).convert('RGB')
    if size and im.size != tuple(size):
        im = im.resize(tuple(size), Image.LANCZOS)
    return np.asarray(im)

def load_mask(path, size=None, thresh=127):
    im = Image.open(path).convert('L')
    if size and im.size != tuple(size):
        im = im.resize(tuple(size), Image.NEAREST)
    return np.asarray(im) > thresh

def srgb_to_lin(u8):
    x = u8.astype(np.float32) / 255.0
    return np.where(x <= 0.04045, x / 12.92, ((x + 0.055) / 1.055) ** 2.4)

def lin_to_srgb(x):
    x = np.clip(x, 0, 1)
    return np.where(x <= 0.0031308, 12.92 * x, 1.055 * np.power(x, 1 / 2.4) - 0.055)

def lum(lin):
    return lin @ np.array([0.2126, 0.7152, 0.0722], np.float32)

def bbox(mask, pad=0):
    ys, xs = np.nonzero(mask)
    y0, y1, x0, x1 = ys.min(), ys.max() + 1, xs.min(), xs.max() + 1
    h, w = mask.shape
    return max(0, y0 - pad), min(h, y1 + pad), max(0, x0 - pad), min(w, x1 + pad)

def masked_blur(img, mask, sigma):
    """Gaussian blur that only averages pixels inside mask (normalised convolution)."""
    m = mask.astype(np.float32)
    num = ndi.gaussian_filter(img * m, sigma)
    den = ndi.gaussian_filter(m, sigma)
    return num / np.maximum(den, 1e-6)

def robust_std(v):
    med = np.median(v)
    return 1.4826 * np.median(np.abs(v - med))

# ---------- thresholds ----------
# (pass, close): a value <= pass is "pass", <= close is "close", otherwise "fail".
# Calibrated in calibrate() from the furnished vs empty photo (same room drawn twice by the AI):
# walls and floor there score dE00 1.5-3.5, detail ratio 0.8-1.25, scale ratio 0.85-1.2.
THRESH = {
    'colour_dE00':        (3.0, 6.0),     # median colour, after exposure match on the neutral surface
    'colour_spread_dE':   (3.0, 6.0),     # distribution distance (Lab, 1D Wasserstein, averaged)
    'detail_ratio_log2':  (0.35, 0.8),    # |log2(render detail / photo detail)|  (0.35 = x1.27)
    'scale_ratio_log2':   (0.3, 0.7),     # |log2(render texture scale / photo texture scale)|
    'band_profile_L1':    (0.25, 0.45),
    'visible_texture_log2': (0.35, 0.8),  # worst |log2| energy ratio over the 1.4-5.6 px bands (calibration: <= 0.25)   # how the detail is spread over fine..coarse bands
    'grain_dir_deg':      (15, 35),
    'orientation_dist':   (0.2, 0.35),    # 0.5*L1 between local line-orientation histograms       # dominant grain direction difference (only if both are directional)
    'dists':              (0.22, 0.32),   # DISTS on masked crops
    'highlight_frac_diff':(0.02, 0.06),   # |share of surface in highlights| difference
    'highlight_peak_log2':(0.35, 0.8),    # highlight brightness / median brightness, log2 ratio diff
    'light_dir_deg':      (25, 45),       # shading light-direction difference (normals)
    'shading_contrast_log2': (0.4, 0.9),  # directional/ambient ratio difference
    'falloff_diff':       (0.3, 0.6),     # brightness falloff across the object (fraction per object size)
    'contact_shadow_diff':(0.06, 0.15),   # floor brightness ratio next to object vs farther away
    'silhouette_iou':     (0.10, 0.25),   # 1 - IoU
    'blur_diff_px':       (0.6, 1.2),     # edge blur difference (defocus / softness), px at scoring size
    'exposure_stops':     (0.25, 0.6),    # |overall exposure offset| on the neutral surface, in stops
    'white_balance_cast': (0.05, 0.12),   # max |log2| spread between R,G,B gains
}
WEIGHTS = {'colour': 0.30, 'texture': 0.30, 'gloss': 0.10, 'shading': 0.15, 'shadow': 0.05, 'silhouette': 0.10}

def status(name, v):
    if v is None or (isinstance(v, float) and math.isnan(v)):
        return 'n/a'
    p, c = THRESH[name]
    return 'pass' if v <= p else ('close' if v <= c else 'fail')

def subscore(name, v):
    """0..100: 100 at zero error, 70 at the pass threshold, ~40 at the close threshold."""
    if v is None or (isinstance(v, float) and math.isnan(v)):
        return None
    p, c = THRESH[name]
    if v <= p:
        return 100 - 30 * v / p
    return max(0.0, 70 - 30 * (v - p) / (c - p))

# ---------- exposure / white balance ----------
def neutral_gains(photo_lin, render_lin, pn_mask, rn_mask):
    """Per-channel gain that makes the render's neutral surface match the photo's (linear light)."""
    p = np.median(photo_lin[pn_mask], axis=0)
    r = np.median(render_lin[rn_mask], axis=0)
    g = p / np.maximum(r, 1e-6)
    return g

# ---------- colour ----------
def colour_metrics(p_lin, r_lin, pm, rm):
    p_lab = skcolor.rgb2lab(lin_to_srgb(p_lin[pm])[None])[0]
    r_lab = skcolor.rgb2lab(lin_to_srgb(r_lin[rm])[None])[0]
    pmed, rmed = np.median(p_lab, 0), np.median(r_lab, 0)
    dE = float(skcolor.deltaE_ciede2000(pmed[None], rmed[None])[0])
    q = np.linspace(0.02, 0.98, 49)
    w = float(np.mean([np.mean(np.abs(np.quantile(p_lab[:, i], q) - np.quantile(r_lab[:, i], q))) for i in range(3)]))
    # albedo correction in linear RGB (what to multiply the render's base colour by)
    corr = np.median(p_lin[pm], 0) / np.maximum(np.median(r_lin[rm], 0), 1e-6)
    d = rmed - pmed
    words = []
    if abs(d[0]) > 2: words.append(f"{'lighter' if d[0] > 0 else 'darker'} by {abs(d[0]):.0f} L")
    if abs(d[1]) > 2: words.append(f"{'redder' if d[1] > 0 else 'greener'} by {abs(d[1]):.0f}")
    if abs(d[2]) > 2: words.append(f"{'yellower' if d[2] > 0 else 'bluer'} by {abs(d[2]):.0f}")
    return {
        'photo_Lab': [round(float(x), 1) for x in pmed], 'render_Lab': [round(float(x), 1) for x in rmed],
        'colour_dE00': round(dE, 2), 'colour_spread_dE': round(w, 2),
        'albedo_multiplier_rgb': [round(float(x), 3) for x in corr],
        'colour_note': ('render is ' + ', '.join(words)) if words else 'colour matches',
    }

# ---------- focus / bokeh ----------
def blur_sigma(L, mask):
    """Estimate defocus blur (Gaussian sigma, px) at the object's strong edges by the re-blur method:
    blurring an already-blurred edge changes its gradient less. For an edge blurred by s, re-blurred
    by s0: ratio = |grad| / |grad reblurred| = sqrt(s^2 + s0^2) / s  ->  s = s0 / sqrt(ratio^2 - 1).
    Returns median over strong edge pixels inside the mask (None if too few edges)."""
    s0 = 1.5
    inner = binary_erosion(mask, disk(2)) if mask.sum() > 2000 else mask
    logL = np.log(np.maximum(L, 1e-4))
    g1 = np.hypot(ndi.sobel(logL, 0), ndi.sobel(logL, 1))
    b = ndi.gaussian_filter(logL, s0)
    g2 = np.hypot(ndi.sobel(b, 0), ndi.sobel(b, 1))
    # strong edges: local maxima of gradient, top 10% inside the object
    v = g1[inner]
    if v.size < 100: return None
    thr = np.quantile(v, 0.9)
    peak = (g1 == ndi.maximum_filter(g1, 3)) & (g1 > thr) & inner
    if peak.sum() < 15: return None
    ratio = g1[peak] / np.maximum(g2[peak], 1e-6)
    ratio = ratio[ratio > 1.02]
    if ratio.size < 10: return float("inf")
    sig = s0 / np.sqrt(ratio ** 2 - 1)
    return float(np.median(np.clip(sig, 0, 20)))

def focus_metrics(p_lin, r_lin, pm, rm):
    sp = blur_sigma(lum(p_lin), pm); sr = blur_sigma(lum(r_lin), rm)
    out = {'photo_blur_px': None if sp is None else round(sp, 2), 'render_blur_px': None if sr is None else round(sr, 2)}
    if sp is None or sr is None:
        return out, 0.0
    d = sp - sr
    out['blur_diff_px'] = round(abs(d), 2)
    extra = 0.0
    if d > 0.6:
        extra = math.sqrt(max(sp ** 2 - sr ** 2, 0))
        out['focus_note'] = (f'photo is out of focus here (edge blur {sp:.1f} px vs render {sr:.1f} px): intentional depth of field / bokeh, '
                             f'add matching DOF to the render; texture was compared after blurring the render by {extra:.1f} px')
    elif d < -0.6:
        out['focus_note'] = f'render is softer than the photo (edge blur {sr:.1f} vs {sp:.1f} px): reduce DOF / denoise blur / raise texture resolution'
    return out, extra

# ---------- texture ----------
SIGMAS = [0.7, 1.4, 2.8, 5.6, 11.2]

def texture_stats(L, mask, scale=1.0):
    """L: luminance 0..1 (linear). scale: resample factor so that both images have the same pixels
    per object size (1.0 when photo and render come from the same camera)."""
    y0, y1, x0, x1 = bbox(mask, 4)
    L = L[y0:y1, x0:x1]; m = mask[y0:y1, x0:x1]
    if scale != 1.0:
        L = ndi.zoom(L, scale, order=1); m = ndi.zoom(m.astype(np.float32), scale, order=1) > 0.5
    logL = np.log(np.maximum(L, 1e-4))
    # stay well away from the mask edge: trim, window frames and contact shadows at the border
    # would otherwise count as texture
    er = int(np.clip(0.025 * math.sqrt(m.sum()), 3, 12))
    inner = binary_erosion(m, disk(er)) if m.sum() > 400 else m
    if inner.sum() < 200: inner = binary_erosion(m, disk(3))
    # remove shading: subtract a wide masked blur (object-size dependent)
    size = math.sqrt(m.sum())
    # shading is removed with a blur that is wide relative to the texture bands but narrow enough
    # that window falloff and soft shadow bands don't count as texture
    base = masked_blur(logL, m, float(np.clip(size / 12, 4.0, 14.0)))
    hp = logL - base
    detail = robust_std(hp[inner])
    # band energies (difference of Gaussians on the log image), masked
    bands = []
    prev = masked_blur(logL, m, 0.35)
    for s in SIGMAS:
        cur = masked_blur(logL, m, s)
        dog = prev - cur
        e = robust_std(dog[binary_erosion(inner, disk(int(min(2 * s, 6))))]) if inner.sum() > 50 else 0.0
        bands.append(e); prev = cur
    bands = np.array(bands) + 1e-6
    prof = bands / bands.sum()
    centroid = float(np.sum(prof * np.log2(SIGMAS)))
    # grain direction: structure tensor at medium scale
    gy = ndi.gaussian_filter(logL, 1.0, order=(1, 0)); gx = ndi.gaussian_filter(logL, 1.0, order=(0, 1))
    J11 = masked_blur(gx * gx, m, 3)[inner].mean(); J22 = masked_blur(gy * gy, m, 3)[inner].mean()
    J12 = masked_blur(gx * gy, m, 3)[inner].mean()
    ang = 0.5 * math.degrees(math.atan2(2 * J12, J11 - J22))  # dominant gradient direction
    coh = math.sqrt((J11 - J22) ** 2 + 4 * J12 ** 2) / max(J11 + J22, 1e-9)
    grain = (ang + 90) % 180  # grain runs perpendicular to the gradient
    # local orientation histogram (seams / planks / grain), weighted by local structure strength.
    # Unlike one averaged angle, it keeps the spread: front-to-back planks in perspective fan out
    # around vertical, sideways planks all sit near horizontal.
    j11 = ndi.gaussian_filter(gx * gx, 2); j22 = ndi.gaussian_filter(gy * gy, 2); j12 = ndi.gaussian_filter(gx * gy, 2)
    tr_ = j11 + j22; lc = np.sqrt((j11 - j22) ** 2 + 4 * j12 ** 2) / np.maximum(tr_, 1e-12)
    th = (0.5 * np.degrees(np.arctan2(2 * j12, j11 - j22)) + 90) % 180     # line direction, 0 = horizontal
    sel = inner & (lc > 0.4)
    w = (np.sqrt(tr_) * lc)[sel]
    ohist = np.histogram(th[sel], bins=12, range=(0, 180), weights=w)[0]
    ohist = (ohist / ohist.sum()).tolist() if ohist.sum() > 0 and sel.sum() > 0.05 * inner.sum() else None
    return {'detail': float(detail), 'bands': prof.tolist(), 'bands_abs': bands.tolist(), 'orient_hist': ohist, 'centroid_log2px': centroid,
            'grain_deg': grain, 'coherence': float(coh), 'hp': hp, 'mask': m}

def texture_metrics(p_lin, r_lin, pm, rm, scale=1.0):
    tp = texture_stats(lum(p_lin), pm)
    tr = texture_stats(lum(r_lin), rm, scale)
    dr = math.log2(tr['detail'] / max(tp['detail'], 1e-6))
    sr = tr['centroid_log2px'] - tp['centroid_log2px']
    l1 = float(np.abs(np.array(tp['bands']) - np.array(tr['bands'])).sum())
    # visible-texture bands (about 1.4-5.6 px at scoring size): the finest band is mostly sensor/JPEG
    # noise and the coarsest is mostly shading, so judge "how textured does it look" on the middle ones
    bp, br = np.array(tp['bands_abs'][1:4]), np.array(tr['bands_abs'][1:4])
    bl = np.log2(np.maximum(br, 1e-6) / np.maximum(bp, 1e-6))
    mid = float(bl[np.argmax(np.abs(bl))])
    od = None
    if tp['orient_hist'] and tr['orient_hist']:
        od = 0.5 * float(np.abs(np.array(tp['orient_hist']) - np.array(tr['orient_hist'])).sum())
    gd = None
    if tp['coherence'] > 0.45 and tr['coherence'] > 0.45:
        gd = abs((tr['grain_deg'] - tp['grain_deg'] + 90) % 180 - 90)
    notes = []
    if abs(mid) > THRESH['visible_texture_log2'][0]:
        notes.append(f"visible texture (1-6 px grain/blotches) x{2**mid:.2f} of the photo's: "
                     + ('too much: smoother material, lower normal strength / texture contrast' if mid > 0 else 'too little: more grain, raise texture contrast / normal strength'))
    elif abs(dr) > THRESH['detail_ratio_log2'][0]:
        notes.append(f"texture contrast x{2**dr:.2f} of the photo's ({'too strong: lower normal/bump strength or texture contrast' if dr > 0 else 'too flat: raise normal/bump strength or texture contrast'})")
    if abs(sr) > THRESH['scale_ratio_log2'][0]:
        notes.append(f"texture pattern {2**abs(sr):.2f}x too {'coarse: shrink the texture (raise UV tiling)' if sr > 0 else 'fine: enlarge the texture (lower UV tiling)'}")
    if od is not None and od > THRESH['orientation_dist'][0]:
        hp_, hr_ = np.array(tp['orient_hist']), np.array(tr['orient_hist']); cen = np.arange(12) * 15 + 7.5
        def frac_h(h): return float(h[(cen < 30) | (cen > 150)].sum())
        notes.append(f"lines/planks run differently (orientation mismatch {od:.2f}; near-horizontal share photo {frac_h(hp_):.0%} vs render {frac_h(hr_):.0%}): rotate the texture 90 deg or fix its direction")
    elif gd is not None and gd > THRESH['grain_dir_deg'][0]:
        notes.append(f"grain direction off by {gd:.0f} deg (photo {tp['grain_deg']:.0f}, render {tr['grain_deg']:.0f}): rotate the texture")
    return {
        'photo_detail': round(tp['detail'], 4), 'render_detail': round(tr['detail'], 4),
        'detail_ratio': round(2 ** dr, 3), 'detail_ratio_log2': round(abs(dr), 3),
        'scale_ratio': round(2 ** sr, 3), 'scale_ratio_log2': round(abs(sr), 3),
        'band_profile_L1': round(l1, 3),
        'photo_visible_texture': round(float(np.mean(tp['bands_abs'][1:4])), 5), 'render_visible_texture': round(float(np.mean(tr['bands_abs'][1:4])), 5),
        'visible_texture_ratio': round(2 ** mid, 3), 'visible_texture_log2': round(abs(mid), 3), '_mid_sign': mid,
        'photo_grain_deg': round(tp['grain_deg'], 1), 'render_grain_deg': round(tr['grain_deg'], 1),
        'photo_directional': round(tp['coherence'], 2), 'render_directional': round(tr['coherence'], 2),
        'grain_dir_deg': None if gd is None else round(gd, 1),
        'orientation_dist': None if od is None else round(od, 3),
        'photo_orient_hist': tp['orient_hist'], 'render_orient_hist': tr['orient_hist'],
        'texture_note': '; '.join(notes) if notes else 'texture matches',
        '_hp': (tp['hp'], tp['mask'], tr['hp'], tr['mask']),
    }

# ---------- perceptual (DISTS) ----------
_dists = None
def _make_dists(piq):
    """piq.DISTS needs torchvision's VGG16 weights; if download.pytorch.org is blocked, load the
    identical weights from the Hugging Face copy (timm/vgg16.tv_in1k)."""
    try:
        return piq.DISTS(reduction='none')
    except Exception:
        pass
    try:
        import torchvision, piq.perceptual as pp
        from huggingface_hub import hf_hub_download
        from safetensors.torch import load_file
        sd = load_file(hf_hub_download('timm/vgg16.tv_in1k', 'model.safetensors'))
        def vgg16_hf(pretrained=False, progress=False, **kw):
            m = torchvision.models.vgg16(weights=None)
            m.features.load_state_dict({k[9:]: v for k, v in sd.items() if k.startswith('features.')})
            return m
        pp.vgg16 = vgg16_hf
        return piq.DISTS(reduction='none')
    except Exception as e:
        print('DISTS unavailable:', e)
        return None

def dists_score(p_u8, r_u8, pm, rm, size=256):
    global _dists
    try:
        import torch, piq
    except Exception:
        return None
    if _dists is None:
        _dists = _make_dists(piq)
        if _dists is None:
            return None
    def crop(u8, m):
        y0, y1, x0, x1 = bbox(m, 2)
        c = u8[y0:y1, x0:x1].astype(np.float32).copy(); mm = m[y0:y1, x0:x1]
        c[~mm] = np.median(c[mm], 0)   # fill background with the object's own median colour
        t = torch.from_numpy(c / 255).permute(2, 0, 1)[None]
        return torch.nn.functional.interpolate(t, size=(size, size), mode='bilinear', align_corners=False, antialias=True)
    with torch.no_grad():
        return float(_dists(crop(p_u8, pm), crop(r_u8, rm))[0])

# ---------- gloss ----------
def gloss_stats(L, mask):
    """Highlight area = share of the object brighter than 1.6x its own median (catches both sharp
    glints and broad sheen / smeared reflections); peak = 99.5th percentile / median."""
    inner = binary_erosion(mask, disk(2)) if mask.sum() > 200 else mask
    v = ndi.gaussian_filter(L, 1.0)[inner]; med = max(np.median(v), 1e-4)
    return float(np.mean(v > 1.6 * med)), float(np.quantile(v, 0.995) / med)

def gloss_metrics(p_lin, r_lin, pm, rm):
    pf, pp = gloss_stats(lum(p_lin), pm); rf, rp = gloss_stats(lum(r_lin), rm)
    df = rf - pf; dp = math.log2(rp / pp)
    # one verdict from both numbers, area first (it is what the eye reads as "shiny floor")
    shiny = df > 0 if abs(df) > THRESH['highlight_frac_diff'][0] else dp > 0
    bad = abs(df) > THRESH['highlight_frac_diff'][0] or abs(dp) > THRESH['highlight_peak_log2'][0]
    note = ('too shiny: raise roughness' if shiny else 'too matte: lower roughness / raise specular') if bad else 'gloss matches'
    return {'photo_highlight_frac': round(pf, 4), 'render_highlight_frac': round(rf, 4),
            'highlight_frac_diff': round(abs(df), 4), 'photo_highlight_peak': round(pp, 2),
            'render_highlight_peak': round(rp, 2), 'highlight_peak_log2': round(abs(dp), 3),
            'gloss_note': note}

# ---------- shading / lighting ----------
def sh1_fit(L, normals, mask):
    """Fit L = a + b.n (first-order spherical harmonics) on the object. Returns (dir, contrast) or None
    if the surface normals don't vary enough to tell the light direction."""
    n = normals[mask]; y = np.log(np.maximum(L[mask], 1e-4))
    y = y - np.median(y)
    if len(y) < 200:
        return None
    cov = np.cov(n.T)
    ev = np.linalg.eigvalsh(cov)
    if ev[-2] < 0.02:      # at most one direction of normal variation: planar-ish object
        return None
    X = np.hstack([np.ones((len(n), 1)), n])
    coef, *_ = np.linalg.lstsq(X, y, rcond=None)
    b = coef[1:]
    mag = float(np.linalg.norm(b))
    return b / max(mag, 1e-9), mag

def falloff(L, mask):
    """Brightness gradient across the object in image space: fit log L = a + gx*x + gy*y with x,y in
    units of object size. Returns (gx, gy)."""
    ys, xs = np.nonzero(mask)
    s = math.sqrt(mask.sum())
    y = np.log(np.maximum(L[mask], 1e-4))
    X = np.stack([np.ones_like(xs, dtype=np.float32), (xs - xs.mean()) / s, (ys - ys.mean()) / s], 1)
    coef, *_ = np.linalg.lstsq(X, y, rcond=None)
    return float(coef[1]), float(coef[2])

def shading_metrics(p_lin, r_lin, pm, rm, p_norm=None, r_norm=None):
    out = {}
    Lp, Lr = lum(p_lin), lum(r_lin)
    if p_norm is not None and r_norm is not None:
        fp = sh1_fit(Lp, p_norm, pm); fr = sh1_fit(Lr, r_norm, rm)
        if fp and fr:
            ang = math.degrees(math.acos(float(np.clip(np.dot(fp[0], fr[0]), -1, 1))))
            out.update({'photo_light_dir': [round(float(x), 2) for x in fp[0]],
                        'render_light_dir': [round(float(x), 2) for x in fr[0]],
                        'light_dir_deg': round(ang, 1),
                        'photo_shading_contrast': round(fp[1], 3), 'render_shading_contrast': round(fr[1], 3),
                        'shading_contrast_log2': round(abs(math.log2(fr[1] / max(fp[1], 1e-6))), 3)})
    gp = falloff(Lp, pm); gr = falloff(Lr, rm)
    out.update({'photo_falloff_xy': [round(v, 3) for v in gp], 'render_falloff_xy': [round(v, 3) for v in gr],
                'falloff_diff': round(math.hypot(gr[0] - gp[0], gr[1] - gp[1]), 3)})
    notes = []
    if out.get('light_dir_deg') and out['light_dir_deg'] > THRESH['light_dir_deg'][0]:
        notes.append(f"light hits it from a different side ({out['light_dir_deg']:.0f} deg off): check light positions / this object's orientation")
    if out.get('shading_contrast_log2') and out['shading_contrast_log2'] > THRESH['shading_contrast_log2'][0]:
        notes.append('shading too ' + ('hard: more fill / softer key' if out['render_shading_contrast'] > out['photo_shading_contrast'] else 'flat: stronger key light / less fill'))
    if out['falloff_diff'] > THRESH['falloff_diff'][0]:
        notes.append(f"brightness falls off differently across it (photo {gp[0]:+.2f},{gp[1]:+.2f} vs render {gr[0]:+.2f},{gr[1]:+.2f} per object size, x right / y down)")
    out['shading_note'] = '; '.join(notes) if notes else 'shading matches'
    return out

def contact_shadow(L, obj, floor, px):
    """Median floor brightness in a band right next to the object / in a band farther away."""
    near = ndi.binary_dilation(obj, iterations=px) & floor & ~obj
    far = ndi.binary_dilation(obj, iterations=4 * px) & ~ndi.binary_dilation(obj, iterations=2 * px) & floor
    if near.sum() < 50 or far.sum() < 50:
        return None
    return float(np.median(L[near]) / np.median(L[far]))

def shadow_metrics(p_lin, r_lin, pm, rm, pfloor, rfloor):
    px = max(3, int(0.03 * math.sqrt(pm.sum())))
    sp = contact_shadow(lum(p_lin), pm, pfloor, px); sr = contact_shadow(lum(r_lin), rm, rfloor, px)
    if sp is None or sr is None:
        return {}
    d = sr - sp
    return {'photo_contact_shadow': round(sp, 3), 'render_contact_shadow': round(sr, 3),
            'contact_shadow_diff': round(abs(d), 3),
            'shadow_note': 'contact shadow matches' if abs(d) <= THRESH['contact_shadow_diff'][0] else
                           ('render shadow too weak: add AO / contact shadows' if d > 0 else 'render shadow too dark')}

# ---------- silhouette ----------
def silhouette_metrics(pm, rm):
    inter = (pm & rm).sum(); uni = (pm | rm).sum()
    iou = inter / max(uni, 1)
    return {'silhouette_iou': round(float(1 - iou), 3), 'iou': round(float(iou), 3)}

# ---------- one object ----------
def score_object(photo_u8, render_u8, pm, rm, *, pn=None, rn=None, p_normals=None, r_normals=None,
                 pfloor=None, rfloor=None, same_view=True, use_dists=True, outline=True, scale=None):
    """photo_u8, render_u8: HxWx3 uint8 (render may be any size if same_view=False).
    pm, rm: object masks. pn, rn: neutral reference masks (exposure/WB match). p_normals/r_normals:
    HxWx3 world normals (for the photo, pass the render's normals when same_view).
    pfloor/rfloor: floor masks for the contact-shadow check."""
    p_lin = srgb_to_lin(photo_u8); r_lin = srgb_to_lin(render_u8)
    res = {}
    if pn is not None and rn is not None:
        g = neutral_gains(p_lin, r_lin, pn, rn)
        res['exposure_match_gain_rgb'] = [round(float(x), 3) for x in g]
        res['exposure_offset_stops'] = round(float(math.log2(np.mean(g))), 2)
        res['exposure_stops'] = abs(res['exposure_offset_stops'])
        lg = np.log2(g); res['white_balance_cast'] = round(float(lg.max() - lg.min()), 3)
        if res['exposure_stops'] > THRESH['exposure_stops'][0] or res['white_balance_cast'] > THRESH['white_balance_cast'][0]:
            res['exposure_note'] = (f"whole render is {'over' if g.mean() < 1 else 'under'}exposed by {res['exposure_stops']:.2f} stops"
                                    + (f", {'too cool/blue: warm the lights' if g[2] < g[0] else 'too warm/yellow: cool the lights'} (gains R,G,B {g[0]:.2f},{g[1]:.2f},{g[2]:.2f})" if res['white_balance_cast'] > THRESH['white_balance_cast'][0] else '')
                                    + ' on the neutral surface: fix exposure / light intensity, not materials')
        r_lin_n = r_lin * g
    else:
        r_lin_n = r_lin
    pmi = binary_erosion(pm, disk(2)) if pm.sum() > 400 else pm
    rmi = binary_erosion(rm, disk(2)) if rm.sum() > 400 else rm
    if scale is None:
        scale = 1.0 if same_view else math.sqrt(pm.sum() / max(rm.sum(), 1))
    res.update(colour_metrics(p_lin, r_lin_n, pmi, rmi))
    if pn is not None:
        raw = colour_metrics(p_lin, r_lin, pmi, rmi)
        res['colour_dE00_before_exposure_match'] = raw['colour_dE00']
    fm, extra = focus_metrics(p_lin, r_lin_n, pmi, rmi)
    res.update(fm)
    r_tex = r_lin_n
    if extra > 0:   # photo deliberately defocused here: compare texture against an equally blurred render
        r_tex = np.dstack([ndi.gaussian_filter(r_lin_n[..., c], extra) for c in range(3)])
    res.update(texture_metrics(p_lin, r_tex, pmi, rmi, scale))
    if use_dists:
        r_u8n = (lin_to_srgb(r_lin_n) * 255 + 0.5).astype(np.uint8)
        d = dists_score(photo_u8, r_u8n, pmi, rmi)
        if d is not None: res['dists'] = round(d, 4)
    res.update(gloss_metrics(p_lin, r_lin_n, pmi, rmi))
    res.update(shading_metrics(p_lin, r_lin_n, pmi, rmi, p_normals if same_view else None, r_normals if same_view else None))
    if pfloor is not None and rfloor is not None:
        res.update(shadow_metrics(p_lin, r_lin_n, pm, rm, pfloor, rfloor))
    if same_view and outline:
        res.update(silhouette_metrics(pm, rm))
    # statuses and overall
    groups = {'colour': ['colour_dE00', 'colour_spread_dE'],
              'texture': ['visible_texture_log2', 'detail_ratio_log2', 'scale_ratio_log2', 'band_profile_L1', 'grain_dir_deg', 'orientation_dist', 'dists', 'blur_diff_px'],
              'gloss': ['highlight_frac_diff', 'highlight_peak_log2'],
              'shading': ['light_dir_deg', 'shading_contrast_log2', 'falloff_diff', 'exposure_stops', 'white_balance_cast'],
              'shadow': ['contact_shadow_diff'], 'silhouette': ['silhouette_iou']}
    st = {}; gs = {}
    for gname, keys in groups.items():
        subs = []
        for k in keys:
            if k in res and res[k] is not None:
                st[k] = status(k, res[k]); s = subscore(k, res[k])
                if s is not None: subs.append(s)
        if subs: gs[gname] = round(float(np.mean(subs)), 1)
    res['status'] = st; res['group_scores'] = gs
    wsum = sum(WEIGHTS[g] for g in gs)
    res['overall'] = round(sum(WEIGHTS[g] * s for g, s in gs.items()) / wsum, 1) if wsum else None
    res['verdict'] = ('match' if all(v != 'fail' for v in st.values()) and sum(v == 'close' for v in st.values()) <= 2
                      else 'needs work')
    res['fixes'] = [res[k] for k in ('exposure_note', 'focus_note', 'colour_note', 'texture_note', 'gloss_note', 'shading_note', 'shadow_note')
                    if k in res and not res[k].endswith('matches')]
    return res

# ---------- lighting across objects ----------
def lighting_consistency(results):
    """Compare lighting between objects: in the photo all objects share one light, so the render
    should reproduce each object's brightness relative to the others and its light direction."""
    names = [n for n, r in results.items() if 'photo_Lab' in r]
    rows = []
    # relative brightness: object L vs the median over objects, photo vs render
    pL = np.array([results[n]['photo_Lab'][0] for n in names]); rL = np.array([results[n]['render_Lab'][0] for n in names])
    pref, rref = np.median(pL), np.median(rL)
    for i, n in enumerate(names):
        r = results[n]
        rows.append({'object': n, 'photo_L_vs_scene': round(float(pL[i] - pref), 1),
                     'render_L_vs_scene': round(float(rL[i] - rref), 1),
                     'relative_brightness_error_L': round(float((rL[i] - rref) - (pL[i] - pref)), 1),
                     'light_dir_deg': r.get('light_dir_deg'), 'falloff_diff': r.get('falloff_diff'),
                     'contact_shadow_diff': r.get('contact_shadow_diff')})
    # one shared light direction?  average photo vs render directions over objects with a fit
    dp = [np.array(results[n]['photo_light_dir']) for n in names if 'photo_light_dir' in results[n]]
    dr = [np.array(results[n]['render_light_dir']) for n in names if 'render_light_dir' in results[n]]
    summary = {}
    if dp:
        mp = np.mean(dp, 0); mr = np.mean(dr, 0)
        summary['photo_key_light_dir'] = [round(float(x), 2) for x in mp / np.linalg.norm(mp)]
        summary['render_key_light_dir'] = [round(float(x), 2) for x in mr / np.linalg.norm(mr)]
        summary['key_light_dir_deg'] = round(math.degrees(math.acos(float(np.clip(np.dot(mp, mr) / np.linalg.norm(mp) / np.linalg.norm(mr), -1, 1)))), 1)
    if 'key_light_dir_deg' in summary:
        summary['key_light_status'] = 'pass' if summary['key_light_dir_deg'] <= 30 else 'fail: move/aim the key light (windows) toward the photo direction'
    errs = [abs(r['relative_brightness_error_L']) for r in rows]
    summary['relative_brightness_error_L_median'] = round(float(np.median(errs)), 1) if errs else None
    summary['worst_object'] = rows[int(np.argmax(errs))]['object'] if errs else None
    return {'per_object': rows, 'summary': summary}
