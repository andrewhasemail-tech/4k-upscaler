"""Side-by-side contact sheet and a markdown report for bench_scene / score_pair."""
import numpy as np
from PIL import Image, ImageDraw, ImageFont
import photomatch as pmatch

def _font(sz):
    for f in ('/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf', 'DejaVuSans.ttf'):
        try: return ImageFont.truetype(f, sz)
        except Exception: pass
    return ImageFont.load_default()

def _crop(u8, m, size, fill=None):
    y0, y1, x0, x1 = pmatch.bbox(m, 6)
    c = u8[y0:y1, x0:x1].copy()
    if fill is not None:
        mm = m[y0:y1, x0:x1]; c[~mm] = (c[~mm] * 0.25 + np.array(fill) * 0.75).astype(np.uint8)
    im = Image.fromarray(c); im.thumbnail((size, size), Image.LANCZOS)
    canvas = Image.new('RGB', (size, size), (30, 30, 30)); canvas.paste(im, ((size - im.width) // 2, (size - im.height) // 2))
    return canvas

def _hp_img(hp, m, size):
    v = np.clip(0.5 + hp / 0.6, 0, 1); v[~m] = 0.15
    im = Image.fromarray((v * 255).astype(np.uint8)).convert('RGB'); im.thumbnail((size, size), Image.LANCZOS)
    canvas = Image.new('RGB', (size, size), (30, 30, 30)); canvas.paste(im, ((size - im.width) // 2, (size - im.height) // 2))
    return canvas

def _swatch(lab, size):
    from skimage import color as skc
    rgb = np.clip(skc.lab2rgb(np.array(lab, float)[None, None]), 0, 1)[0, 0]
    return Image.new('RGB', (size // 2, size), tuple(int(255 * x) for x in rgb))

COL = {'pass': (60, 170, 90), 'close': (220, 160, 40), 'fail': (210, 60, 60), 'n/a': (120, 120, 120)}

def contact_sheet(ctx, results, masks, pn, rn, path, S=260):
    names = [n for n in results if n in masks]
    head = 40; rowh = S + 70
    W = S * 5 + 20; H = head + rowh * len(names)
    sheet = Image.new('RGB', (W, H), (18, 18, 18)); d = ImageDraw.Draw(sheet); f = _font(16); fs = _font(13)
    for i, t in enumerate(['photo', 'render (exposure matched)', 'photo texture', 'render texture', 'colour photo | render']):
        d.text((10 + i * S, 12), t, fill=(230, 230, 230), font=f)
    gain = None
    for i, n in enumerate(names):
        r = results[n]; pm, rm, (php, phm, rhp, rhm) = masks[n]
        g = np.array(r.get('exposure_match_gain_rgb', [1, 1, 1]), np.float32)
        rn_u8 = (pmatch.lin_to_srgb(pmatch.srgb_to_lin(ctx.render) * g) * 255 + 0.5).astype(np.uint8)
        y = head + i * rowh
        sheet.paste(_crop(ctx.photo, pm, S, (30, 30, 30)), (10, y))
        sheet.paste(_crop(rn_u8, rm, S, (30, 30, 30)), (10 + S, y))
        sheet.paste(_hp_img(php, phm, S), (10 + 2 * S, y)); sheet.paste(_hp_img(rhp, rhm, S), (10 + 3 * S, y))
        sheet.paste(_swatch(r['photo_Lab'], S), (10 + 4 * S, y)); sheet.paste(_swatch(r['render_Lab'], S), (10 + 4 * S + S // 2, y))
        st = r['status']; x = 10
        d.text((x, y + S + 4), f"{n}: {r['overall']:.0f}/100  {r['verdict']}", fill=(255, 255, 255), font=f)
        x = 300
        for k, lab in [('colour_dE00', 'colour'), ('visible_texture_log2', 'grain'), ('detail_ratio_log2', 'detail'), ('scale_ratio_log2', 'scale'),
                       ('grain_dir_deg', 'grain dir'), ('dists', 'DISTS'), ('highlight_peak_log2', 'gloss'),
                       ('light_dir_deg', 'light dir'), ('falloff_diff', 'falloff'), ('contact_shadow_diff', 'shadow'),
                       ('silhouette_iou', 'outline')]:
            if k in st:
                d.rectangle([x, y + S + 6, x + 12, y + S + 18], fill=COL[st[k]]); d.text((x + 16, y + S + 4), lab, fill=(220, 220, 220), font=fs); x += 22 + 7 * len(lab) + 8
        d.text((10, y + S + 26), ('; '.join(r['fixes']) or 'no fixes needed')[:200], fill=(200, 200, 200), font=fs)
        d.text((10, y + S + 44), ('; '.join(r['fixes']))[200:400], fill=(200, 200, 200), font=fs)
    sheet.save(path, quality=90)

def write_report(out, path):
    L = ['# Photo match scores', '',
         '| Object | Overall | Verdict | Colour dE00 | Visible texture x | Detail x | Scale x | Grain off | DISTS | Gloss peak | Light dir off | Falloff | Contact shadow | Outline IoU |',
         '|---|---|---|---|---|---|---|---|---|---|---|---|---|---|']
    for n, r in out['objects'].items():
        if 'error' in r:
            L.append(f'| {n} | - | {r["error"]} |' + ' |' * 10); continue
        s = r['status']
        def c(k, v):
            return '' if k not in s else f"{v} {'✅' if s[k]=='pass' else '⚠️' if s[k]=='close' else '❌'}"
        L.append(f"| {n} | {r['overall']:.0f} | {r['verdict']} | {c('colour_dE00', r['colour_dE00'])} | "
                 f"{c('visible_texture_log2', r.get('visible_texture_ratio'))} | {c('detail_ratio_log2', r['detail_ratio'])} | {c('scale_ratio_log2', r['scale_ratio'])} | "
                 f"{c('grain_dir_deg', r.get('grain_dir_deg'))} | {c('dists', r.get('dists'))} | "
                 f"{c('highlight_peak_log2', str(r['render_highlight_peak'])+' vs '+str(r['photo_highlight_peak']))} | "
                 f"{c('light_dir_deg', r.get('light_dir_deg'))} | {c('falloff_diff', r.get('falloff_diff'))} | "
                 f"{c('contact_shadow_diff', r.get('contact_shadow_diff'))} | {c('silhouette_iou', r.get('iou'))} |")
    L += ['', '## What to fix', '']
    for n, r in out['objects'].items():
        if 'error' not in r:
            L.append(f"- **{n}**: " + ('; '.join(r['fixes']) if r['fixes'] else 'nothing') +
                     (f" (albedo x{r['albedo_multiplier_rgb']} RGB)" if r['status'].get('colour_dE00') != 'pass' else ''))
    la = out.get('lighting_across_objects')
    if la:
        L += ['', '## Lighting across objects', '',
              '| Object | Photo L vs scene | Render L vs scene | Error (L) | Light dir off (deg) | Falloff diff | Contact shadow diff |',
              '|---|---|---|---|---|---|---|']
        for row in la['per_object']:
            L.append(f"| {row['object']} | {row['photo_L_vs_scene']:+} | {row['render_L_vs_scene']:+} | {row['relative_brightness_error_L']:+} | "
                     f"{row['light_dir_deg']} | {row['falloff_diff']} | {row['contact_shadow_diff']} |")
        L += ['', f"Summary: {la['summary']}"]
    g = next((r.get('exposure_match_gain_rgb') for r in out['objects'].values() if 'exposure_match_gain_rgb' in r), None)
    if g:
        L += ['', f"Exposure/white-balance gain applied to the render before scoring (from the neutral surface): {g}"]
    open(path, 'w').write('\n'.join(L) + '\n')
