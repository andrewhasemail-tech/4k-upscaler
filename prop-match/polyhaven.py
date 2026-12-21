"""Find and download Poly Haven (CC0) PBR texture sets for the match loop.
usage: python3 polyhaven.py search wood floor        -> lists matching texture ids
       python3 polyhaven.py get out_dir id1 id2 ... [--res 2k] -> downloads diffuse/normal(GL)/roughness jpgs,
                                                       prints candidate JSON for object_loop.py
Poly Haven asks API clients to send a descriptive User-Agent."""
import json, os, sys, subprocess
UA = 'photomatch-bench/1.0'
def fetch_json(url):
    return json.loads(subprocess.run(['curl', '-sf', '-A', UA, url], check=True, capture_output=True).stdout)
def search(words):
    a = fetch_json('https://api.polyhaven.com/assets?t=textures')
    words = [w.lower() for w in words]
    hits = []
    for k, v in a.items():
        text = ' '.join([k, v.get('name', '')] + v.get('tags', []) + v.get('categories', [])).lower()
        if all(w in text for w in words):
            hits.append((v.get('download_count', 0), k, v.get('name')))
    for n, k, name in sorted(hits, reverse=True):
        print(f'{k:32s} {name}  ({n} downloads)')
def get(out, ids, res='2k'):
    os.makedirs(out, exist_ok=True); cands = []
    for i in ids:
        f = fetch_json(f'https://api.polyhaven.com/files/{i}'); c = {'name': i}
        for key, role in (('diffuse', 'diffuse'), ('nor_gl', 'normal'), ('rough', 'rough')):
            k = next((x for x in f if x.lower() == key), None)
            if not k: continue
            url = f[k][res]['jpg']['url']; p = os.path.join(out, f'{i}_{key}_{res}.jpg')
            if not os.path.exists(p):
                subprocess.run(['curl', '-sf', '-A', UA, '-o', p, url], check=True)
            c[role] = os.path.abspath(p)
        cands.append(c)
    print(json.dumps(cands, indent=1))
if __name__ == '__main__':
    if sys.argv[1] == 'search': search(sys.argv[2:])
    else:
        args = sys.argv[3:]; res = '2k'
        if '--res' in args: res = args[args.index('--res') + 1]; args = [a for a in args if a not in ('--res', res)]
        get(sys.argv[2], args, res)
