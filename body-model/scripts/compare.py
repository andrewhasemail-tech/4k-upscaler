import json,sys,statistics as st
P=json.load(open(sys.argv[1])); M=json.load(open(sys.argv[2]))
def kind(n):
    for k in("front","threequarter","profile","back"):
        if k in n: return k
# which photo views count for which metric (knees only trustworthy in shorts views; hands from front/3q)
RULE={"thigh":lambda n:"_c_" in n,"shin":lambda n:"_c_" in n,"hand":lambda n:kind(n) in("front","threequarter")}
keys=["eye_mouth","shoulder_w","hip_w","sh_to_hip_v","hip_to_heel_v","upper_arm","forearm","thigh","shin","foot","hand"]
res={}
for k in keys:
    pv=[v[k] for n,v in P.items() if v and k in v and RULE.get(k,lambda n:True)(n)]
    mv=[v[k] for n,v in M.items() if v and k in v and (k!='hand' or kind(n) in ('front','threequarter'))]
    if not pv or not mv: continue
    p,m=st.median(pv),st.median(mv); sd=st.pstdev(pv)/p*100 if len(pv)>1 else 0
    res[k]=(p,m,(m/p-1)*100,sd)
    print(f"{k:14s} photo {p:.4f} (±{sd:4.1f}%)  model {m:.4f}  diff {(m/p-1)*100:+5.1f}%")
json.dump(res,open(sys.argv[2].replace('.json','_cmp.json'),'w'))
