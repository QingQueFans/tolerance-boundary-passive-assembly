"""Direction-aware sampling: sample behind the insertion axis so the tree approaches the goal from the right direction"""
import numpy as np, math, csv
WALLS=[(0.40,0.00,0.50,0.46),(0.50,0.54,0.60,1.00)]
S=np.array([0.05,0.5]); G=np.array([0.95,0.5]); ENTRY=np.array([1.0,0.0])

def hit(p):
    for x0,y0,x1,y1 in WALLS:
        if abs(p[0]-(x0+x1)/2)<abs(x1-x0)/2+0.008 and abs(p[1]-(y0+y1)/2)<abs(y1-y0)/2:
            return True
    return False
def free(a,b,n=20):
    return not any(hit(a+(b-a)*i/n) for i in range(n+1))

def bridge_sample(rng,delta=0.04,tries=30):
    for _ in range(tries):
        q=rng.uniform(0,1,2)
        n=rng.normal(0,1,2); n/=np.linalg.norm(n)+1e-9
        if (not hit(q)) and hit(q+n*delta) and hit(q-n*delta):
            return q
    return rng.uniform(0,1,2)

def rrt(seed,step=0.05,maxit=4000,pbias=0.0,bias_sigma=0.03,use_bridge=False,require_dir=0.0):
    rng=np.random.default_rng(seed)
    nodes=[S.copy()]; par=[-1]
    for it in range(maxit):
        if use_bridge and rng.uniform()<0.3:
            q=bridge_sample(rng)
        elif rng.uniform()<pbias:
            d=rng.uniform(0.08,0.30)
            q=G-ENTRY*d+rng.normal(0,bias_sigma,2)
        else:
            q=rng.uniform(0,1,2)
        dist=[np.linalg.norm(n-q) for n in nodes]; i=int(np.argmin(dist))
        if dist[i]<1e-6: continue
        new=nodes[i]+(q-nodes[i])/dist[i]*min(step,dist[i])
        if not free(nodes[i],new): continue
        nodes.append(new); par.append(i)
        if np.linalg.norm(new-G)<step and free(new,G):
            if require_dir>0:
                td=(G-new)/(np.linalg.norm(G-new)+1e-9)
                lat=abs(ENTRY[0]*td[1]-ENTRY[1]*td[0])
                if lat>require_dir: continue
            path=[G.copy()]; k=len(nodes)-1
            while k>=0: path.append(nodes[k]); k=par[k]
            return np.array(path[::-1]),it+1
    return None,maxit

def metrics(P):
    d=np.diff(P,axis=0); L=float(np.sum(np.linalg.norm(d,axis=1)))
    td=d[-1]/(np.linalg.norm(d[-1])+1e-9)
    return L,abs(ENTRY[0]*td[1]-ENTRY[1]*td[0])

def success(P,sig=0.01,rng=None):
    if P is None: return False
    L,lat=metrics(P)
    ok=lat*20.0<2.0
    if not ok: return False
    rng=np.random.default_rng(0); p=P[0].copy()
    for i in range(len(P)-1):
        seg=P[i+1]-P[i]; n=np.linalg.norm(seg)
        steps=max(int(n/0.004),1)
        for _ in range(steps):
            p=p+seg/steps+rng.normal(0,sig*n/steps,2)*0.3
    return np.linalg.norm(p-G)*1000<5.0

if __name__=="__main__":
    rows=[]
    for pb,br in [(0.0,False),(0.2,False),(0.0,True),(0.2,True)]:
        succ=0; its=[]
        for s in range(25):
            P,it=rrt(s,pbias=pb,use_bridge=br)
            its.append(it)
            succ+=success(P)
        rows.append(dict(pbias=pb,bridge=br,succ=succ,tot=25,med_it=float(np.median(its))))
        print(f"pbias={pb} bridge={br}: success {succ}/25 median {np.median(its):6.0f}",flush=True)
    with open("experiments/data/dir_sample.csv","w",newline="",encoding="utf-8") as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0].keys())); w.writeheader(); w.writerows(rows)
