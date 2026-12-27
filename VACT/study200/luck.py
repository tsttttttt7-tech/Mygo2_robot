from rank200 import *
rows=pickle.load(open(os.path.join(CACHE2,"rows.pkl"),"rb")); load(); ks=[k for k,t in enumerate(traces()[:57]) if t.parts]; recs=[traces()[k].recs for k in ks]; real=np.array([traces()[k].kind=="real" for k in ks]); top=[r for r in rows if 0<r["place"]<=200]
r=np.random.RandomState(0); H=np.array([q["H"][:,0] for q in top]); E=np.array([q["each"] for q in top]); D=[]
for _ in range(3000):
    c=np.bincount(r.randint(0,5,5),minlength=5); w=np.array([np.prod([c[a] for a in q]) for q in recs],float)
    if (w*real).sum()==0 or (w*~real).sum()==0: continue
    A=.5*(H*w*real).sum(1)/(w*real).sum()+.5*(H*w*~real).sum(1)/(w*~real).sum(); B=E[:,r.randint(0,8,8)].mean(1); D.append((A+B)/2)
D=np.array(D); s=np.array([q["score"] for q in top]); i,j=np.triu_indices(200,1); half=[]
for a in range(0,200): d=D[:,[a]]-D; half.append(1.645*d.std(0))
half=np.array(half); print("difference that is luck in 90 %% of pairs: median %.3f, 10-90 %%: %.3f-%.3f"%(np.median(half[i,j]),*np.percentile(half[i,j],[10,90])))
R=np.array([(-d).argsort().argsort()+1 for d in D]); 
for q in (0,1,2,9,49,99,199): print(top[q]["name"],"place",q+1,"90%% of draws: %d to %d"%tuple(np.percentile(R[:,q],[5,95])), "first in %.0f %%"%(100*(R[:,q]==1).mean()))
print("VACT 2 or VACT without marks first: %.0f %%"%(100*((R[:,0]==1)|(R[:,1]==1)).mean())); n=np.array([q["name"] for q in top]); print({n[k]: round(100*(R[:,k]==1).mean(),1) for k in range(200) if (R[:,k]==1).mean()>.005})
