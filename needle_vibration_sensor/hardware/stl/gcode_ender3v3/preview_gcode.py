import sys,re,numpy as np,matplotlib
matplotlib.use('Agg'); import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d.art3d import Line3DCollection
files=sys.argv[1:-1]; out=sys.argv[-1]
fig=plt.figure(figsize=(16,13),dpi=110)
for k,f in enumerate(files):
    segs=[];x=y=z=0;typ=''
    for l in open(f):
        if l.startswith(';TYPE:'): typ=l[6:].strip()
        if not l.startswith('G1'): continue
        m=dict(re.findall(r'([XYZE])(-?[\d.]+)',l.split(';')[0]))
        nx=float(m.get('X',x));ny=float(m.get('Y',y));nz=float(m.get('Z',z))
        if 'E' in m and float(m['E'])>0 and ('X' in m or 'Y' in m) and typ in('External perimeter','Perimeter','Overhang perimeter','Top solid infill','Bridge infill'):
            segs.append(((x,y,z),(nx,ny,nz)))
        x,y,z=nx,ny,nz
    segs=np.array(segs); zs=segs[:,0,2]
    zl=np.unique(zs); keep=set(zl[::max(1,len(zl)//90)])|{zl[-1]}
    segs=segs[np.isin(zs,list(keep))]
    ax=fig.add_subplot(2,2,k+1,projection='3d')
    c=plt.cm.viridis((segs[:,0,2]-segs[:,0,2].min())/max(1e-6,np.ptp(segs[:,0,2])))
    ax.add_collection(Line3DCollection(segs,colors=c,linewidths=0.35))
    lo=segs.reshape(-1,3).min(0);hi=segs.reshape(-1,3).max(0);ctr=(lo+hi)/2;r=(hi-lo).max()/2
    ax.set_xlim(ctr[0]-r,ctr[0]+r);ax.set_ylim(ctr[1]-r,ctr[1]+r);ax.set_zlim(0,2*r*0.6)
    ax.set_box_aspect((1,1,0.6));ax.view_init(32,-60)
    t=[l.split('=')[1].strip() for l in open(f) if 'estimated printing time (normal mode)' in l][0]
    g=[l.split('=')[1].strip() for l in open(f) if 'total filament used [g]' in l][0]
    ax.set_title(f"{f.replace('.gcode','')}\n{t}  ·  {g} g PLA  ·  height {hi[2]:.1f} mm",fontsize=12)
    ax.set_xlabel('X mm');ax.set_ylabel('Y mm');ax.tick_params(labelsize=7)
fig.suptitle('G-code toolpath preview – Ender-3 V3, PLA (colour = height)',fontsize=16)
plt.tight_layout();plt.savefig(out)
