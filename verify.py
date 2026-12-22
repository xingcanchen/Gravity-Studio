from physics import *
from binary import verify
verify()
w=Wave(2,False)
x=np.arange(129)*w.dx
w.p[:]=np.exp(-((x-1)/.22)**2)
w.old[:]=np.exp(-((x-1+2*w.dt)/.22)**2)
for i in range(125):w.step()
speed=x[w.p[64].argmax()]-1
print('wave m/s',speed)
assert abs(speed-2)<.06
c=Cloth()
pins=c.p[c.fixed].copy()
hits=0
peak=np.zeros(2)
for i in range(600):
    c.step()
    hits+=int(np.min(np.linalg.norm(c.p,axis=1))<.860001)
    peak=np.maximum(peak,c.errors())
    assert np.array_equal(pins,c.p[c.fixed])
print('cloth contact frames',hits,'max strain, penetration',peak)
assert hits>0 and peak[1]<1e-10 and peak[0]<.1
for q in [-1,1]:
    b=Magnetic(q,1.4)
    err=np.zeros(2)
    for i in range(10000):
        b.step()
        err=np.maximum(err,np.abs([np.linalg.norm(b.p)-1/1.4,np.linalg.norm(b.v)-1]))
    print('B',q,'radius/speed max',err)
    assert max(err)<1e-10
g=Gas(2.3)
p,e=g.stats()
for i in range(360):g.step()
p1,e1=g.stats()
print('collision',g.contacts,'dp',p1-p,'dK',e1-e)
assert g.contacts==1 and np.linalg.norm(p1-p)<1e-12 and abs(e1-e)<1e-12
for g in [Gas(3,.5,True),Wave(3.4),Cloth(1,12)]:
    for i in range(2000):
        g.step()
        assert np.isfinite(g.p).all() and abs(g.p).max()<100
    print(type(g).__name__,abs(g.p).max())
