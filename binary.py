import math
import numpy as np

class Binary:
    def __init__(self,m=1,eps=0,dt=.005):
        self.m=np.array([1.,float(m)])
        self.eps=eps
        self.dt=dt
        w=math.sqrt((1+m)/(1+eps**2)**1.5)
        self.period=2*math.pi/w
        x=np.array([-m,1.])/(1+m)
        self.p=np.column_stack((x,x*0,x*0))
        self.v=np.column_stack((x*0,x*w,x*0))
        self.e0=self.energy()
    def acc(self):
        d=self.p[1]-self.p[0]
        return np.outer([self.m[1],-1],d)/(d@d+self.eps**2)**1.5
    def step(self):
        self.v+=self.acc()*(self.dt/2)
        self.p+=self.v*self.dt
        self.v+=self.acc()*(self.dt/2)
    def energy(self):
        d=self.p[1]-self.p[0]
        return .5*self.m@(self.v**2).sum(1)-self.m[1]/math.sqrt(d@d+self.eps**2)
    def momentum(self):
        return self.m@self.v

def verify():
    for eps in [0,.15]:
        last=None
        for n in (200,400):
            b=Binary(eps=eps)
            T=2*math.pi*(1+eps**2)**.75/math.sqrt(2)
            b.dt=T/n
            crossings=[]
            peak=0
            for i in range(11*n):
                y=b.p[1,1]
                b.step()
                peak=max(peak,abs(b.energy()/b.e0-1))
                if y<0<=b.p[1,1]:
                    crossings.append((i-y/(b.p[1,1]-y))*b.dt)
                    if len(crossings)==10:break
            err=abs(crossings[9]/10/T-1)
            print(f'eps={eps} dt={b.dt:.9g} T={T:.10g} mean={crossings[9]/10:.10g} relT={err:.6g} peakRelE={peak:.6g}')
            assert err<.0005 and peak<1e-6 and (last is None or err<last/3)
            last=err

if __name__=='__main__':verify()
