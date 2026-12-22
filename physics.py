import numpy as np
from numba import njit

class Wave:
    dt=.008
    dx=.04
    def __init__(self,c=2,dual=True):
        self.c=c
        self.p=np.zeros((129,129))
        self.old=self.p.copy()
        self.sources=[(64,47),(64,81)] if dual else []
        self.t=0
        assert self.c*self.dt/self.dx<=2**-.5
    def step(self):
        z=self.p
        a=np.pad(z,1,mode='reflect')
        self.old[:]=z+.999*(z-self.old)+(self.c*self.dt/self.dx)**2*(a[2:,1:-1]+a[:-2,1:-1]+a[1:-1,2:]+a[1:-1,:-2]-4*z)
        self.p,self.old=self.old,z
        self.t+=self.dt
        for i,j in self.sources:self.p[i,j]=.16*np.sin(14*self.t)

@njit(cache=True)
def solve(p,old,fixed,edges,L,wind,gravity,dt,t):
    for i in range(len(p)):
        if fixed[i]:continue
        for j in range(3):
            x=p[i,j]
            a=-gravity if j==1 else (wind*(1+.6*np.sin(4*t+x*2)) if j==2 else 0.)
            p[i,j]+=.992*(x-old[i,j])+a*dt*dt
            old[i,j]=x
    for repeat in range(48):
        for k in range(len(L)):
            i,j=edges[k]
            w=int(not fixed[i])+int(not fixed[j])
            if w==0:continue
            s=0.
            for d in range(3):s+=(p[j,d]-p[i,d])**2
            f=(1-L[k]/np.sqrt(s+1e-24))/w
            for d in range(3):
                dx=f*(p[j,d]-p[i,d])
                if not fixed[i]:p[i,d]+=dx
                if not fixed[j]:p[j,d]-=dx
        for i in range(len(p)):
            if fixed[i]:continue
            r=np.sqrt(p[i,0]**2+p[i,1]**2+p[i,2]**2)
            if r<.86:
                if r<1e-12:p[i,1]=.86
                else:
                    for d in range(3):p[i,d]*=.86/r

class Cloth:
    dt=1/120
    def __init__(self,pins=2,wind=3,gravity=9.81):
        n=self.n=33
        x,z=np.meshgrid(np.linspace(-1.6,1.6,n),np.linspace(-1.6,1.6,n))
        self.p=np.stack([x,z*0+1.45,z],2).reshape(-1,3)
        self.old=self.p.copy()
        self.fixed=np.zeros(n*n,bool)
        self.fixed[[0,n-1]]=True
        if pins==4:self.fixed[[-n,-1]]=True
        if pins==1:self.fixed[n-1]=False
        self.wind,self.gravity=wind,gravity
        self.e=np.array([(i,i+a+n*b) for i in range(n*n) for a,b in [(1,0),(0,1),(1,1),(-1,1)] if 0<=i%n+a<n and i//n+b<n])
        self.L=self.length()
        self.t=0
    def length(self):return np.linalg.norm(self.p[self.e[:,0]]-self.p[self.e[:,1]],axis=1)
    def step(self):
        self.t+=self.dt
        solve(self.p,self.old,self.fixed,self.e,self.L,self.wind,self.gravity,self.dt,self.t)
    def errors(self):
        return np.max(self.length()/self.L-1),max(0,.86-np.linalg.norm(self.p,axis=1).min())

class Magnetic:
    dt=.01
    def __init__(self,q=1,B=1):
        self.q,self.B=q,B
        self.p=np.array([0.,1./(q*B),0])
        self.v=np.array([1.,0.,0.])
    def step(self):
        t=self.q*self.B*self.dt/2
        x,y=self.v[:2]
        self.p+=self.v*self.dt/2
        self.v[:2]=((1-t*t)*x+2*t*y,(1-t*t)*y-2*t*x)
        self.v/=1+t*t
        self.p+=self.v*self.dt/2

class Gas:
    dt=.004
    def __init__(self,m=1,e=1,many=False,seed=42):
        self.e=e
        self.r=.085 if many else .32
        if many:
            rng=np.random.default_rng(seed)
            self.p=np.array([(x,y,0.) for x in np.linspace(-3.6,3.6,28) for y in np.linspace(-2,2,16)])
            self.v=rng.uniform(-1.5,1.5,self.p.shape)
            self.v[:,2]=0
        else:
            self.p=np.array([[-2.,0,0],[1.,0,0]])
            self.v=np.array([[1.5,0,0],[-.5,0,0]])
        self.m=np.ones(len(self.p))
        self.m[::2]=m
        self.contacts=0
    def step(self):
        self.p+=self.v*self.dt
        self.contacts+=collide(self.p,self.v,self.m,self.r,self.e)
    def stats(self):
        return self.m@self.v,.5*self.m@(self.v**2).sum(1)

@njit(cache=True)
def collide(p,v,m,r,e):
    size=2*r
    grid=np.full((64,40),-1)
    nxt=np.full(len(p),-1)
    count=0
    for i in range(len(p)):
        x=int((p[i,0]+4)/size)+2
        y=int((p[i,1]+2.4)/size)+2
        if not(1<=x<63 and 1<=y<39):raise ValueError('grid overflow')
        for a in range(x-1,x+2):
            for b in range(y-1,y+2):
                j=grid[a,b]
                while j>=0:
                    dx,dy=p[i,0]-p[j,0],p[i,1]-p[j,1]
                    d=np.sqrt(dx*dx+dy*dy)
                    if 1e-12<d<size:
                        nx,ny=dx/d,dy/d
                        u=nx*(v[i,0]-v[j,0])+ny*(v[i,1]-v[j,1])
                        f=-(1+e)*min(0.,u)/(1/m[i]+1/m[j])
                        count+=int(u<0)
                        for k in range(2):
                            normal=nx if k==0 else ny
                            p[i,k]+=normal*(size-d)*m[j]/(m[i]+m[j])
                            p[j,k]-=normal*(size-d)*m[i]/(m[i]+m[j])
                            v[i,k]+=normal*f/m[i]
                            v[j,k]-=normal*f/m[j]
                    j=nxt[j]
        nxt[i]=grid[x,y]
        grid[x,y]=i
    for i in range(len(p)):
        for k in range(2):
            limit=(4 if k==0 else 2.4)-r
            if abs(p[i,k])>limit:
                sign=np.sign(p[i,k])
                p[i,k]=sign*limit
                if v[i,k]*sign>0:v[i,k]*=-e
    return count

class Field:
    dt=.01
    def __init__(self,q=-1):
        self.q=q
        self.p=np.array([[-1.3,0.,0.],[1.3,0.,0.]])
    def step(self):pass
    def sample(self,xy):
        d=xy[:,None,:]-self.p[None,:,:2]
        s=(np.sum(d*d,2)+.01)**-.5
        return 8.988*s@np.array([1,self.q]),8.988*np.einsum('ijk,ij,j->ik',d,s**3,[1,self.q])

