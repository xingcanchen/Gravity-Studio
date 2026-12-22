import numpy as np
from binary import Binary
import time
import moderngl as gl
import glfw

compute="""#version 430
layout(local_size_x=256) in;
struct Star {vec4 p;vec4 v;};
layout(std430,binding=0) buffer Stars {Star s[];};
layout(std430,binding=1) buffer Status {uint errors;};
uniform vec3 a,b,c,d;
uniform float m,h;
vec3 g(vec3 r){float t=inversesqrt(dot(r,r)+.0361);return r*t*t*t;}
void main(){
 uint i=gl_GlobalInvocationID.x;
 if(i>=s.length())return;
 vec3 p=s[i].p.xyz,v=s[i].v.xyz;
 v+=.5*h*(g(a-p)+m*g(b-p));
 p+=h*v;
 v+=.5*h*(g(c-p)+m*g(d-p));
 if(any(isnan(p))||any(isnan(v))||length(p)>1e5||length(v)>1000){atomicAdd(errors,1);return;}
 s[i].p.xyz=p;s[i].v.xyz=v;
}"""

def context(hidden=True):
    assert glfw.init()
    glfw.window_hint(glfw.VISIBLE,not hidden)
    glfw.window_hint(glfw.CONTEXT_VERSION_MAJOR,4)
    glfw.window_hint(glfw.CONTEXT_VERSION_MINOR,3)
    glfw.window_hint(glfw.OPENGL_PROFILE,glfw.OPENGL_CORE_PROFILE)
    w=glfw.create_window(1440,810,'Gravity Studio   /   引力实验室',None,None)
    assert w
    glfw.make_context_current(w)
    glfw.swap_interval(0)
    ctx=gl.create_context(require=430)
    print(ctx.info['GL_RENDERER'])
    return w,ctx

class Galaxy:
    dt=.008
    def __init__(self,ctx,n=100000,m=.8,b=2.5,u=.93,tilt=28,seed=42):
        self.n=n
        self.core=k=Binary(m,.19,self.dt)
        k.p[:]=np.outer(k.p[:,0],[-5,-b,0])
        k.v[:]=np.outer(np.array([-m,1])/(1+m),[u,0,0])
        k.e0=k.energy()
        rng=np.random.default_rng(seed)
        j=np.arange(n)%2
        r=.035+1.48*rng.random(n)**1.22
        angle=rng.uniform(0,2*np.pi,n)
        arm=rng.random(n)<.42
        angle[arm]=r[arm]*4+rng.normal(0,.23,arm.sum())+np.pi*rng.integers(2,size=arm.sum())
        x,y=r*np.cos(angle),r*np.sin(angle)
        t=np.radians(j*tilt)
        w=np.sqrt(k.m[j]/(r*r+.19**2)**1.5)
        pos=k.p[j]+np.column_stack([x,y*np.cos(t),y*np.sin(t)+rng.normal(0,.025,n)])
        vel=k.v[j]+np.column_stack([-y*w,x*w*np.cos(t),x*w*np.sin(t)])
        self.data=ctx.buffer(np.column_stack([pos,j,vel,rng.random(n)**7]).astype('f4'))
        self.status=ctx.buffer(bytes(4))
        self.cs=ctx.compute_shader(compute)
        self.ctx=ctx
        self.cs['m'].value=m
        self.cs['h'].value=self.dt
    def step(self):
        k=self.core
        self.data.bind_to_storage_buffer(0)
        self.status.bind_to_storage_buffer(1)
        self.cs['a'].value,self.cs['b'].value=k.p
        k.step()
        self.cs['c'].value,self.cs['d'].value=k.p
        self.cs.run((self.n+255)//256)
        self.ctx.memory_barrier()
    def check(self):
        assert self.status.read()==bytes(4),'invalid GPU state'
    def release(self):
        for o in [self.cs,self.data,self.status]:o.release()

def direct(p,m,block=128):
    out=np.empty_like(p)
    for i in range(0,len(p),block):
        d=p[None,:,:]-p[i:i+block,None,:]
        out[i:i+block]=np.einsum('ijk,ij,j->ik',d,(np.sum(d*d,2)+.0361)**-1.5,m)
    return out

if __name__=='__main__':
    win,ctx=context()
    for n in [10000,50000,100000,300000]:
        g=Galaxy(ctx,n)
        for i in range(100):g.step()
        ctx.finish()
        start=time.perf_counter()
        for i in range(1000):g.step()
        ctx.finish()
        print(n,round(1000/(time.perf_counter()-start)), 'steps/s')
        g.check()
        g.release()
    g=Galaxy(ctx,512)
    def read():return np.frombuffer(g.data.read(),np.float32).reshape(-1,8).astype(float)
    z=read()
    p=np.vstack([g.core.p,z[:,:3]])
    v=np.vstack([g.core.v,z[:,4:7]])
    m=np.r_[1,.8,np.zeros(512)]
    start=time.perf_counter()
    for i in range(10):
        v+=.004*direct(p,m)
        p+=.008*v
        v+=.004*direct(p,m)
        g.step()
    err=np.abs(p[2:]-read()[:,:3]).max()
    print('514 direct 10 steps seconds',time.perf_counter()-start,'max abs position',err)
    assert err<1e-5

