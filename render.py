import numpy as np
import glfw
import moderngl as gl
from PIL import Image
from galaxy import Galaxy
from binary import Binary
from physics import *

VS="""#version 430
in vec3 pos;
in vec4 col;
uniform mat3 rot;
uniform vec2 center;
uniform float scale;
out vec4 color;
void main(){
 vec3 p=rot*pos;
 gl_Position=vec4((p.xy*scale+center)/vec2(800,450),-p.z*.025,1);
 color=col;
}"""
FS="""#version 430
in vec4 color;
out vec4 frag;
void main(){frag=color;}"""

STAR="""#version 430
in vec4 pos,vel;
uniform mat3 rot;
uniform vec2 center;
uniform float scale,power;
uniform bool glow;
out vec3 rgb;
void main(){
 vec3 p=rot*pos.xyz;
 gl_Position=vec4((p.xy*scale+center)/vec2(800,450),0,1);
 float s=clamp(length(vel.xyz)*.48,0.,1.);
 vec3 cold=mix(vec3(.10,.32,.92),vec3(.58,.91,1.),s);
 vec3 warm=mix(vec3(1.,.19,.06),vec3(1.,.78,.44),s);
 rgb=mix(cold,warm,pos.w)*(.19+vel.w*1.8)*power*.76;
 gl_PointSize=glow?4.+vel.w*6.:2.;
}"""
SPOT="""#version 430
in vec3 rgb;
uniform bool glow;
out vec4 frag;
void main(){
 vec2 p=gl_PointCoord-.5;
 float r=dot(p,p);
 frag=vec4(rgb*(glow?exp(-r*78.)+.052*exp(-r*13.):1.),1.);
}"""
QUAD="""#version 430
out vec2 uv;
void main(){uv=vec2((gl_VertexID<<1)&2,gl_VertexID&2);gl_Position=vec4(uv*2.-1.,0.,1.);}"""
POST="""#version 430
uniform sampler2D scene,ui;
uniform bool space,glow;
in vec2 uv;
out vec4 frag;
void main(){
 vec3 c=texture(scene,uv).rgb;
 vec2 p=uv-.5;
 vec3 base=vec3(.014,.027,.060)+vec3(.022,.032,.055)*exp(-dot(p,p)*6.);
 if(space){
  if(glow){
   vec3 blur=vec3(0);
   for(int i=0;i<12;i++){
    float a=float(i)*2.4;
    blur+=min(vec3(2.),texture(scene,uv+vec2(cos(a),sin(a))*(2.+float(i)*1.45)/vec2(1920,1080)).rgb);
   }
   c+=blur*.029;
  }
  c=pow(1.-exp(-c),vec3(.76));
  vec2 q=floor(uv*vec2(1920,1080));
  vec3 h=fract(q.xyx*vec3(.1031,.1030,.0973)); h+=dot(h,h.yzx+33.33); float star=fract((h.x+h.y)*h.z);
  base+=vec3(.50,.65,.95)*smoothstep(.998,1.,star)*.46;
 }
 vec4 label=texture(ui,vec2(uv.x,1.-uv.y));
 frag=vec4(mix(base+c,label.rgb,label.a),1.);
}"""

def tri(n):
    a=np.arange(n*n).reshape(n,n)[:-1,:-1].ravel()
    return (a[:,None]+[0,1,n,1,n,n+1]).ravel()
def grid(n):
    a=np.arange(n*n).reshape(n,n)
    return np.concatenate([np.stack([b[:,:-1],b[:,1:]],2).ravel() for b in (a,a.T)])
def sphere():
    a,b=np.meshgrid(np.linspace(0,2*np.pi,49),np.linspace(-np.pi/2,np.pi/2,49))
    return np.stack([np.cos(a)*np.cos(b),np.sin(b),np.sin(a)*np.cos(b)],2).reshape(-1,3)
ball=sphere()

class Renderer:
    def __init__(self,c):
        self.c=c
        self.tex=c.texture((1920,1080),4,dtype='f2')
        self.tex.repeat_x=self.tex.repeat_y=False
        self.f=c.framebuffer([self.tex],c.depth_renderbuffer(self.tex.size))
        self.out=c.simple_framebuffer(self.tex.size,components=4)
        self.ui=c.texture((1600,900),4,bytes(1600*900*4))
        self.post=c.program(vertex_shader=QUAD,fragment_shader=POST)
        self.post['ui']=1
        self.quad=c.vertex_array(self.post,[])
        self.star=c.program(vertex_shader=STAR,fragment_shader=SPOT)
        self.obj=c.program(vertex_shader=VS,fragment_shader=FS)
        self.buf=c.buffer(reserve=5000000,dynamic=True)
        self.va=c.vertex_array(self.obj,[(self.buf,'3f 4f','pos','col')])
        self.sva=None
        self.glow=True
        self.camera()
    def camera(self,scale=95,az=0,el=0,center=(0,0)):
        a,b=np.radians([az,el])
        x,y=np.cos(a),np.sin(a)
        u,v=np.cos(b),np.sin(b)
        self.rot=np.array([[x,0,y],[v*y,u,-v*x],[-u*y,v,u*x]])
        self.center=np.array(center,float)
        self.scale=scale
    def plane(self,xy,axes):
        q=(np.array([xy[0]-800,450-xy[1]])-self.center)/self.scale
        return np.linalg.pinv(self.rot[:2,axes])@q
    def draw(self,p,col,mode=gl.LINES,idx=None):
        a=np.empty((len(p),7),'f4')
        a[:,:3]=p
        a[:,3:6]=col
        a[:,6]=1
        if idx is not None:a=a[idx]
        self.buf.write(a)
        self.va.render(mode,len(a))
    def sphere(self,p,r,color):
        light=.28+.72*np.clip(ball@np.array([-.4,.7,.58]),0,1)
        self.draw(p+ball*r,light[:,None]*color,gl.TRIANGLES,tri(49))
    def scene(self,s,history=()):
        c=self.c
        self.f.use()
        self.f.clear()
        space=isinstance(s,Galaxy)
        prog=self.star if space else self.obj
        prog['rot'].write(self.rot.T.astype('f4').tobytes())
        prog['scale']=self.scale
        prog['center']=self.center
        blue=[.14,.74,1]
        gold=[1,.52,.20]
        c.enable_only(gl.DEPTH_TEST)
        if space:
            c.enable_only(gl.BLEND|gl.PROGRAM_POINT_SIZE)
            c.blend_func=gl.ONE,gl.ONE
            if self.sva is None or self.current is not s:
                if self.sva:self.sva.release()
                self.sva=c.vertex_array(prog,[(s.data,'4f 4f','pos','vel')])
                self.current=s
            prog['power']=min(2,(100000/s.n)**.55)
            prog['glow']=self.glow
            self.sva.render(gl.POINTS)
        elif isinstance(s,(Binary,Magnetic,Gas)):
            if len(history)>1:
                for i,path in enumerate(np.array(history).transpose(1,0,2)):
                    self.c.line_width=2
                    self.draw(path-[0,0,.01],np.linspace(.34,1.,len(path))[:,None]*(gold if i else blue),gl.LINE_STRIP)
            self.c.line_width=1
            if isinstance(s,Gas):
                self.draw([[-4,-2.4,0],[4,-2.4,0],[4,2.4,0],[-4,2.4,0]],[.32,.51,.68],gl.LINE_LOOP)
                a=np.linspace(0,np.pi*2,32)
                disc=np.stack([np.cos(a),np.sin(a),a*0],1)*s.r
                pts=(s.p[:,None,:]+disc).reshape(-1,3)
                ids=(np.arange(len(s.p))[:,None,None]*32+np.column_stack([np.zeros(30,int),np.arange(1,31),np.arange(2,32)])).ravel()
                cols=np.where(np.arange(len(s.p))[:,None]%2,gold,blue)
                self.draw(pts,np.repeat(cols,32,0),gl.TRIANGLES,ids)
            elif isinstance(s,Binary):
                for i,p in enumerate(s.p):self.sphere(p,.055*s.m[i]**.33,gold if i else blue)
            else:
                self.sphere(s.p,.065,blue if s.q<0 else gold)
                self.draw([[0,0,0],s.p],[.2,.42,.5])
                self.draw([s.p,s.p+s.v*.5],[.45,1,.7])
        elif isinstance(s,Wave):
            x,z=np.meshgrid((np.arange(129)-64)*.04,(np.arange(129)-64)*.04)
            p=np.stack([x,s.p*2,z],2).reshape(-1,3)
            t=np.clip(.48+3.4*s.p.ravel(),0,1)[:,None]
            col=np.array([.02,.08,.24])+t*[.03,.55,.60]+t**4*[.82,.31,.14]
            self.draw(p,col,gl.TRIANGLES,tri(129))
            self.draw(p+self.rot[2]*.004,col*.64,idx=grid(129))
            for i,j in s.sources:self.sphere(p[i*129+j],.05,gold)
        elif isinstance(s,Cloth):
            self.sphere(np.zeros(3),.851,[.92,.35,.11])
            p=s.p.reshape(s.n,s.n,3)
            normal=np.cross(*np.gradient(p,axis=(0,1))).reshape(-1,3)
            normal/=np.maximum(np.linalg.norm(normal,axis=1)[:,None],1e-12)
            light=.26+.74*abs(normal@np.array([-.45,.8,.38]))
            strain=np.zeros(len(s.p))
            np.maximum.at(strain,s.e.ravel(),np.repeat(s.length()/s.L-1,2))
            col=light[:,None]*([.03,.71,.91]+np.minimum(1,strain[:,None]*18)*[.96,-.34,-.77])
            self.draw(s.p,col,gl.TRIANGLES,tri(s.n))
            self.draw(s.p+self.rot[2]*.005,col*.45,idx=grid(s.n))
            for p in s.p[s.fixed]:self.sphere(p,.058,[1,1,.8])
        else:self.field(s)
        c.enable_only(0)
    def field(self,s):
        x,y=np.meshgrid(np.linspace(-5,5,155),np.linspace(-3,3,155))
        xy=np.stack([x,y],2).reshape(-1,2)
        V,E=s.sample(xy)
        p=np.column_stack([xy,V*0])
        col=np.where(V[:,None]>0,[1,.26,.1],[.08,.49,1])*np.minimum(.6,abs(V[:,None])/28)
        self.draw(p,col,gl.TRIANGLES,tri(155))
        # Marching triangles, at 3 volt intervals
        ids=tri(155).reshape(-1,3)
        lo,mid,hi=np.take_along_axis(ids,np.argsort(V[ids],axis=1),axis=1).T
        lines=[]
        for level in range(-36,37,3):
            mask=(V[lo]<level)&(level<=V[hi])
            a,b,d=lo[mask],mid[mask],hi[mask]
            def cut(i,j):return p[i]+((level-V[i])/(V[j]-V[i]))[:,None]*(p[j]-p[i])
            lines.append(np.stack([cut(a,d),cut(np.where(V[b]<level,b,a),np.where(V[b]<level,d,b))],1))
        line=np.concatenate(lines).reshape(-1,3)
        if len(line):self.draw(line+[0,0,.01],[.32,.48,.63])
        xy=xy.reshape(155,155,2)[4::7,4::6].reshape(-1,2)
        _,E=s.sample(xy)
        E/=np.maximum(1e-10,np.linalg.norm(E,axis=1)[:,None])
        tip=xy+.12*E
        side=E[:,::-1]*[-.035,.035]
        lines=np.stack([xy-.1*E,tip,tip,tip-.065*E+side,tip,tip-.065*E-side],1).reshape(-1,2)
        self.draw(np.column_stack([lines,np.full(len(lines),.02)]),[.69,.87,.96])
        for i,p in enumerate(s.p):self.sphere(p,.15,[1,.26,.1] if not i or s.q>0 else [.08,.49,1])
    def finish(self,space,present=True):
        self.out.use()
        self.tex.use(0)
        self.ui.use(1)
        self.post['space']=space
        self.post['glow']=self.glow
        self.quad.render(gl.TRIANGLES,3)
        if present:
            self.c.screen.use()
            self.c.viewport=(0,0,*glfw.get_framebuffer_size(glfw.get_current_context()))
            self.quad.render(gl.TRIANGLES,3)
    def image(self):
        return Image.frombytes('RGB',self.out.size,self.out.read()).transpose(Image.Transpose.FLIP_TOP_BOTTOM)




