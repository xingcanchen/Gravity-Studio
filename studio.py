from galaxy import context,glfw
from render import *
import time,json,csv,subprocess,sys,os
from pathlib import Path
from collections import deque
from functools import lru_cache
from PIL import ImageDraw,ImageFont
from datetime import datetime
os.chdir(Path(__file__).parent)
OUT=Path('output')
OUT.mkdir(exist_ok=True)
P=json.loads(Path('presets.json').read_text(encoding='utf-8-sig'))
cyan='#6be3da'
grey='#98aec7'
white='#eaf4ff'
orange='#ffaf69'
panel=(12,23,40,237)
@lru_cache(None)
def font(n,b):
    return ImageFont.truetype('C:/Windows/Fonts/msyh'+('bd' if b else '')+'.ttc',n)
def name(ext):return OUT/(datetime.now().strftime('%Y%m%d_%H%M%S_%f')+ext)
def encoder(path):
    return subprocess.Popen(['ffmpeg','-loglevel','error','-y','-f','rawvideo','-pix_fmt','rgb24','-s','1920x1080','-r','30','-i','-','-vf','vflip','-c:v','libx264','-threads','8','-preset','veryfast','-crf','16','-pix_fmt','yuv420p','-movflags','+faststart',str(path)],stdin=subprocess.PIPE)
def close_video(proc):
    proc.stdin.close()
    if proc.wait():raise RuntimeError('FFmpeg export failed')
def vec(v):return '  '.join(f'{x:+.4f}' for x in v)
class Lab:
    def __init__(self,hidden=False):
        self.win,self.c=context(hidden)
        glfw.set_window_aspect_ratio(self.win,16,9)
        self.r=Renderer(self.c)
        self.teach=False
        self.clean=False
        self.pause=False
        self.trace=True
        self.s=None
        self.drag=None
        self.movie=None
        self.fps=0
        self.msg=''
        self.until=0
        self.shot=False
        self.select(0)
        self.advance(730)
        glfw.set_mouse_button_callback(self.win,self.mouse)
        glfw.set_cursor_pos_callback(self.win,self.move)
        glfw.set_scroll_callback(self.win,lambda w,x,y:setattr(self,'zoom',np.clip(self.zoom*1.12**y,.12,8)))
        glfw.set_key_callback(self.win,self.key)
    def select(self,i):
        self.i=i
        self.cfg=P[i]
        self.values=[a[-1] for a in self.cfg[-1]]
        self.drag=None
        self.rate=self.cfg[5]
        self.home()
        self.reset()
    def home(self):
        self.scale,self.az,self.el=self.cfg[2:5]
        self.zoom=1
        self.pan=np.zeros(2)
    def reset(self):
        if isinstance(self.s,Galaxy):self.s.release()
        v=self.values
        self.s=[lambda:Galaxy(self.c,int(v[4]*10000),*v[:4],int(v[5])),lambda:Binary(*v),lambda:Wave(*v),lambda:Cloth([1,2,4][int(v[0])-1],*v[1:]),lambda:Field(*v),lambda:Magnetic(2*v[0]-1,v[1]),lambda:Gas(*v[:3],int(v[3]))][self.i]()
        self.steps=0
        self.acc=0
        self.history=deque(maxlen=1600)
        self.log=deque(maxlen=100000)
        self.dirty=True
        self.sample()
    def sample(self):
        s=self.s
        row={'step':self.steps,'time':self.steps*s.dt}
        for param,v in zip(self.cfg[-1],self.values):row[param[0]]=v
        if self.i in (0,1):
            k=s.core if self.i==0 else s
            for i in range(2):
                row[f'm{i}']=k.m[i]
                for key,value in zip('xyzuvw',np.r_[k.p[i],k.v[i]]):row[key+str(i)]=value
            row.update(core_E=k.energy(),core_Px=k.momentum()[0],core_Py=k.momentum()[1],relE=abs(k.energy()/k.e0-1) if k.e0 else np.nan)
        elif self.i==2:row.update(center_m=s.p[64,64],peak_m=abs(s.p).max(),sources=str(s.sources))
        elif self.i==3:row['strain'],row['penetration_m']=s.errors()
        elif self.i==4:row.update(x1=s.p[0,0],y1=s.p[0,1],x2=s.p[1,0],y2=s.p[1,1],V0=s.sample(np.zeros((1,2)))[0][0])
        elif self.i==5:row.update(x=s.p[0],y=s.p[1],vx=s.v[0],vy=s.v[1],radius=np.linalg.norm(s.p))
        else:
            p,K=s.stats()
            row.update(Px=p[0],Py=p[1],K=K,contacts=s.contacts,x0=s.p[0,0],x1=s.p[1,0],vx0=s.v[0,0],vx1=s.v[1,0])
        self.log.append(row)
    def advance(self,n):
        s=self.s
        for _ in range(n):
            s.step()
            self.steps+=1
            if self.i in (1,5,6) and len(s.p)<10:
                self.history.append(s.p.reshape(-1,3).copy())
            if self.steps%5==0:self.sample()
        if self.i==0:s.check()
        else:
            if not np.isfinite(s.p).all() or abs(s.p).max()>1e4:raise ValueError('state outside bounds')
    def tick(self,dt):
        if self.pause or self.i==4:return
        self.acc+=min(dt,.1)*self.rate/self.s.dt
        n=min(int(self.acc),200)
        self.acc-=n
        self.advance(n)
        if self.i==0 and self.steps>=1510 and not self.teach:self.reset()
    def info(self):
        s=self.s
        if self.i==0:
            return ['双核引力  /  速度 Verlet','G = 1    ε = 0.19 L    单位 M L T','恒星是无质量示踪粒子，不互相吸引','只统计两核，不计恒星盘守恒量',f'核间距   {np.linalg.norm(s.core.p[0]-s.core.p[1]):.4f} L',f'双核能量   {s.core.energy():+.7f} ML²/T²','误差   固定步长、单精度与软化']
        if self.i==1:
            return ['速度 Verlet   /   G = 1，间距初值 1 L','位置 L    速度 L/T    质量 M',*[line for j in range(2) for line in [f'{chr(65+j)}   m = {s.m[j]:g}    r   '+vec(s.p[j,:2]),'                       v   '+vec(s.v[j,:2])]],f'动量 ML/T    '+vec(s.momentum()[:2]),f'能量 ML²/T²     {s.energy():+.9f}',f'相对漂移    {abs(s.energy()/s.e0-1):.3e}',f'解析周期    {s.period:.6f} T','ε > 0 削弱近场，引起周期变化','步长减半，周期误差约为原来的 1/4']
        if self.i==2:return ['二维波动方程  /  五点差分','129 × 129    Δx = 0.04 m','反射边界    高度放大 2 倍',f'c Δt / Δx = {s.c*s.dt/s.dx:.3f} ≤ 0.7071',f'波源数   {len(s.sources)}    角频率 14 rad/s',f'中心位移   {s.p[64,64]:+.5f} m','离散色散与微弱阻尼改变波形','点击水面增加同相波源']
        if self.i==3:
            a,b=s.errors()
            return ['位置约束  /  每步 48 次投影','33 × 33    结构与剪切约束','球半径 0.86 m    白点为固定点',f'最大伸长    {a:.3%}',f'最大穿透    {b:.2e} m','迭代次数有限，强拉力会产生伸长','仅节点与球碰撞，未计算自碰撞']
        if self.i==4:return ['库仑叠加  /  静态场','左电荷 +1 nC    软化 0.10 m','等势线间隔 3 V    上限 ±36 V','箭头表示场方向，长度已归一化','拖动电荷改变电势与场分布',f'原点电势    {s.sample(np.zeros((1,2)))[0][0]:+.3f} V','近场经平滑，等势线由网格插值']
        if self.i==5:return ['Boris 旋转  /  B 沿 +z','质量 1 kg     |q| = 1 C    绿线为速度',f'理论半径    {1/s.B:.5f} m',f'实测半径    {np.linalg.norm(s.p):.5f} m',f'速率    {np.linalg.norm(s.v):.8f} m/s','磁力不做功，有限步长产生相位误差']
        p,k=s.stats()
        return ['法向冲量  /  邻格检索','橙球质量 1 kg    容器 8 × 4.8 m',f'球数   {len(s.m)}     碰撞   {s.contacts}',f'动量 kg·m/s    '+vec(p[:2]),f'动能    {k:.6f} J','e < 1 会耗散动能，墙会交换动量','离散接触有重叠及碰撞顺序误差']
    def hud(self,demo=False,subtitle=''):
        im=Image.new('RGBA',(1600,900))
        d=ImageDraw.Draw(im)
        self.buttons=[]
        if self.clean and not demo:
            self.r.ui.write(im.tobytes())
            self.dirty=False
            return
        def label(x,y,t,size=18,color=white,b=False,anchor='lm'):
            d.text((x,y),str(t),color,font(size,b),anchor=anchor)
        def button(x,y,w,t,key,on=False):
            d.rounded_rectangle((x,y,x+w,y+40),11,fill=cyan if on else (22,37,57,238))
            label(x+w/2,y+19,t,16,'#071720' if on else white,on,'mm')
            self.buttons.append((x,y,x+w,y+40,key))
        if not demo:
            d.rectangle((0,0,1600,78),(7,15,29,246))
            d.ellipse((31,23,62,54),outline=cyan,width=2)
            d.ellipse((43,35,50,42),fill=cyan)
            d.ellipse((54,22,62,30),fill=orange)
            label(78,37,'引力实验室',23,white,True)
            for i,cfg in enumerate(P):button(263+i*121,19,112,cfg[0],str(i+1),i==self.i)
            button(1310,19,118,'沉浸演示','tab',not self.teach)
            button(1436,19,128,'教学分析','tab',self.teach)
        x=48
        label(x,62 if demo else 125,('%02d   /   '%(self.i+1))+self.cfg[1],17,cyan,True)
        label(x,115 if demo else 176,self.cfg[0],42,white,True)
        legends=[('主盘 · 速度越快越亮','伴盘 · 无质量示踪'),('主星 A','伴星 B'),('波谷 → 波峰 · 深蓝至白','波源'),('低伸长','高伸长 / 碰撞球'),('负电势','正电势'),('负电荷','正电荷'),('可调质量','1 kg')]
        for j,l in enumerate(legends[self.i]):
            y=(168 if demo else 225)+j*29
            d.ellipse((x,y-4,x+9,y+5),fill=orange if j else '#54b5ff')
            label(x+20,y,l,16,grey)
        unit='T' if self.i<2 else 's'
        if demo:
            label(1550,60,'GRAVITY    /    STUDIO',18,grey,True,'rm')
            label(48,834,subtitle,25,white,True)
            if self.i!=4:label(1548,834,f't  {self.steps*self.s.dt:06.2f} {unit}',20,cyan,False,'rm')
        else:
            if self.teach:
                d.rounded_rectangle((1174,98,1568,794),18,panel,outline='#243956')
                label(1200,132,'实验参数',21,white,True)
                label(1544,132,'调节后重新起算',15,grey,False,'rm')
                y=178
                for j,(t,a,b,h,v) in enumerate(self.cfg[-1]):
                    label(1200,y,t,17)
                    value=self.values[j]
                    if self.i==3 and j==0:value=[1,2,4][int(value)-1]
                    label(1540,y,f'{value:g}',17,cyan,True,'rm')
                    pos=1200+340*(self.values[j]-a)/(b-a)
                    d.line((1200,y+22,1540,y+22),'#384b62',4)
                    d.line((1200,y+22,pos,y+22),cyan,4)
                    d.ellipse((pos-6,y+16,pos+6,y+28),fill=cyan)
                    self.buttons.append((1192,y+8,1548,y+36,j))
                    y+=54
                d.line((1200,y,1540,y),'#32435a')
                for j,t in enumerate(self.info()):label(1200,y+28+j*29,t,16,cyan if j==0 else white)
            d.rounded_rectangle((31,812,1568,880),18,panel)
            for x,w,t,k,on in [(48,88,'播放' if self.pause else '暂停','space',True),(145,72,'单步','n',False),(226,72,'重置','r',False),(307,88,f'{self.rate:g}×','s',False),(404,76,'轨迹','t',self.trace),(489,76,'辉光','g',self.r.glow),(1226,86,'截图','p',False),(1321,86,'CSV','c',False),(1416,132,'停止录制' if self.movie else '录制 MP4','v',bool(self.movie))]:
                button(x,826,w,t,k,on)
            text='静态场    /    拖动点电荷' if self.i==4 else f't   {self.steps*self.s.dt:.3f} {unit}      Δt   {self.s.dt:.5f} {unit}'
            label(607,845,text,17)
            label(1168,845,f'{self.fps:.0f} FPS',17,cyan,False,'rm')
            label(1150,777,'F  隐藏界面    ·    L  慢放    ·    H  视角复位',15,grey,False,'rm')
            label(49,777,self.msg if time.perf_counter()<self.until else ['双核引力   /   示踪粒子近似','拖动旋转   ·   右键平移   ·   滚轮缩放','点击水面添加波源','白点固定   ·   拖动旋转视角','拖动电荷   ·   箭头表示场方向','绿色线段表示瞬时速度','点击倍率切换慢放'][self.i],17,grey)
        self.r.ui.write(im.tobytes())
        self.dirty=False
    def draw(self,present=True):
        shift=np.array([-184,0]) if self.teach else np.zeros(2)
        if self.i==4:shift[0]+=65 if self.teach else 90
        track=1 if self.i else min(1,740/max(1,self.steps))**.77
        self.r.camera(self.scale*self.zoom*track*(.84 if self.teach else 1),self.az,self.el,self.pan+shift)
        key=(self.s,self.s.p.tobytes(),self.r.scale,self.r.center.tobytes()) if self.i==4 else None
        if key is None or key!=getattr(self,'field_cache',None):self.r.scene(self.s,self.history if self.trace else ())
        self.field_cache=key
        self.r.finish(self.i==0,present)
        if self.shot:
            self.r.image().save(name('.png'))
            self.shot=False
            self.notice('截图已保存到 output')
    def notice(self,msg):
        self.msg=msg
        self.until=time.perf_counter()+2
        self.dirty=True
    def action(self,k):
        self.dirty=True
        if k in list('1234567'):self.select(int(k)-1)
        elif k=='tab':self.teach=not self.teach
        elif k=='f':self.clean=not self.clean
        elif k=='r':self.reset()
        elif k=='space':self.pause=not self.pause
        elif k=='n':self.pause=True;self.advance(1) if self.i!=4 else None
        elif k=='s':
            rates=[.1,.25,.5,1,2]
            self.rate=next((x for x in rates if x>self.rate),.1)
        elif k=='l':self.rate=.1
        elif k=='t':self.trace=not self.trace
        elif k=='g':self.r.glow=not self.r.glow
        elif k=='h':self.home()
        elif k=='p':self.shot=True
        elif k=='c':
            self.sample()
            with name('.csv').open('w',newline='',encoding='utf-8-sig') as f:
                w=csv.DictWriter(f,self.log[0].keys())
                w.writeheader()
                w.writerows(self.log)
            self.notice('本轮数据已保存到 output')
        elif k=='v':
            if self.movie:
                movie,self.movie=self.movie,None
                close_video(movie)
                self.notice('视频已保存到 output')
            else:
                self.movie=encoder(name('.mp4'))
                self.nextframe=time.perf_counter()
    def key(self,w,k,sc,a,mods):
        if a==glfw.PRESS:
            if k==256:glfw.set_window_should_close(w,True)
            else:self.action({32:'space',258:'tab'}.get(k,chr(k).lower() if 0<=k<128 else ''))
    def xy(self):
        return np.array(glfw.get_cursor_pos(self.win))*[1600,900]/np.maximum(1,glfw.get_window_size(self.win))
    def mouse(self,w,b,a,mods):
        if a==glfw.RELEASE:
            if isinstance(self.drag,int):self.reset()
            self.drag=None
            return
        x,y=self.last=self.xy()
        for l,t,r,d,key in self.buttons:
            if l<=x<=r and t<=y<=d:
                if key=='tab':
                    if (x>=1436)!=self.teach:self.action('tab')
                elif isinstance(key,int):
                    self.drag=key
                    self.move(w,x,y)
                else:self.action(key)
                return
        if b==1:self.drag='pan'
        elif self.i==4:
            q=self.r.plane([x,y],[0,1])
            self.charge=np.linalg.norm(self.s.p[:,:2]-q,axis=1).argmin()
            self.drag='charge'
            self.move(w,x,y)
        elif self.i==2 and b==0:
            j,i=np.rint(self.r.plane([x,y],[0,2])/.04+64).astype(int)
            if 0<i<128 and 0<j<128 and (i,j) not in self.s.sources:self.s.sources.append((int(i),int(j)))
        else:self.drag='rotate'
    def move(self,w,x,y):
        if self.drag is None:return
        q=self.xy()
        dx,dy=q-self.last
        self.last=q
        if isinstance(self.drag,int):
            _,a,b,h,_=self.cfg[-1][self.drag]
            self.values[self.drag]=round(a+h*round(np.clip((q[0]-1200)/340,0,1)*(b-a)/h),6)
            self.dirty=True
        elif self.drag=='pan':self.pan+=[dx,-dy]
        elif self.drag=='rotate':
            self.az+=dx*.32
            self.el=np.clip(self.el+dy*.32,-89,89)
        elif self.drag=='charge':
            self.s.p[self.charge,:2]=np.clip(self.r.plane(q,[0,1]),[-4.8,-2.8],[4.8,2.8])
            self.sample()
            self.dirty=True
    def run(self,limit=None):
        now=mark=time.perf_counter()
        update=0
        frames=0
        try:
            while not glfw.window_should_close(self.win):
                glfw.poll_events()
                old,now=now,time.perf_counter()
                if not isinstance(self.drag,int):self.tick(now-old)
                if self.dirty or (now>=update and not self.clean):
                    self.hud()
                    update=now+.16
                self.draw()
                err=self.c.error
                if err!='GL_NO_ERROR':raise RuntimeError(err)
                if self.movie and now>=self.nextframe:
                    data=self.r.out.read()
                    for _ in range(min(6,1+int((now-self.nextframe)*30))):
                        self.movie.stdin.write(data)
                        self.nextframe+=1/30
                glfw.swap_buffers(self.win)
                frames+=1
                if now-mark>.5:
                    self.fps=frames/(now-mark)
                    mark=now
                    frames=0
                if limit is not None:
                    limit-=1
                    if not limit:break
                wait=1/120-(time.perf_counter()-now)
                if wait>.001:time.sleep(wait)
        finally:
            if self.movie:close_video(self.movie)
            glfw.terminate()

if __name__=='__main__':Lab().run(100 if '--smoke' in sys.argv else None)




