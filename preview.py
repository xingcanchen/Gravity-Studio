from galaxy import *
from render import Renderer,Image
win,c=context()
r=Renderer(c)
out=Image.new('RGB',(1440,1080))
for j,(b,u) in enumerate([(2.5,.93),(2.9,.88),(2.3,1.15)]):
    g=Galaxy(c,b=b,u=u)
    r.camera(85,0,27)
    for i in range(8):
        for _ in range(150):g.step()
        r.scene(g)
        r.finish(True,False)
        if i==4 and j==0:
            r.image().resize((960,540)).save('one.png')
            z=np.frombuffer(r.tex.read(),np.float16).reshape(-1,4);print(z.max(0),z.sum(0,dtype=float),c.error)
        out.paste(r.image().resize((360,202)),((i%4)*360,(j*2+i//4)*180))
    g.release()
out.save('look.jpg',quality=93)

