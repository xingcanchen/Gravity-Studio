from studio import *
import tempfile
import studio
lab=Lab(True)
def click(x,y,end=None,b=0):
    lab.xy=lambda:np.array([x,y],float)
    lab.mouse(lab.win,b,glfw.PRESS,0)
    if end:
        lab.xy=lambda:np.array(end,float)
        lab.move(lab.win,*end)
    lab.mouse(lab.win,b,glfw.RELEASE,0)
    lab.hud()
    lab.draw()
    assert lab.c.error=='GL_NO_ERROR'
lab.hud()
lab.draw()
click(88,846)
step=lab.steps
lab.tick(.03)
assert lab.pause and lab.steps==step
click(173,842)
assert lab.steps==step+1
click(260,842)
assert lab.steps==0
a=lab.s.data.read(3200)
lab.advance(200)
lab.action('r')
assert a==lab.s.data.read(3200)
click(1500,36)
assert lab.teach
click(1230,200,(1460,200))
assert lab.values[0]>1
click(700,500,(830,480))
assert lab.az!=0
click(700,500,(775,400),1)
assert lab.pan[0]==75
for i in range(7):
    click(315+i*121,40)
    assert lab.i==i
    if i==2:
        click(615,450)
        assert len(lab.s.sources)==3
    if i==4:
        before=lab.s.p.copy()
        click(760,450,(900,370))
        assert np.any(lab.s.p!=before)
    lab.advance(30)
    lab.draw()
    lab.action('r')
    assert not lab.steps
print('pause / step / slider / camera / wave / field / 7 scenes passed')
with tempfile.TemporaryDirectory(dir='.') as tmp:
    studio.OUT=Path(tmp)
    click(94,846)
    click(1250,846)
    click(1350,846)
    click(1470,846)
    lab.run(100)
    assert len(list(Path(tmp).glob('*')))==3
    with next(Path(tmp).glob('*.csv')).open(encoding='utf-8-sig') as f:assert len(list(csv.reader(f)))>=3
    assert Image.open(next(Path(tmp).glob('*.png'))).size==(1920,1080)
    subprocess.run(['ffmpeg','-xerror','-v','error','-i',str(next(Path(tmp).glob('*.mp4'))),'-f','null','-'],check=True)
print('CSV PNG MP4 passed')
