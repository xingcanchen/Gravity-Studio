from studio import *
lab=Lab(True)
clips=[
(0,14,160,1100,'十万颗示踪星绕双核运动，近掠后拉出两道潮汐尾'),
(1,7,0,1140,'等质量双星   /   无软化，解析周期 4.44288 T'),
(2,8,0,570,'同相双源   /   波峰相遇时叠加，到边界后反射'),
(3,7,0,450,'重力与风   /   两个固定点，球面约束逐步修正穿透'),
(4,5,0,0,'移动负电荷   /   箭头指示电场方向，曲线连接等电势点'),
(5,7,0,720,'均匀磁场   /   速度方向持续改变，速率保持不变'),
(6,6,0,580,'双球慢放   /   恢复系数为 1，碰撞前后总动能相等'),
(6,6,0,1060,'448 个圆盘   /   只在相邻网格中寻找接触对')]
folder=Path('segments')
folder.mkdir(exist_ok=True)
manifest=[]
for j,(i,seconds,start,count,caption) in enumerate(clips):
    path=folder/f'part{j}.mp4'
    manifest.append("file '"+path.as_posix()+"'")
    if str(j) not in sys.argv and '--resume' in sys.argv and path.exists():continue
    lab.select(i)
    if j==7:
        lab.values[2]=1
        lab.reset()
    lab.advance(start)
    enc=encoder(folder/'active.mp4')
    for frame in range(seconds*30):
        t=frame/(seconds*30-1)
        lab.advance(round(t*count)+start-lab.steps)
        if i==0:
            lab.az=-9+18*t
            lab.el=30-12*t
            lab.scale=122
        if i==1:lab.az=16*t
        if i==2:lab.az=-22+38*t
        if i==3:lab.az=-38+72*t
        if i==4:lab.s.p[1,:2]=[1.5+.65*np.sin(t*2*np.pi),1.45*np.sin(t*2*np.pi)]
        if i==5:lab.scale=228
        if frame%3==0:lab.hud(True,caption)
        lab.draw(False)
        enc.stdin.write(lab.r.out.read())
    close_video(enc)
    (folder/'active.mp4').replace(path)
    print('completed',j,flush=True)
Path('concat.txt').write_text('\n'.join(manifest))
subprocess.run(['ffmpeg','-loglevel','error','-y','-f','concat','-safe','0','-i','concat.txt','-c','copy','-movflags','+faststart','output/Gravity_Studio.mp4'],check=True)
