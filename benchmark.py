from studio import *
import pynvml as nv
import ctypes as ct
nv.nvmlInit()
device=nv.nvmlDeviceGetHandleByIndex(0)
def mem():return round(nv.nvmlDeviceGetMemoryInfo(device).used/2**20)
print('baseline device MiB',mem())
lab=Lab()
win=lab.win
print('window',glfw.get_framebuffer_size(win))
from benchmark_mem import process_memory
def run(sec):
    start=old=time.perf_counter()
    frames=0
    update=0
    while time.perf_counter()-start<sec:
        glfw.poll_events()
        now=time.perf_counter()
        lab.tick(now-old)
        old=now
        if now>=update:
            lab.hud()
            update=now+.16
        lab.draw()
        glfw.swap_buffers(win)
        frames+=1
        if frames%20==0:assert lab.c.error=='GL_NO_ERROR'
        wait=1/120-(time.perf_counter()-now)
        if wait>.001:time.sleep(wait)
    lab.c.finish()
    lab.fps=frames/(time.perf_counter()-start)
    return round(lab.fps,2)
with open('performance.csv','w',newline='') as f:
    w=csv.writer(f)
    w.writerow(['scene','count','dt','fps','device_MiB','process_dedicated_MiB'])
    for i,n in [(0,1),(0,5),(0,10),(0,30),(1,2),(2,16641),(3,1089),(4,2),(5,1),(6,2),(6,448)]:
        lab.select(i)
        if i==0:
            lab.values[4]=n
            lab.reset()
            lab.advance(640)
        if n==448:
            lab.values[2]=1
            lab.reset()
        run(.65)
        row=[i,n*10000 if not i else n,lab.s.dt if i!=4 else '-',run(2),mem(),process_memory()]
        print(row,flush=True)
        w.writerow(row)
        f.flush()
        if i==0 and n==10:
            lab.hud()
            lab.draw()
            lab.r.image().save(OUT/'cover.png')
glfw.terminate()

