from studio import *
from benchmark_mem import process_memory
lab=Lab(True)
times=[]
for j in range(12):
    lab.select(0)
    lab.values[4]=30
    lab.reset()
    for i in range(50):
        lab.advance(30)
        lab.draw()
        assert lab.c.error=='GL_NO_ERROR'
    lab.c.finish()
    times.append(process_memory())
    assert 0<times[-1]<1024
    lab.select(2)
    lab.advance(10)
    lab.draw()
print('12 x 1500 steps at 300k, dedicated MiB',times)
assert max(times[2:])-min(times[2:])<128
lab.select(0)
lab.s.data.write(np.array([np.nan],'f4').tobytes(),offset=0)
try:lab.advance(1)
except AssertionError:print('GPU NaN injected and caught')
else:raise AssertionError('missed NaN')
lab.select(6)
lab.s.p[0,0]=200
try:lab.advance(1)
except ValueError:print('grid bounds caught')
else:raise AssertionError('missed grid overflow')
glfw.terminate()
