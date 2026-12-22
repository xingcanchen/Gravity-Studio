from studio import *
video=OUT/'Gravity_Studio.mp4'
args=['ffprobe','-v','error','-show_streams','-of','json',str(video)]
s=json.loads(subprocess.check_output(args))['streams'][0]
print(s['codec_name'],s['width'],s['height'],s['r_frame_rate'],s['nb_frames'],s['duration'])
assert (s['width'],s['height'],s['r_frame_rate'],int(s['nb_frames']),float(s['duration']))==(1920,1080,'30/1',1800,60.)
p=subprocess.Popen(['ffmpeg','-xerror','-v','error','-i',str(video),'-vf','scale=320:180','-pix_fmt','gray','-f','rawvideo','-'],stdout=subprocess.PIPE)
prev=None
diff=[]
for i in range(1800):
    f=np.frombuffer(p.stdout.read(320*180),np.uint8).reshape(180,320).astype(float)
    assert f.max()>150 and f.std()>4
    if i:diff.append(abs(f-prev).mean())
    prev=f
assert not p.stdout.read() and not p.wait()
print('1800 frames decoded, identical pairs',sum(x==0 for x in diff),'max adjacent mean change',max(diff))
print('largest cuts at',sorted((np.argsort(diff)[-7:]+1).tolist()))
