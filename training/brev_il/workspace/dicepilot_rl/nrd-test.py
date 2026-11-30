exec(open('/rl/quality-test.py').read().split('cases=[')[0])
for mode,rr in [(5,True),(6,True),(5,False),(6,False),(4,True)]:
    vals={'/rtx-transient/post/aa/limitedOps':False,'/rtx/post/aa/op':0,'/rtx-transient/dldenoiser/enabled':rr,'/rtx/directLighting/sampledLighting/denoisingTechnique':mode,'/rtx/directLighting/sampledLighting/samplesPerPixel':1,'/rtx/directLighting/sampledLighting/enabled':True,'/rtx/indirectDiffuse/enabled':True,'/rtx/directLighting/sampledLighting/irradiance/denoiser/enabled':False}
    conn.send(('render_probe',(vals,100)));measure(f'explicit-nrd{mode}-rr{rr}',conn.recv())
