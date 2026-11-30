exec(open('/rl/quality-test.py').read().split('cases=[')[0].replace('/rt1-check/','/exact4/'))
for tag, changes in [
 ('exact-cold',{}),
 ('rr-cycle-off',{'/rtx-transient/dldenoiser/enabled':False}),
 ('rr-cycle-on',{'/rtx-transient/dldenoiser/enabled':True}),
 ('force-rr',{'/rtx-transient/post/aa/limitedOps':True}),
 ('undo-limit',{'/rtx-transient/post/aa/limitedOps':False,'/rtx/post/aa/op':0}),
 ('classic-nrd',{'/rtx-transient/dldenoiser/enabled':False,'/rtx/directLighting/sampledLighting/denoisingTechnique':1}),
 ('classic-reblur',{'/rtx/directLighting/sampledLighting/denoisingTechnique':4}),
 ('aaoff-rr-last',{'/rtx-transient/dldenoiser/enabled':True}),
]:
    conn.send(('render_probe',(changes,70))); measure(tag,conn.recv())
