"""Numerical replay and counterfactual probes. No live drivers or service calls."""
from style import *
from replay import *
import io,base64
for ext in ['svg','png']:
 shutil.copyfile(A/('mundiloop_affective_rua_architecture_en_2026-12-13.'+ext),F/('fig1_mundiloop_rua_architecture.'+ext))
# Preserve the approved raster as the sole image of the PDF wrapper.
with Image.open(F/'fig1_mundiloop_rua_architecture.png') as im:
 im.convert('RGB').save(F/'fig1_mundiloop_rua_architecture.pdf',resolution=400,quality=99,subsampling=0)
# Trace the resolver at statement boundaries, preserving its original class and code.
func=planner.resolve_seven_class_emotion
def probe(words,m,pk):
 prior=report['sample_responses']['ambiguous_multi_face']
 hist=[]
 def capture(frame,event,arg):
  if frame.f_code is func.__code__ and event=='line' and frame.f_lineno in lines:
   lines.remove(frame.f_lineno)
   hist.append([frame.f_locals['scores'][l] for l in labels])
  return capture
 src,n=inspect.getsourcelines(func)
 lines={n+i for i,line in enumerate(src) if line.strip().startswith(('lexical_hits:','has_any_lexical =','if utt_mean_rms is not','if prev_active_emotion =='))}
 sys.settrace(capture)
 try: answer=func(prior['coarse_emotion'],prior['distribution'],words,m,pk)
 finally:sys.settrace(None)
 assert len(hist)==4
 return answer[0],np.array(hist)
cases=[probe('哎😡',.014,.052),probe('生气😡',.11,.115),probe('你好',.052,.11)]
assert [c[0] for c in cases]==['sadness','anger','neutral']
fig(3.75)
panel(.005,.96,'(a)   Parallel acoustic paths')
# Analytical transfer for a signal without clipping.
a=axis(.107,.619,.377,.236)
xx=np.linspace(.001,.115,150);target_rms=json.loads((E.parent/'configs/calibration_local_override.json').read_text())['temporal_gate']['target_rms']
a.plot(xx,xx,c=blue);a.plot(xx,xx*target_rms/xx,'--',c=red)
a.set(xlim=(0,.12),ylim=(0,.125),xticks=[0,.046,.11],yticks=[0,.055,.11],xlabel='Input RMS',ylabel='Output RMS')
a.text(.003,.09,'Edge',color=blue);a.text(.064,.014,'Server',color=red)
block(.535,.735,.156,.13,'XVF3800\n16 kHz')
block(.772,.811,.22,.101,'Mean, peak RMS')
block(.772,.652,.22,.104,'Target 0.055')
block(.772,.503,.22,.095,'ASR + SER + H3',teal)
arrow(.691,.832,.772,.86);arrow(.691,.759,.772,.703);arrow(.884,.652,.884,.598)
panel(.005,.449,'(b)   Score evolution under fixed audiovisual evidence')
keys=['Neu','Joy','Sad','Ang','Sur','Fear','Dis']
for j,((answer,arr),s) in enumerate(zip(cases,['Soft sigh','Anger cue','Neutral speech'])):
 a=axis(.073+.319*j,.112,.27,.247)
 for k,(c,hatch) in enumerate(zip([gray,pink,green,blue],['','//','..',''])):
  a.bar(np.arange(7)+(k-1.5)*.20,arr[k],width=.195,ec=ink,lw=.42,color=c,hatch=hatch,label=['H3','+ words','+ tag','+ level'][k])
 a.set(xticks=range(7),xticklabels=keys,ylim=(0,1.18),yticks=[0,.5,1])
 a.tick_params(axis='x',labelsize=8,labelrotation=45)
 a.set_title(s,size=8.5,pad=2)
 if not j:a.set_ylabel('Score')
 else:a.set_yticklabels([])
plt.gcf().legend(*a.get_legend_handles_labels(),loc='center right',bbox_to_anchor=(1,.448),ncol=4,columnspacing=.65,handlelength=1,handletextpad=.35)
save('fig2_arbitration')

fig(4.44)
panel(.005,.962,'(a)   Sagittal geometry and yaw limits')
for j,l in enumerate(['neutral','sadness','surprise']):
 a=axis(.088+j*.213,.56,.177,.26)
 b=selected[labels.index(l)];q=target(b);fk=kin.forward_kinematics(q)
 pos=lambda p:[np.dot(p[:2],[np.cos(q[0]),np.sin(q[0])]),p[2]]
 pts=np.array([[0,0],[0,.11065]]+[pos(fk[k]) for k in ('elbow','forearm','wrist_angle','wrist_rotate','ee_gripper')])
 a.add_patch(Rectangle((-.35,.035),.7,.485,fill=False,ls='--',ec=red,lw=.92))
 a.plot(*pts.T,'o-',c=ink,ms=3,lw=1.4)
 cam=fk['wrist_d455'];cc=pos(cam);end=pos(cam+.115*fk['T_ee'][:3,0])
 a.plot(*np.vstack([pts[-2],cc]).T,c=teal);a.plot(*cc,'s',ms=4,c=blue)
 a.annotate('',xy=end,xytext=cc,arrowprops={'arrowstyle':'->','lw':1.45,'color':blue,'shrinkA':0,'shrinkB':0})
 a.set(xlim=(-.38,.38),ylim=(0,.574),xticks=[-.35,0,.35],xticklabels=['−.35','0','.35'],yticks=[.035,.25,.52])
 a.set_aspect('equal');a.set_title(l.title(),size=8.5,pad=3)
 if j:a.set_yticklabels([])
 else:a.set_ylabel('z (m)')
label(.391,.487,'Signed reach in the waist plane (m)',ha='center')
a=axis(.751,.579,.235,.236);a.set_aspect('equal');a.axis('off')
th=np.linspace(*g.yaw_limits_rad,100);a.fill(np.r_[0,np.sin(th),0],np.r_[0,np.cos(th),0],fc='#e5eff9',ec=blue)
a.annotate('',xy=(np.sin(g.locked_yaw_rad),np.cos(g.locked_yaw_rad)),xytext=(0,0),arrowprops={'arrowstyle':'->','color':ink})
label(.87,.864,'Waist yaw',ha='center')
label(.87,.573,'−1.75 to +1.75 rad',ha='center')
panel(.005,.409,'(b)   Gaze-relative signatures')
a=axis(.128,.091,.703,.275)
norm=values/np.maximum(abs(values).max(axis=0),1e-9)
im=a.pcolormesh(np.arange(7)-.5,np.arange(8)-.5,norm,cmap=LinearSegmentedColormap.from_list('signed',[red,'white',blue]),vmin=-1,vmax=1,shading='flat');a.invert_yaxis()
for i,r in enumerate(values):
 for j,v in enumerate(r):
  a.text(j,i,'0' if not v else f'{v:+.2f}' if j in [0,1,5] else f'{v:+.0f}',ha='center',va='center',fontsize=8,color='white' if abs(norm[i,j])>.64 else ink)
a.set(yticks=range(7),yticklabels=[l.title() for l in labels],xticks=range(6),xticklabels=['Lean','Height','Pitch (°)','Tilt (°)','Gaze (°)','Tempo'])
a.spines[:].set_visible(False);a.tick_params(length=0,pad=4)
cb=plt.colorbar(im,cax=axis(.872,.098,.022,.26),ticks=[-1,0,1]);cb.set_label('Scaled value')
cb.solids.set_rasterized(False)
save('fig3_postures')

out,r,z,margins=audit()
def motion(l):
 w,u=track(l);_,v=track(l,2)
 q=np.vstack([w[0],u,v]);t=np.arange(len(q))/hz
 return t,q,len(u)
t,q,cut=motion('surprise')
v=np.diff(q,axis=0)*hz
i=250+np.argmax(abs(v[250:cut,5]))
gain,cap,params=brake_constants()
goal=q[i+1]+np.clip(gain*v[i],-cap,cap)
assert kin.rehearse_trajectory([q[i+1],goal]).ok
stop=kin.generate_cosine_segment(q[i+1],goal,control_hz=hz,**params)
fig(4.51)
panel(.004,.964,'(a)   Dependency schedule')
a=axis(.203,.72,.768,.188)
lag=cats['AV_H3']['p50']/1000
for j,(start,dt,c) in enumerate([(-lag,lag,gray),(0,t[cut],blue),(0,t[cut],'white'),(t[cut],t[-1]-t[cut],teal)]):
 a.barh(3-j,dt,left=start,height=.65,edgecolor=ink,lw=.65,color=c,hatch='///' if j==2 else '')
a.set(yticks=range(4),yticklabels=['Act 2 fallback','Planning window','Act 1','AV request'],xticks=[-lag,0,2,4,5.65,8,10.64],xticklabels=['−0.65','0','2','4','5.65','8','10.64'],xlim=(-1,11),xlabel='Time relative to opening dispatch (s)')
a.axvline(t[cut],c=ink,lw=.9,ls=':')
panel(.004,.58,'(b)   Wrist rotation at 100 Hz')
panel(.541,.58,'(c)   Voice preemption')
for j,(series,name) in enumerate([(q[:,5],'Angle (rad)'),(v[:,5],'Rate (rad/s)')]):
 a=axis(.108,.365-j*.247,.354,.159)
 a.plot(t[-len(series):],series,color=blue)
 a.axvline(t[cut],c=red,ls='--',lw=1)
 a.set(xlim=(0,t[-1]),ylim=(-.69,.69),xticks=[0,2,4,6,8,10],yticks=[-.5,0,.5],ylabel=name)
 if j:a.set_xlabel('Time (s)')
 else:a.text(2,.1,'Act 1');a.text(6.6,-.44,'Act 2')
a=axis(.662,.394,.302,.13)
a.barh([0,1],[.052,.014],color=[blue,gray],ec=ink,lw=.6,height=.57)
a.set(yticks=[0,1],yticklabels=['Motion','Idle'],xticks=[0,.014,.052],xlim=(0,.061),xlabel='Minimum RMS')
b=axis(.662,.118,.302,.155)
tt=np.arange(len(stop)+1)/hz
vv=abs(goal[5]-q[i+1,5])*np.pi/(2*tt[-1])*np.sin(np.pi*tt/tt[-1])
b.plot(tt*1000,vv,'o-',c=red,ms=3)
b.set(xlim=(0,110),xticks=[0,50,110],ylim=(0,.32),yticks=[0,.15,.3],ylabel='Speed (rad/s)',xlabel='Hover time (ms)')
save('fig4_timing')

fig(3.94)
panel(.005,.958,'(a)   Serving latency and memory')
a=axis(.142,.605,.397,.278)
for j,(key,ma,col) in enumerate([('mean','s',teal),('p50','o',blue),('p95','D',red),('max','|',ink)]):
 a.plot([c[key] for c in cats.values()],np.arange(5,-1,-1)+.17*(1.5-j),ma,ms=4.3,color=col,label=['Mean','P50','P95','Max'][j])
a.set(yticks=range(6),yticklabels=['Override','Speaker','Faces','Video','Audio','AV'],xticks=[400,500,600,700,800],xlim=(350,850),xlabel='Request time (ms)')
a.grid(axis='x',c='#dddddd',lw=.6)
a.legend(ncol=4,loc='lower left',bbox_to_anchor=(-.36,-.63),columnspacing=.8,handlelength=1,handletextpad=.4)
a=axis(.687,.605,.282,.24)
trace=report['vram_audit']['trace'][1:]
a.plot([u['step'] for u in trace],[u['vram_allocated_gib'] for u in trace],'-o',color=blue,ms=4)
a.set(xlim=(-1,52),xticks=[1,10,20,30,40,50],ylim=(11.618,11.624),yticks=[11.619,11.6211,11.623],yticklabels=['11.619','11.6211','11.623'],ylabel='VRAM (GiB)',xlabel='Request index')
a.set_title('Drift  0.0000 GiB',size=8.5)
panel(.005,.377,'(b)   Joint limits and distal workspace')
a=axis(.092,.121,.367,.199)
a.plot(np.arange(len(margins)),margins,color=blue,lw=1)
a.axhline(5,ls='--',c=red,lw=.95)
a.set(ylim=(0,margins.max()*1.08),yticks=[5,25,45],xlim=(0,9027),xticks=[0,3000,6000,9027],xlabel='Replay state',ylabel='Margin (°)')
a.text(2100,9.2,'Minimum 18.14°',fontsize=8)
b=axis(.61,.121,.363,.199)
for k in [0,1,2,3,5,4]:
 b.plot(r[:,k],z[:,k],'.',ms=.72,color=blue if k==4 else gray,alpha=.75,markeredgewidth=0)
b.add_patch(Rectangle((0,.035),.35,.485,ec=red,fill=False,lw=.95,ls='--'))
b.set(xlim=(-.01,.367),ylim=(0,.57),xticks=[0,.15,.35],yticks=[.035,.25,.52],yticklabels=['.035','.25','.52'],xlabel='Radius (m)',ylabel='Height (m)')
save('fig5_benchmark')
fig(4.65)
panel(.005,.967,'(a)   Hardware')
panel(.345,.967,'(b)   Wrist roll (°)')
panel(.712,.967,'(c)   Pitch offset (°)')
for i,l in enumerate(labels):
 y=.833-.117*i
 ax=axis(.003,y-.003,.137,.11);ax.imshow(Image.open(photos[i]));ax.axis('off')
 label(.149,y+.045,l.title(),bold=True)
 if i:
  t,q,k=motion(l);p=np.degrees(g.locked_world_pitch_rad-q[:,1]-q[:,2]-q[:,4])
 else:t=np.array([0,1]);q=np.zeros((2,6));k=1;p=np.zeros(2)
 for j,series in enumerate([np.degrees(q[:,5]),p]):
  a=axis(.335+.359*j,y+.004,.289,.091)
  a.axhline(0,lw=.58,c='#bdbdbd')
  a.plot(t[:k+1]/t[-1],series[:k+1],c=blue,lw=1.2)
  if i:
   a.plot(t[k:]/t[-1],series[k:],c=red,ls='--',lw=1.15);a.axvline(t[k]/t[-1],c=gray,lw=.6,ls=':')
  a.set(xlim=(0,1),ylim=(-49,42),xticks=[0,.5,1] if i==6 else [],yticks=[-30,30],yticklabels=['−30','30'])
  a.tick_params(labelsize=8)
  a.spines['bottom'].set_visible(i==6)
label(.499,.022,'Normalized program time    ·    solid: opening    /    dashed: continuation',ha='center')
save('fig6_repertoire')
out['counterfactual_scores']={k:dict(order=list(labels),scores=v.tolist()) for k,v in cases}
out['hover']={'steps':len(stop),'event_s':float((250+np.argmax(abs(v[250:cut,5]))+1)/hz)}
(D/'replay.json').write_text(json.dumps(out,indent=2)+'\n')


# Archived model comparisons. All drawings below are vector artists.
def archive(name):
 return json.loads((D.parents[2]/'benchmark_suite_v1/results'/(name+'.json')).read_text())
turns=archive('ml1_turn_arbitration')
ablate=archive('ml4_system_ablation')
models=['SenseVoiceSmall','emotion2vec+ L','EmotiEffLib-B0','LibreFace','Late fusion','VL-7B','Omni-3B','Omni-7B','R1-Omni','HumanOmni','MiniCPM-o','H3','MundiLoop']
items=sorted(zip(models,turns.values()),key=lambda t:-t[1]['overall_action_acc'])
fig(4.32)
for j,(col,name) in enumerate([('overall_action_acc','(a)   Action accuracy'),('overall_macro_f1','(b)   Expression recognition')]):
 panel(.004 if j==0 else .617,.955,name)
 a=axis(.222 if not j else .62,.123,.307,.76)
 a.set(ylim=(12.6,-.6),yticks=range(13),yticklabels=[t[0] for t in items] if not j else [],xlim=(32,83) if not j else (18,83),xticks=[40,60,80] if not j else [20,40,60,80],xlabel=['Accuracy (%)','Macro-F1 (%)'][j])
 a.grid(axis='x',c='#dddddd',lw=.55)
 for i,(key,rec) in enumerate(items):
  v=rec[col]*100;lo,hi=np.array(rec[col+'_ci95'])*100
  c=[blue,teal,gray][min(i,2)]
  a.errorbar(v,i,xerr=[[v-lo],[hi-v]],c=c,fmt=['D','s','o'][min(i,2)],ms=4,capsize=2,lw=1.1)
  a.text(1.01,i,f'{v:.2f}',ha='left',va='center',transform=a.get_yaxis_transform(),fontsize=8,color=ink)
save('fig7_arbitration_benchmark')

runs=archive('ml2_summary_all')
sched=archive('ml3_scheduling_and_preemption')
names=['DeepSeek_V3','DeepSeek_R1','Qwen25_Omni_7B','Qwen25_VL_7B','Qwen3_14B','Qwen3_8B']
codes=['V3','R1','Omni','VL','14B','8B']
fig(4.05)
panel(.002,.954,'(a)   Terminal gaze error')
panel(.514,.954,'(b)   First motion')
a=axis(.094,.583,.361,.297)
b=axis(.612,.583,.364,.297)
for ax in [a,b]:
 ax.set(yticks=range(6),yticklabels=codes,ylim=(5.55,-.55))
 ax.grid(axis='x',c='#dddddd',lw=.5)
for j,(variant,col,sym,title) in enumerate([('direct_joint',red,'o','Joint'),('base_unanchored',gray,'s','Base'),('mundiloop_rua',blue,'D','Gaze')]):
 points=[next(r['gaze_error_mean_deg'] for r in runs if r['backbone']==m and r['paradigm']==variant) for m in names]
 a.plot(points,np.arange(6)+(j-1)*.2,marker=sym,ls='none',color=col,ms=4,label=title)
a.set(xlim=(-3,57),xticks=[0,15,30,45],xlabel='Mean error (°)')
a.legend(loc='lower center',bbox_to_anchor=(.5,.99),ncol=3,handlelength=.7,columnspacing=.7,handletextpad=.3,borderaxespad=0,fontsize=8)
times=[next(r['ttfm_p50_s'] for r in sched['scheduling_comparison'] if r['backbone']==m and r['scheduler']=='Sequential_Blocking') for m in names]
for i,val in enumerate(times):
 b.plot([.666,val],[i,i],c=gray,lw=1)
for vals,c,m,s in [(times,red,'o','Blocking'),([.666]*6,blue,'D','AV'),([.042]*6,teal,'s','Glance')]:
 b.plot(vals,range(6),marker=m,ls='none',color=c,ms=4,label=s)
b.set(xlim=(-.28,7),xlabel='Median onset (s)',xticks=[0,2,4,6])
b.legend(loc='lower center',bbox_to_anchor=(.5,.99),ncol=3,handlelength=.7,columnspacing=.7,handletextpad=.3,borderaxespad=0,fontsize=8)
panel(.002,.404,'(c)   Peak jerk at 100 Hz')
panel(.514,.404,'(d)   Thread preemption')
a=axis(.095,.139,.36,.217)
for key,marker,col,title in [('Naive_Async_Overwrite','o',red,'Overwrite'),('MundiLoop_DualSpeed_AV','D',blue,'Dual')]:
 v=[next(r['peak_jerk_p95_rad_s3'] for r in sched['scheduling_comparison'] if r['backbone']==m and r['scheduler']==key) for m in names]
 a.plot(range(6),v,ls='none',marker=marker,ms=4,c=col,label=title)
a.set(yscale='log',yticks=[100,1000,10000],ylim=(90,17000),ylabel='P95 (rad/s³)',xticks=range(6),xticklabels=codes,xlim=(-.4,5.4))
a.tick_params(axis='x',labelsize=7.9)
a.legend(loc='center',ncol=2,handlelength=.7,columnspacing=.75,handletextpad=.35)
b=axis(.612,.139,.364,.217)
pts=sched['live_100hz_preemption']['trials']
b.scatter([r['reaction_latency_ms'] for r in pts],[r['cartesian_slip_mm'] for r in pts],s=14,facecolor='white',edgecolor=blue,lw=1)
b.set(xlim=(0,10),ylim=(-.5,16),yticks=[0,5,10,15],xlabel='Reaction time (ms)',ylabel='Slip (mm)')
save('fig8_paradigm_and_scheduling')

