"""Regenerate from archived experimental summaries."""
from style import *
X=D.parents[1]/'experiments'
def load(q):return json.loads(q.read_text())
def x(i,f):return load(next(X.glob(i+'*/results/'+f+'.json')))
ev=lambda k:load(D/'evidence'/('E'+k+'.json'))
fig(3)
panel(.006,.949,'(a)   Representations and routing')
for xx,t in zip([.005,.295,.694],['Input tensors','Adapted encoders','Available experts']):label(xx,.843,t,blue,bold=True)
block(.005,.595,.205,.16,'Audio\n16 kHz mono')
block(.005,.343,.205,.16,'Face track\n8 × 336 × 336')
block(.294,.684,.327,.108,'A3   HuBERT-L · 4 layers + attn.')
block(.294,.519,.327,.123,'Qwen2.5-Omni-7B\nQ mix  ·  NF4 + LoRA')
block(.294,.359,.327,.119,'V2   CLIP ViT-L/14\ntemporal attention')
block(.294,.223,.327,.092,'V1   facial expert')
for a,b in [(.69,.74),(.642,.60),(.465,.556),(.427,.414),(.38,.265)]:arrow(.21,a,.294,b)
block(.69,.30,.305,.487,'AV    Q-AV + A3 + V2\n\nA      Q-A + A3\n\nV      Q-V + V2 + V1',teal)
for y in [.74,.578,.417,.268]:arrow(.621,y,.69,max(y,.33))
arrow(.84,.3,.84,.186)
panel(.005,.23,'(b)   Decision')
for xx,ww,ss in [(.685,.31,'H3 / H-A / H-V\nlog-linear fusion'),(.353,.265,'Neutral offset\nOP-N'),(.005,.281,'R90 (speech) / R80 (V)\nLabel or abstention')]:
 block(xx,.017,ww,.166,ss,blue)
arrow(.685,.10,.618,.10);arrow(.353,.1,.286,.1)
save('fig1_architecture')
fig(2.53)
panel(.004,.943,'(a)   Development and parameter estimation')
block(.005,.382,.267,.219,'EmotionTalk development\n16,366 turns · 15 speakers')
block(.351,.733,.269,.135,'Training · 13,100 / 12')
block(.351,.524,.269,.135,'FMH · 3,266 / 3')
block(.714,.726,.28,.15,'Adapter and heads\nCorpus-specific masks')
block(.714,.473,.28,.177,'Fusion · 6,533 OOF + FMH\nThresholds · FMH')
block(.004,.707,.266,.145,'MER2026 · 9,386 clips\nSix native labels',teal)
for y,Y in [(.573,.748),(.478,.556)]:arrow(.272,y,.351,Y)
arrow(.62,.802,.714,.802);arrow(.62,.591,.714,.57);arrow(.855,.726,.855,.65)
arrow(.27,.78,.351,.82,teal)
panel(.004,.311,'(b)   Frozen evaluation')
block(.005,.01,.301,.21,'ET-test · 1,929 turns\n4 held-out speakers',teal)
block(.362,.01,.272,.21,'Fixed H3 bundle\nClip and stream tests')
block(.692,.01,.302,.21,'CH-SIMS v2 · 1,034 clips\n142 source videos',teal)
arrow(.306,.112,.362,.112);arrow(.692,.112,.634,.112);arrow(.733,.473,.565,.222)
save('fig2_protocol')
m=x('X03','main_table_complete');ci=x('X03','complete_speaker_intervals')
h=x('X03','H_QAV_A3_V2_metrics')['cv']['op_n']
rows=[]
for tag in ['V2_reference','A3_reference','E_best','Q_AV','H3','H_best']:
 point,lim=(h['macro_f1'],h['speaker_bootstrap_95']['macro_f1']) if tag=='H3' else (m[tag]['cv_op_n']['macro_f1'],ci[tag]['cv_op_n']['metrics']['macro_f1'])
 rows.append([point,lim['lower_95'],lim['upper_95']])
curve=x('X05','diagnostics_summary')['curves']['H3']['selective']['curve']
r3=ev('04')['data'];r4=ev('05')['data'];r5=x('X06b','r5')['data']
fig(2.93)
panel(.003,.948,'(a)   Speaker-held-out ablation')
a=axis(.157,.189,.302,.635)
for i,(v,lo,hi) in enumerate(rows):
 a.errorbar(v,5-i,xerr=[[v-lo],[hi-v]],c=blue if i==4 else ink,fmt='D' if i==4 else 'o',ms=5,capsize=2.6,lw=1.3)
a.set(yticks=range(6),yticklabels=['H-ref','H3','Q-AV','Specialists','A3','V2'],xlim=(.28,.735),xticks=[.3,.4,.5,.6,.7],ylim=(-.5,5.5),xlabel='OP-N macro-F1 (95% CI)')
a.grid(axis='x',c='#dedede',lw=.6)
panel(.51,.948,'(b)   Selective prediction')
b=axis(.604,.61,.37,.247)
b.plot(np.array(curve['coverage'])*100,curve['risk'],color=blue)
b.set(xlim=(0,100),ylim=(0,.30),yticks=[0,.15,.3],ylabel='Risk',xticks=[0,25,50,75,100])
b.text(.03,.76,'Development',transform=b.transAxes)
c=axis(.604,.189,.37,.247)
c.plot([r3['coverage']['new']*100,100],[r3['r90']['new_macro_f1'],r3['op_n']['new_macro_f1']],'o--',color=blue)
c.set(xlim=(85,102),xticks=[85,90,95,100],xlabel='Coverage (%)',ylabel='Macro-F1',ylim=(.639,.648),yticks=[.64,.645])
c.text(85.5,.646,'ET-test');c.text(90,.6396,'R90');c.text(94,.6458,'OP-N')
save('fig3_ablation')
fig(2.48)
panel(.005,.942,'(a)   Boundary sensitivity')
panel(.596,.942,'(b)   Alignment and false positives')
a=axis(.07,.224,.487,.518)
r=[r4[k] for k in ['correct_boundaries','vad']]
for i,d in enumerate(r):
 a.bar(np.arange(7)+.19*(2*i-1),d['class_f1'].values(),.37,color=[pink,sky][i],edgecolor=ink,lw=.65,hatch=['//',''][i],label=['Oracle','VAD'][i])
a.set(xticks=range(7),xticklabels=['Neu','Joy','Sad','Ang','Fear','Dis','Sur'],ylabel='Class F1',ylim=(0,.9),yticks=[0,.2,.4,.6,.8])
a.legend(loc='lower center',bbox_to_anchor=(.5,1),ncol=2,borderaxespad=0)
label(.307,.035,'ET-test  ·  1,929 utterances',ha='center')
b=axis(.718,.48,.268,.359)
for i,(k,v) in enumerate(list(r4['groups'].items())[1:]):
 b.barh(3-i,v['n'],color=blue if i==0 else '#c4c4c4',edgecolor=ink,lw=.6)
 b.text(v['n']+40,3-i,f"{v['n']:,}",va='center',fontsize=8)
b.set(yticks=range(4),yticklabels=['Both','Split','Merged','1-to-1'],xticks=[],xlim=(0,1830))
b.spines['bottom'].set_visible(False)
c=axis(.718,.215,.268,.17)
for i,v in enumerate(r):
 n=100*v['neutral_false_positive_rate'];c.barh(1-i,n,color=[pink,sky][i],height=.66,ec=ink,lw=.55)
 c.text(n+.3,1-i,f'{n:.2f}',va='center',size=8)
c.set(xlim=(0,17),yticks=[1,0],yticklabels=['Oracle','VAD'],xticks=[0,5,10,15],xlabel='Neutral FPR (%)')
save('fig4_boundaries')

fig(2.95)
panel(.006,.947,'(a)   CH-SIMS v2 transfer')
data=ev('24')['systems']
a=axis(.095,.40,.303,.419)
for i,(k,v) in enumerate(data.items()):
 val=v['pearson_available'];lo,hi=v['ci95']['pearson_available']
 a.errorbar(val,2-i,xerr=[[val-lo],[hi-val]],fmt=['D','o','s'][i],color=blue if not i else ink,ms=5,capsize=3)
a.set(xlim=(.55,.87),xticks=[.6,.7,.8],ylim=(-.45,2.45),yticks=[0,1,2],yticklabels=['H-V','H-A','H3'],xlabel='Pearson r (95% CI)')
label(.01,.152,'H3    r = 0.792   [0.756, 0.829]',blue,bold=True)
label(.01,.056,'Acc-2 = 81.89%   (n = 911)')
panel(.48,.947,'(b)   Streaming latency and backlog')
b=axis(.68,.194,.291,.655)
res=[r5[k] for k in ['latency_from_vad','latency_from_scheduled_vad','latency_from_truth_end']]+[ev('13')['by_category']['one_to_one']['truth_complete_delay']]+[r5[k] for k in ['input_lag','first_half_lag','second_half_lag']]
for i,d in enumerate(res):
 l,h=d['p50'],d['p95']
 b.plot([l,h],[6-i]*2,c=gray,lw=1)
 for w,marker,col in [(l,'o',blue),(h,'D',red)]: b.plot(w,6-i,marker,color=col,ms=4.7)
b.axhline(2.5,c='#bbbbbb',lw=.7)
b.set(xlim=(-.3,12.2),ylim=(-.55,6.55),xticks=[0,3,6,9,12],xlabel='Time (s)',yticks=range(7),yticklabels=['Lag · half 2','Lag · half 1','Input lag','1-to-1 end','All ends','Scheduled VAD','Actual VAD'])
b.legend([Line2D([],[],c=c,marker=m,ls='') for c,m in [(blue,'o'),(red,'D')]],['P50','P95'],loc='lower right',handlelength=.8)
save('fig5_transfer')
print(np.round(rows,4))

