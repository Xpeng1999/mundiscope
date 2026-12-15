"""Print sizes at 160 mm width."""
from pathlib import Path
import json
import numpy as np
import matplotlib as mpl
mpl.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle,FancyArrowPatch
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.lines import Line2D
D=Path(__file__).resolve().parents[1]
F=D/'figures'
blue,sky,teal,red,pink,green,gray,ink='#0F4D92','#3775BA','#42949E','#B64342','#F6CFCB','#AADCA9','#767676','#272727'
mpl.rcParams.update({'font.family':['Arial','Helvetica','DejaVu Sans'],'font.size':8.5,'axes.linewidth':.95,
 'axes.spines.top':False,'axes.spines.right':False,'axes.labelpad':2,'legend.frameon':False,
 'xtick.major.size':3,'ytick.major.size':3,'xtick.major.pad':2,'ytick.major.pad':2,'legend.fontsize':8,
 'text.color':ink,'axes.edgecolor':ink,'svg.fonttype':'none','svg.hashsalt':'mundiscope','pdf.fonttype':42,
 'hatch.linewidth':.55,'axes.axisbelow':True,'lines.linewidth':1.45,'mathtext.fontset':'dejavusans'})
def fig(h):return plt.figure(figsize=(160/25.4,h),facecolor='white')
def label(x,y,s,col=ink,ha='left',size=8.5,bold=False):
 plt.gcf().text(x,y,s,color=col,ha=ha,va='center',fontsize=size,weight='bold' if bold else 'normal')
def panel(x,y,s):label(x,y,s,size=9.5,bold=True)
def axis(x,y,w,h):return plt.gcf().add_axes([x,y,w,h])
def block(x,y,w,h,s,c=blue,fs=8.5):
 f=plt.gcf()
 f.add_artist(Rectangle((x,y),w,h,transform=f.transFigure,ec=c,fc='white',lw=1,zorder=2))
 label(x+w/2,y+h/2,s,ink,'center',fs)
def arrow(x,y,X,Y,c=gray):
 f=plt.gcf()
 f.add_artist(FancyArrowPatch((x,y),(X,Y),transform=f.transFigure,mutation_scale=9,arrowstyle='-|>',shrinkA=.3,shrinkB=.7,lw=1,color=c))
def save(name):
 f=plt.gcf()
 f.canvas.draw()
 for t in f.findobj(mpl.text.Text):
  if t.get_visible() and t.get_text():
   b=t.get_window_extent().transformed(f.transFigure.inverted())
   if min(b.x0,b.y0)<-.002 or max(b.x1,b.y1)>1.002: print(name,'bounds',t.get_text(),np.round(b.extents,3))
 for ext in ('pdf','svg','png'):
  f.savefig(F/(name+'.'+ext),dpi=300,metadata={'CreationDate':None} if ext=='pdf' else {'Date':None} if ext=='svg' else {})
 plt.close(f)
