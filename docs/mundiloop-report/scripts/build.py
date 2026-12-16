"""Build a local preprint and synchronized Markdown and MathML companions."""
import re, json, subprocess, tempfile, shutil, hashlib, html
from pathlib import Path
D=Path(__file__).resolve().parents[1]
L=D/'latex'
s=(L/'main.tex').read_text()
name=re.search(r'\\title\{(.*?)(?: v1:)',s)[1]
title=re.search(r'\\title\{(.*?)\}',s)[1]
pdf=name+'_v1_Technical_Report.pdf'
def run_pandoc(src,source,result,*args):
 result=subprocess.run(['pandoc','--wrap=none','-f',source,'-t',result,*args],input=src,text=True,capture_output=True,check=True)
 if result.stderr:raise ValueError(result.stderr)
 return result.stdout.strip()
with tempfile.TemporaryDirectory() as tmp:
 a=Path(tmp)
 proc=subprocess.run(['latexmk','-pdf','-interaction=nonstopmode','-halt-on-error','-outdir='+tmp,'main.tex'],cwd=L,text=True,capture_output=True)
 if proc.returncode:raise RuntimeError(proc.stdout[-1400:]+proc.stderr[-600:])
 log=(a/'main.log').read_text()
 errors=re.findall(r'^.*(?:Overfull|undefined|Warning:|Warning--|Missing character).+$',log+(a/'main.blg').read_text(),re.M|re.I)
 if errors: raise ValueError(errors)
 bbl=(a/'main.bbl').read_text()
 refs=re.findall(r'\\bibitem\{(.*?)\}\s*([\s\S]*?)(?=\\bibitem|\\end\{thebibliography\})',bbl)
 ids={k:str(i+1) for i,(k,t) in enumerate(refs)}
 shutil.copyfile(a/'main.pdf',D/pdf)
def cite(m):
 return ', '.join('['+n+'](#ref-'+n+')' for n in (ids[k.strip()] for k in m[1].split(',')))
def inline(x):
 x=re.sub(r'\\cite\{(.*?)\}',lambda m:'['+cite(m)+']',x)
 x=re.sub(r'\\texttt\{(.*?)\}',lambda m:'§'+m[1].replace('\\_','_')+'§',x)
 return x.replace('§',chr(96)).replace('\\%','%').replace('\\&','&').replace('--','–')
abstract=s.split(r'\begin{abstract}')[1].split(r'\end{abstract}')[0].strip()
assert 180<=len(abstract.split())<=240
md=['# '+title,'**Mundiscope Research**','## Abstract',inline(abstract)]
body=s.split(r'\end{abstract}')[1].split(r'\bibliographystyle')[0]
body=body.replace(r'\clearpage','').replace(r'\small','').replace(r'\begin{itemize}','').replace(r'\end{itemize}','')
sec=sub=eqn=fig=tab=0
blocks=re.split(r'(\\begin\{(?:equation|figure\*?|table)\}[\s\S]*?\\end\{(?:equation|figure\*?|table)\})',body)
for b in blocks:
 if b.startswith(r'\begin{equation}'):
  eqn+=1
  md.append('$$\n'+b.split('}',1)[1].split(r'\end{equation}')[0].strip()+'\n\\tag{'+str(eqn)+'}\n$$')
 elif b.startswith(r'\begin{figure'):
  fig+=1
  p=re.search(r'\.\./figures/(.*?)\.(?:pdf|png)',b)[1]
  cap=re.search(r'\\caption\{(.*)\}\\label',b)[1]
  md+=['![Figure '+str(fig)+'](figures/'+p+'.png)','**Figure '+str(fig)+'.** '+inline(cap)]
 elif b.startswith(r'\begin{table}'):
  tab+=1
  cap=re.search(r'\\caption\{(.*)\}',b)[1]
  t=b.split(r'\toprule')[1].split(r'\bottomrule')[0].replace(r'\midrule','')
  rows=[inline(x.strip()).replace(' & ',' | ') for x in t.split('\\\\') if x.strip()]
  rows.insert(1,':---'+' | ---:'*rows[0].count('|'))
  md+=['**Table '+str(tab)+'.** '+inline(cap),'\n'.join('| '+r+' |' for r in rows)]
 else:
  for line in b.splitlines():
   q=line.strip()
   if not q:continue
   if q.startswith(r'\section{'):
    sec+=1;sub=0;md.append('## '+str(sec)+'. '+q.split('{')[1][:-1])
   elif q.startswith(r'\subsection{'):
    sub+=1;md.append(f'### {sec}.{sub} '+q.split('{')[1][:-1])
   elif q.startswith(r'\subsection*'):md.append('### '+q.split('{')[1][:-1])
   elif q.startswith(r'\item '):md.append('- '+inline(q[6:]))
   else:md.append(inline(q))
assert sec==8
md.append('## References')
for k,t in refs:
 ref=run_pandoc(t.replace(r'\newblock',' '),'latex','markdown-smart')
 n=ids[k]
 md.append('<span id="ref-'+n+'"></span>\\['+n+'\\] '+ref)
source='\n\n'.join(md).replace('\n\n- ','\n- ').replace('contributions\n- ','contributions\n\n- ')+'\n'
(D/'technical_report.md').write_text(source)
content=run_pandoc(re.sub(r'\\tag\{\d+\}\n','',source),'markdown-smart-implicit_figures','html5','--mathml')
numbers=iter(range(1,eqn+1))
content=re.sub(r'<p>(<math display="block"[^>]*>.*?</math>)</p>',lambda m:'<div class="display">'+m[1]+'<span class="eqno">('+str(next(numbers))+')</span></div>',content,flags=re.S)
assert content.count('class="eqno"')==eqn
content=re.sub(r'<p>(<img .*?>)</p>\s*<p>(<strong>Figure .*?)</p>',r'<figure>\1<figcaption>\2</figcaption></figure>',content,flags=re.S)
content=re.sub(r'<table[^>]*>', '<table>', content)
content=re.sub(r'<colgroup>.*?</colgroup>', '', content, flags=re.S)
content=re.sub(r'<p>(<strong>Table .*?)</p>\s*<table>',r'<table><caption>\1</caption>',content)
content=content.replace('<h2 id="abstract">','<section class="abstract"><h2 id="abstract">').replace('<h2 id="introduction">','</section><h2 id="introduction">')
if '</section>' not in content:content=content.replace('<h2 id="introduction-1">','</section><h2 id="introduction-1">')
if '</section>' not in content:content=re.sub(r'(<h2[^>]*>1\. Introduction)',r'</section>\1',content)
css=(D/'scripts/paper.css').read_text()
doc=f'''<!doctype html><html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>{html.escape(title)}</title><style>{css}</style></head>
<body><article><header><a href="../" style="float:none;margin-right:.9em">← Mundiscope</a>Mundiscope Technical Report · Preprint<a href="{pdf}">PDF</a></header>
{content}
</article></body></html>'''
(D/'technical_report.html').write_text(doc)
print(name,len(abstract.split()),'abstract words,',len(refs),'citations,',eqn,'equations,',fig,'figures,',tab,'tables.')
print('HTML:',doc.count('<figure>'),doc.count('<table>'),doc.count('display="block"'),doc.count('class="display"'))

