"""Check report structure, local references, asset provenance and content hygiene."""
import hashlib, json, re, sys
from pathlib import Path
from xml.etree import ElementTree as ET
import fitz
from PIL import Image

root = Path(__file__).resolve().parents[1]
projects = root.parents[2]
manifest = root/'source_manifest.json'
inputs = json.loads((root/'scripts/inputs.json').read_text())
approved = inputs['approved_assets']
loop = bool(approved)
nfig, ntbl, neq, pages = (8,4,6,14) if loop else (6,5,4,11)
nrefs=22 if loop else 17
def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()
def check(p):
    assert p.is_file(), p
    return sha(p)
for key, expected in approved.items():
    assert check(projects/key) == expected, key
    if key.endswith(('.svg','.png')):
        assert sha(root/'figures'/('fig1_mundiloop_rua_architecture'+Path(key).suffix)) == expected
if loop:
    assert len(approved)==9
    replay=json.loads((root/'replay.json').read_text())
    assert replay['samples']*6==54168 and round(replay['eeprom_margin'],2)==18.14
    service=json.loads((projects/'mundiloop_v1/remote_perception/benchmark_50_report.json').read_text())
    assert service['total_requests']==service['valid_json_responses']==50
else:
    clip=json.loads((root/'evidence/E04.json').read_text())['data']
    assert round(clip['coverage']['new']*100,2)==88.49
    assert round(clip['op_n']['new_macro_f1'],4)==.6451
    vad=json.loads((root/'evidence/E05.json').read_text())['data']
    assert [x['n'] for x in list(vad['groups'].values())[1:]]==[1270,297,235,127]
def benchmark(name):
    return json.loads((projects/'benchmark_suite_v1/results'/(name+'.json')).read_text())
if loop:
    a=benchmark('ml1_turn_arbitration')
    b=benchmark('ml4_system_ablation')
    c=benchmark('ml2_summary_all')
    s=benchmark('ml3_scheduling_and_preemption')
    assert len(a)==13 and len(b)==7 and a['mundiloop_v1_full']['overall_action_acc']==.7389
    assert all(x['n_turns']==360 for x in [*a.values(),*b.values()])
    assert len(c)==18 and sum(x['n_episodes'] for x in c)==1260
    assert len(s['scheduling_comparison'])==30 and s['live_100hz_preemption']['n_live_preemptions']==30
else:
    a=benchmark('ms_bench_metrics')
    assert a['multiface_count_sims']==257 and a['sims_test']['mundisense_h3_selective']['n_accepted']==645
    assert a['et_test']['ablation_5_h3_r90_multiface']['macro_f1_accepted']==.6935
figs=root/'figures'
assert len(list(figs.iterdir()))==3*nfig
for i in range(1,nfig+1):
    p,=figs.glob('fig%d_*.pdf'%i)
    with fitz.open(p) as f:
        assert len(f)==1
        assert len(f[0].get_images())==({1:1,6:7}.get(i,0) if loop else 0),p
    embeds=ET.parse(p.with_suffix('.svg')).findall('.//{*}image')
    assert len(embeds)==({1:8,6:7}.get(i,0) if loop else 0),p
    for im in embeds:
        assert any(v.lstrip().startswith('data:image/') for v in im.attrib.values())
    with Image.open(p.with_suffix('.png')) as im:
        if not (loop and i==1):
            assert all(round(k)==300 for k in im.info['dpi'])
        im.verify()
html=(root/'technical_report.html').read_text()
md=(root/'technical_report.md').read_text()
tex=(root/'latex/main.tex').read_text()
assert html.count('<figure>')==md.count('![Figure ')==tex.count(r'\includegraphics')==nfig
assert html.count('<table>')==md.count('**Table ')==tex.count(r'\toprule')==ntbl
assert html.count('class="eqno"')==md.count(r'\tag{')==tex.count(r'\begin{equation}')==neq
assert html.count('id="ref-')==nrefs
for i in range(1,nrefs+1):
    assert f'href="#ref-{i}"' in html and f'(#ref-{i})' in md
for key in re.findall(r'(?:href|src)="([^"]+)"',html):
    assert ('id="'+key[1:]+'"' in html if key.startswith('#') else ((root/key).is_dir() if key=='../' else (root/key).is_file())), key
pdf,=root.glob('*.pdf')
with fitz.open(pdf) as f:
    assert len(f)==pages and all(x in f[0].get_text() for x in ['Introduction','Abstract','Preprint'])
    assert sum(len(page.get_images()) for page in f)==(8 if loop else 0)
    assert '??' not in ''.join(p.get_text() for p in f)
def scan(p):
    data=p.read_bytes()
    if p.suffix=='.pdf':
        with fitz.open(p) as doc:
            data+=(str(doc.metadata)+''.join(page.get_text()+str(page.get_links()) for page in doc)).encode()
    assert ('['+'E0').encode() not in data, p
    data=data.lower()
    for pattern in ['['+'claim:', 'not a new '+'foundation model','not internal '+'neural activations','does not '+'claim','/'+'users/','/'+'home/','file:'+2*'/']:
        assert pattern.encode() not in data,(p,pattern)
files=sorted(p for p in root.rglob('*') if p.is_file() and p!=manifest and '__pycache__' not in p.parts)
for p in files:
    scan(p)
record={'paper':pdf.stem, 'pages':pages, 'figures':nfig, 'tables':ntbl, 'equations':neq,
        'inputs_relative_to_projects':{k:check(projects/k) for k in sorted(inputs['records']+list(approved))},
        'sha256_relative_to_report':{str(p.relative_to(root)):sha(p) for p in files}}
if '--record' in sys.argv:
    manifest.write_text(json.dumps(record,indent=2)+'\n')
else:
    assert json.loads(manifest.read_text())==record,'Check input and output hashes before recording a new edition.'
scan(manifest)
print(pdf.stem, pages,'pages,',len(files)+1,'files checked,',len(approved),'approved source assets. All checks passed.')
