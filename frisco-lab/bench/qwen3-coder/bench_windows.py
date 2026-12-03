import argparse,csv,json,os,subprocess,sys,time
from itertools import product
from pathlib import Path
root=Path.cwd()
sys.path[:0]=[str(root/p) for p in ('.','.work/gemma4','ops/bench','.work/basalt-qwen3-moe/tools')]
from engine_gate import CU, Engine
from gemma64k_live import control
from tokenizer import Tokenizer
from model_file import ModelFile
from serve.frontend import ChatTemplate
pack=root/'models/Qwen3-Coder-30B-A3B-Instruct-NVFP4.basalt'
exe=root/'.work/basalt-qwen3-moe/bin/basalt.exe'
parser=argparse.ArgumentParser(description="Measure near-full Qwen3-Coder windows on the local GPU.")
parser.add_argument('--windows',type=int,nargs='+',default=[8192,16384,32768,65536])
parser.add_argument('--output',type=Path,default=root/'ops/qwen3-coder/windows-8k-64k')
parser.add_argument('--kv',nargs='+',choices=['fp16','int8'],default=['fp16'])
parser.add_argument('--attention-test',type=Path)
args=parser.parse_args()
out=args.output
out.mkdir(exist_ok=False)
meta=json.loads(ModelFile(str(pack)).read('meta'))
tok=Tokenizer.from_metadata(meta['gguf_kv'])
template=ChatTemplate(meta['gguf_kv']['tokenizer.chat_template'])
prefix,suffix=(tok.encode(x,parse_special=True) for x in template.render([{'role':'user','content':'Read the Basalt manual below.\nBODY_MARKER\nGive the registry codes for amber, cedar, and violet first, in that order. Then write at least 350 words on Basalt memory and inference, with examples.'}]).split('BODY_MARKER'))
docs=tok.encode('\n\n'.join(p.read_text(encoding='utf-8') for p in sorted((root/'.work/basalt-qwen3-moe/docs').rglob('*.md'))))
codes=('62173','83419','35728')
markers=[tok.encode(f'\nRegistry entry: {k} = {v}.\n') for k,v in zip(('amber','cedar','violet'),codes)]
cases={}
for window in args.windows:
    n=window-264-len(prefix)-len(suffix)-sum(map(len,markers))
    if n>len(docs): raise ValueError('Documentation corpus too short')
    a,b,c=n//20,n//2,n*19//20
    ids=prefix+docs[:a]+markers[0]+docs[a:b]+markers[1]+docs[b:c]+markers[2]+docs[c:n]+suffix
    assert len(ids)==window-264 and all(tok.decode(ids).count(x)==1 for x in codes)
    cases[window]=ids
rows=[]
def save(name,data):
    (out/name).write_text(json.dumps(data,indent=2,ensure_ascii=False),encoding='utf-8')
status=control('status')
alias=status['model']
if not status['loaded'] or status['loading'] or status['activity']['in_flight']:
    raise RuntimeError('Resident changed or is busy')
if control('unload',alias)['status']!='unloaded':
    raise RuntimeError('Unload declined')
try:
    if args.attention_test:
        env=dict(os.environ)
        env['PATH']=os.pathsep.join([str(CU/'x86_64'),str(CU),env.get('PATH','')])
        with (out/'attention.log').open('w') as log:
            subprocess.run([str(args.attention_test.resolve())],env=env,stdout=log,stderr=subprocess.STDOUT,check=True)
    for trial, ((window,ids),kv) in enumerate(product(cases.items(),args.kv),1):
        label=f'{trial}-{window}-{kv}'
        row={'window':window,'input_tokens':len(ids),'kv':kv}
        engine=None
        with (out/f'{label}-gpu.csv').open('w') as samples:
            monitor=subprocess.Popen(['nvidia-smi','--query-gpu=timestamp,memory.used,utilization.gpu,power.limit','--format=csv,nounits','-lms','250'],stdout=samples)
            try:
                print('Starting',window,flush=True)
                engine=Engine(str(exe),['--model',str(pack),'--gpu','0','--max-context',str(window),'--kv',kv,
                                       '--vram-reserve-mib','1024'],out/f'{label}.log')
                row['ready']=engine.ready
                row['engine_info']=engine.info
                start=time.perf_counter()
                tokens,_,done=engine.gen(ids,256)
                row['wall_s']=time.perf_counter()-start
                fields=done.split()
                assert int(fields[1])==len(tokens) and int(fields[2])==len(ids) and int(fields[8])==0
                gen,pp,dc=int(fields[1]),float(fields[3]),float(fields[4])
                answer=tok.decode(tokens)
                positions=[answer.find(x) for x in codes]
                row.update(output_tokens=gen,prefill_s=pp/1000,prefill_tps=len(ids)*1000/pp,decode_tps=gen*1000/dc,
                           codes_found=sum(p>=0 for p in positions),correct_order=min(positions)>=0 and positions==sorted(positions),
                           done=done,answer=answer)
            except Exception as e:
                row['error']=str(e)
            finally:
                if engine: engine.close()
                monitor.terminate()
                monitor.wait()
        with (out/f'{label}-gpu.csv').open() as f:
            vram=[int(x[1]) for x in list(csv.reader(f))[1:] if len(x)>1 and x[1].strip().isdigit()]
        if vram: row['peak_board_mib']=max(vram)
        log=(out/f'{label}.log').read_text(encoding='utf-8',errors='replace')
        row['placement']=[line for line in log.splitlines() if 'experts per layer' in line or 'error:' in line]
        rows.append(row)
        save('results.json',rows)
        print({k:v for k,v in row.items() if k!='answer'},flush=True)
finally:
    restored=control('load',alias)
    save('restore.json',{k:restored[k] for k in ('model','status','loaded')})
    if restored['model']!=alias or not restored['loaded']: raise RuntimeError('Restore failed')

