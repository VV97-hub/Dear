"""One allocation: existing forward-module baseline vs forward+backward graphs.

Uses the production configuration/launcher without changing experiment.conf.
No Nsight, NVTX, autograd profiler or forced synchronization probes.
"""
import copy
import argparse
from datetime import datetime
import importlib.util
import json
import math
import os
from pathlib import Path
import re
import subprocess
import sys
import hashlib
import shutil
import uuid


def resolve_run_directory(requested, project_root):
    """Use the same submission-date/name/random suffix as ordinary runs.

    Also handles already queued copies of the old sbatch script, which create
    BWD_MODULE_AB_<job>/hosts before invoking this Python entry.
    """
    requested, output_root=Path(requested),Path(project_root)/'dear/logs/nvtx'
    dated=r'^\d{8}_\d{6}_.+_[0-9a-f]{6}$'
    if requested.parent.resolve()==output_root.resolve() and re.match(dated,requested.name):
        return requested
    job=os.environ['SLURM_JOB_ID']
    details=subprocess.check_output(['scontrol','show','job',job,'-o'],text=True)
    fields=dict(re.findall(r'(?:^|\s)([A-Za-z][A-Za-z0-9_]*)=(\S+)',details))
    stdout=Path(fields.get('StdOut',''))
    if stdout.parent.resolve().parent==output_root.resolve() and re.match(dated,stdout.parent.name):
        target=stdout.parent
    else:
        stamp=datetime.fromisoformat(fields['SubmitTime']).strftime('%Y%m%d_%H%M%S')
        name=re.sub(r'[^A-Za-z0-9_-]','_',fields.get('JobName','BWD_MODULE_AB'))
        target=output_root/(stamp+'_'+name+'_'+uuid.uuid4().hex[:6])
    target.mkdir(parents=True,exist_ok=True)
    if requested.exists() and requested.resolve()!=target.resolve():
        # Only the legacy startup hostfile may be migrated; existing results
        # must never be silently moved, overwritten, or mixed with a new run.
        assert requested.name=='BWD_MODULE_AB_'+job and requested.parent.resolve()==output_root.resolve()
        assert all(p.name=='hosts' for p in requested.iterdir()),'Existing results in legacy run directory'
        if (requested/'hosts').exists():
            assert not (target/'hosts').exists(),'Target hostfile already exists'
            (requested/'hosts').rename(target/'hosts')
        requested.rmdir()
    # For future direct-sbatch submissions, archive the bootstrap log in the
    # dated directory. Linux keeps the already-open Slurm output fd valid.
    if stdout.parent.resolve()==output_root.resolve() and stdout.name=='backward_module_ab_'+job+'.out' and stdout.exists():
        dest=target/('job_'+job+'.out')
        assert not dest.exists(),'Target job log already exists'
        stdout.rename(dest)
    return target

ROOT=Path(__file__).resolve().parents[2]
SPEC=importlib.util.spec_from_file_location('backward_ab_launcher',ROOT/'dear/measurement_nvtx/submit_experiment.py')
launcher=importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(launcher)
config=ROOT/'dear/measurement_nvtx/experiment.conf'
base=launcher.load_config(config)
base['job']['nodes']=int(os.environ['SLURM_NNODES'])
base['training'].update(num_iters=120,loss_log_every=10)
base['runtime'].update(graph_comparison='off',training_graph='off',forward_update_graph='module',backward_encode_graph='off')
base['capture'].update(nsys_enabled=False,nvtx_enabled=False,autograd=False,clock_sync='none')
os.environ.update(DEAR_ATTENTION_BACKEND='eager',DEAR_LOSS_LOG_AFTER_STEP='1',DEAR_EMBEDDING_BACKWARD='chunked',NCCL_GRAPH_MIXING_SUPPORT='0')
root=resolve_run_directory(os.environ['HELIX_REPORT_DIR'],ROOT)
os.environ['HELIX_REPORT_DIR']=str(root)
print('BACKWARD_AB result_dir='+str(root),flush=True)
parser=argparse.ArgumentParser(description=__doc__)
parser.add_argument('--previous-source',type=Path,
                    help='Frozen old encoder; compare forward-only, old/new/new/old on the same allocation.')
args=parser.parse_args()
if args.previous_source and not args.previous_source.is_file():
    parser.error('previous-source must point to the saved, pre-change encoder')
phases=[('forward_module','off','optimized')]
if args.previous_source:
    phases += [('previous_A','module','previous'),('optimized_A','module','optimized'),
               ('optimized_B','module','optimized'),('previous_B','module','previous')]
else:
    phases += [('forward_backward_module','module','optimized')]


def phase_source(phase, implementation):
    """Freeze Python sources and link existing model/data; never rewrite conf."""
    target=root/'code'/phase/'dear'
    target.mkdir(parents=True,exist_ok=False)
    for item in (ROOT/'dear').iterdir():
        if item.name=='__pycache__':
            continue
        dest=target/item.name
        if item.is_file() and item.suffix in ('.py','.json'):
            shutil.copy2(item,dest)
        else:
            dest.symlink_to(item.resolve(),target_is_directory=item.is_dir())
    if implementation=='previous':
        shutil.copy2(args.previous_source,target/'backward_encode_graph.py')
    return target


records=[]
for phase,mode,implementation in phases:
    c=copy.deepcopy(base);c['runtime']['backward_encode_graph']=mode
    launcher.validate(c)
    output=root/phase;output.mkdir(parents=True,exist_ok=True)
    env=launcher.job_environment(c,config,output)
    env.update(HELIX_HOSTFILE=str(root/'hosts'),HELIX_REPORT_DIR=str(output/'reports'))
    Path(env['HELIX_REPORT_DIR']).mkdir(parents=True,exist_ok=True)
    command=launcher.mpi_command(c,env)
    source=phase_source(phase,implementation)
    command[1:1]=['--wdir',str(source)]
    encoder_sha256=hashlib.sha256((source/'backward_encode_graph.py').read_bytes()).hexdigest()
    start=datetime.now().isoformat()
    print('BACKWARD_AB phase=%s command=%s' % (phase,command),flush=True)
    with (output/'training.out').open('w') as f:
        run=subprocess.run(command,cwd=source,env=env,stdout=f,stderr=subprocess.STDOUT)
    text=(output/'training.out').read_text(errors='replace')
    values={int(i):float(v) for i,v in re.findall(r'Iter #(\d+): ([\d.]+) sentences/sec per GPU',text)}
    stable=[values[i] for i in range(20,120) if i in values]
    losses=[float(v) for v in re.findall(r'CONVERGENCE .*?\bloss=([^\s]+)',text)]
    record=dict(phase=phase,backward_mode=mode,encoder_implementation=implementation if mode!='off' else 'off',
                encoder_sha256=encoder_sha256,source_dir=str(source),
                exit_code=run.returncode,started=start,ended=datetime.now().isoformat(),
                iterations=len(values),stable_count=len(stable),loss_count=len(losses),last_loss=losses[-1] if losses else None,
                controls=dict(training=c['training'],compression=c['compression'],runtime=c['runtime'],capture=c['capture']))
    if stable:
        record.update(stable_sps_gpu=len(stable)/sum(1/v for v in stable),batch_ms=sum(c['training']['batch_size']/v*1000 for v in stable)/len(stable))
    record['all_losses_finite'] = bool(losses) and all(math.isfinite(v) for v in losses)
    records.append(record)
    (root/'backward_comparison.json').write_text(json.dumps(dict(job=os.environ.get('SLURM_JOB_ID'),nodes=os.environ.get('SLURM_JOB_NODELIST'),phases=records),indent=2))
    print('BACKWARD_AB result='+json.dumps({k:v for k,v in record.items() if k!='controls'}),flush=True)
    if run.returncode or len(values)!=120 or not record['all_losses_finite']:
        raise SystemExit(run.returncode or 1)
