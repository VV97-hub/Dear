"""CPU-only checks for live configuration, no snapshot files, and launch."""
import copy
from contextlib import redirect_stdout
import importlib.util
import io
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
HERE = ROOT/'dear/measurement_nvtx'
spec = importlib.util.spec_from_file_location('submit_experiment', HERE/'submit_experiment.py')
launcher = importlib.util.module_from_spec(spec)
spec.loader.exec_module(launcher)


class ConfigSubmitTests(unittest.TestCase):
    def test_backward_module_graph_validation_and_mpi_forwarding(self):
        self.c['runtime'].update(backward_encode_graph='module', forward_update_graph='module',
                                training_graph='off', graph_comparison='off')
        self.c['compression'].update(rank_schedule='fixed',refresh_k=0)
        launcher.validate(self.c)
        with patch.dict(os.environ,SLURM_JOB_ID='BWD_GRAPH_TEST',DEAR_BACKWARD_ENCODE_GRAPH='off'):
            env=launcher.job_environment(self.c,HERE/'experiment.conf','/result')
        self.assertEqual(env['DEAR_BACKWARD_ENCODE_GRAPH'],'module')
        env['HELIX_HOSTFILE']='/hosts'
        self.assertIn('DEAR_BACKWARD_ENCODE_GRAPH',launcher.mpi_command(self.c,env))
        for section,key,value in [('runtime','training_graph','full'),
                                  ('runtime','backward_encode_graph','typo'),('runtime','fp16',True),
                                  ('compression','refresh_k',5),('compression','rank_schedule','dynamic'),
                                  ('training','nstreams',2)]:
            c=copy.deepcopy(self.c);c[section][key]=value
            with self.subTest(key=key),self.assertRaises(ValueError):launcher.validate(c)

    def test_cuda_graph_trace_modes_forwarded_and_invalid_values_rejected(self):
        for mode in ('graph', 'node', 'node:nvtx-precapture'):
            with self.subTest(mode=mode):
                self.c['capture']['cuda_graph_trace'] = mode
                launcher.validate(self.c)
                with patch.dict(os.environ, SLURM_JOB_ID='GRAPH_TRACE_TEST',
                                HELIX_NSYS_CUDA_GRAPH_TRACE='stale'):
                    env = launcher.job_environment(self.c, HERE/'experiment.conf', '/result')
                self.assertEqual(env['HELIX_NSYS_CUDA_GRAPH_TRACE'], mode)
                env['HELIX_HOSTFILE'] = '/hosts'
                self.assertIn('HELIX_NSYS_CUDA_GRAPH_TRACE', launcher.mpi_command(self.c, env))
        self.c['capture']['cuda_graph_trace'] = 'graph:nvtx-precapture'
        with self.assertRaisesRegex(ValueError, 'cuda_graph_trace'):
            launcher.validate(self.c)

    def test_old_configs_default_to_graph_trace(self):
        text = (HERE/'experiment.conf').read_text(encoding='utf-8')
        with tempfile.TemporaryDirectory() as tmp:
            conf = Path(tmp)/'old.conf'
            conf.write_text(text.replace('cuda_graph_trace = graph\n', ''), encoding='utf-8')
            self.assertEqual(launcher.load_config(conf)['capture']['cuda_graph_trace'], 'graph')

    def test_ag_submission_mode_is_explicitly_forwarded_to_workers(self):
        for mode in ('all', 'hook'):
            self.c['runtime']['ag_submit_mode'] = mode
            opposite = 'hook' if mode == 'all' else 'all'
            with patch.dict(os.environ, dict(SLURM_JOB_ID='AG_TEST', DEAR_AG_SUBMIT_MODE=opposite)):
                effective = launcher.job_environment(self.c, HERE/'experiment.conf', '/result')
            self.assertEqual(effective['DEAR_AG_SUBMIT_MODE'], mode)
            effective['HELIX_HOSTFILE']='/hosts'
            command=launcher.mpi_command(self.c,effective)
            index=command.index('DEAR_AG_SUBMIT_MODE')
            self.assertEqual(command[index-1],'-x')

    def test_ag_mode_config_validation_and_legacy_environment_fallback(self):
        text = (HERE/'experiment.conf').read_text(encoding='utf-8')
        with tempfile.TemporaryDirectory() as tmp:
            conf = Path(tmp)/'old.conf'
            conf.write_text(text.replace('ag_submit_mode = all\n', ''), encoding='utf-8')
            for mode in ('all', 'hook'):
                with patch.dict(os.environ, DEAR_AG_SUBMIT_MODE=mode, SLURM_JOB_ID='AG_TEST'):
                    c = launcher.load_config(conf)
                    self.assertEqual(launcher.job_environment(c, conf, '/result')['DEAR_AG_SUBMIT_MODE'], mode)
        for mode, sync, valid in [('all', True, True), ('hook', False, True), ('all', False, False), ('typo', True, False)]:
            c = copy.deepcopy(self.c)
            c['runtime'].update(ag_submit_mode=mode, event_sync=sync)
            if valid:
                launcher.validate(c)
            else:
                with self.assertRaises(ValueError): launcher.validate(c)

    def setUp(self):
        self.c = launcher.load_config(HERE/'experiment.conf')

    def test_graph_comparison_changes_only_graph_modes_and_preserves_base_config(self):
        self.c['runtime'].update(graph_comparison='module_full', forward_update_graph='module')
        self.c['compression'].update(rank_schedule='fixed', refresh_k=0, warmup=100)
        self.c['capture'].update(nsys_enabled=False,nvtx_enabled=False,autograd=False,clock_sync='none')
        self.c['training']['loss_log_every']=10
        original=copy.deepcopy(self.c)
        launcher.validate(self.c)
        variants=launcher.comparison_variants(self.c)
        self.assertEqual(self.c,original)
        self.assertEqual([name for name,_ in variants],['module','full'])
        for _,variant in variants:
            self.assertEqual(variant['training'],original['training'])
            self.assertEqual(variant['compression'],original['compression'])
            self.assertEqual(variant['capture'],original['capture'])
            self.assertEqual(variant['job'],original['job'])
        self.assertEqual(variants[0][1]['runtime']['forward_update_graph'],'module')
        self.assertEqual(variants[0][1]['runtime']['backward_encode_graph'],'module')
        self.assertEqual(variants[0][1]['runtime']['training_graph'],'off')
        self.assertEqual(variants[1][1]['runtime']['forward_update_graph'],'off')
        self.assertEqual(variants[1][1]['runtime']['backward_encode_graph'],'off')
        self.assertEqual(variants[1][1]['runtime']['training_graph'],'full')
        # Even conflicting parent switches cannot leak into either phase.
        parent=copy.deepcopy(self.c)
        parent['runtime'].update(training_graph='full',backward_encode_graph='module')
        launcher.validate(parent)
        with patch.dict(os.environ,SLURM_JOB_ID='COMPARE'):
            env=launcher.job_environment(self.c,HERE/'experiment.conf','/result')
        self.assertEqual(env['DEAR_ATTENTION_BACKEND'],'eager')
        self.assertEqual(env['DEAR_EMBEDDING_BACKWARD'],'chunked')
        self.assertEqual(env['DEAR_LOSS_LOG_AFTER_STEP'],'1')
        self.assertEqual(env['NCCL_GRAPH_MIXING_SUPPORT'],'0')
        env['HELIX_HOSTFILE']='/hosts'
        command=launcher.mpi_command(self.c,env)
        for key in ('DEAR_ATTENTION_BACKEND','DEAR_LOSS_LOG_AFTER_STEP'):
            self.assertEqual(command[command.index(key)-1],'-x')
        self.c['training']['loss_log_every']=0
        launcher.validate(self.c)
        self.c['runtime']['graph_comparison']='typo'
        with self.assertRaises(ValueError):launcher.validate(self.c)

    def test_graph_comparison_allows_monitoring_and_keeps_capture_checks(self):
        self.c['runtime'].update(graph_comparison='module_full',forward_update_graph='module')
        self.c['compression'].update(rank_schedule='fixed',refresh_k=0,warmup=100)
        for nsys,autograd,clock in [(False,False,'none'),(True,False,'none'),
                                    (True,True,'none'),(True,True,'vclock')]:
            c=copy.deepcopy(self.c)
            c['capture'].update(nsys_enabled=nsys,nvtx_enabled=True,autograd=autograd,
                                clock_sync=clock,start_step=501,steps=8,tail_steps=1)
            c['training']['loss_log_every']=0
            original=copy.deepcopy(c)
            with self.subTest(nsys=nsys,autograd=autograd,clock=clock):
                launcher.validate(c)
                for _,variant in launcher.comparison_variants(c):
                    self.assertEqual(variant['capture'],c['capture'])
                    self.assertEqual(variant['training']['loss_log_every'],0)
                self.assertEqual(c,original)
        for section,key,value in [('training','loss_log_every',10),('capture','start_step',105),
                                  ('capture','nvtx_enabled',False),('capture','trace','nvtx'),
                                  ('capture','steps',0)]:
            bad=copy.deepcopy(c);bad[section][key]=value
            with self.subTest(key=key),self.assertRaises(ValueError):launcher.validate(bad)

    def test_monitored_comparison_launches_rank_wrappers_with_separate_phase_reports(self):
        self.c['runtime'].update(graph_comparison='module_full',forward_update_graph='module')
        self.c['compression'].update(rank_schedule='fixed',refresh_k=0,warmup=100)
        self.c['training']['loss_log_every']=0
        self.c['capture'].update(nsys_enabled=True,nvtx_enabled=True,autograd=True,
                                clock_sync='vclock',start_step=501,steps=8,tail_steps=1)
        launcher.validate(self.c)
        calls=[]
        def run(command,**kwargs):
            calls.append((command,kwargs['env']))
            return type('Completed',(),dict(returncode=0))()
        with tempfile.TemporaryDirectory() as tmp:
            with patch.dict(os.environ,SLURM_JOB_ID='COMPARE',SLURM_JOB_NODELIST='g[1-4]',
                            HELIX_HOSTFILE='/same-hosts',VCLOCK_PEERS='g1,g2,g3,g4'):
                with patch.object(launcher.subprocess,'run',side_effect=run),redirect_stdout(io.StringIO()):
                    launcher.run_comparison(self.c,HERE/'experiment.conf',tmp)
            self.assertEqual(len(calls),2)
            for phase,(command,env) in zip(('module','full'),calls):
                self.assertEqual(env['DEAR_FORWARD_UPDATE_GRAPH'],'module' if phase=='module' else 'off')
                self.assertEqual(env['DEAR_BACKWARD_ENCODE_GRAPH'],'module' if phase=='module' else 'off')
                self.assertEqual(env['DEAR_TRAINING_GRAPH'],'off' if phase=='module' else 'full')
                self.assertIn(str(HERE/'profile_rank.sh'),command)
                self.assertEqual(env['HELIX_REPORT_DIR'],str(Path(tmp)/phase/'reports'))
                self.assertEqual(env['HELIX_NSYS_ENABLED'],'1')
                self.assertEqual(env['HELIX_NVTX'],'1')
                self.assertEqual(env['HELIX_NSYS_CLOCK_SYNC'],'vclock')
                self.assertEqual(command[command.index('--nvtx-autograd')+1],'1')
                self.assertEqual(command[command.index('--nvtx-capture-steps')+1],'8')
                self.assertEqual(command[command.index('--loss-log-every')+1],'0')
                self.assertEqual(env['VCLOCK_PEERS'],'g1,g2,g3,g4')
            self.assertNotEqual(calls[0][1]['VCLOCK_DOMAIN_ID'],calls[1][1]['VCLOCK_DOMAIN_ID'])
            self.assertNotEqual(calls[0][1]['VCLOCK_SOCKET_DIRECTORY'],calls[1][1]['VCLOCK_SOCKET_DIRECTORY'])
            self.assertEqual(list(Path(tmp).rglob('*.conf')),[])

    def test_comparison_runs_two_fresh_processes_with_one_hostfile_and_no_config_copies(self):
        self.c['capture'].update(nsys_enabled=False,nvtx_enabled=False,autograd=False,clock_sync='none')
        self.c['compression'].update(rank_schedule='fixed',warmup=100)
        calls=[]
        def run(command,**kwargs):
            calls.append((command,kwargs['env']))
            kwargs['stdout'].write('test output\n')
            return type('Completed',(),dict(returncode=0))()
        with tempfile.TemporaryDirectory() as tmp:
            with patch.dict(os.environ,SLURM_JOB_ID='COMPARE',SLURM_JOB_NODELIST='g[1-4]',HELIX_HOSTFILE='/same-hosts'):
                with patch.object(launcher.subprocess,'run',side_effect=run),redirect_stdout(io.StringIO()):
                    launcher.run_comparison(self.c,HERE/'experiment.conf',tmp)
            self.assertEqual(len(calls),2)
            self.assertTrue((Path(tmp)/'module/training.out').exists())
            self.assertTrue((Path(tmp)/'full/training.out').exists())
            self.assertEqual(list(Path(tmp).rglob('*.conf')),[])
        for command,env in calls:
            self.assertEqual(command[command.index('--hostfile')+1],'/same-hosts')
            self.assertEqual(env['DEAR_ATTENTION_BACKEND'],'eager')
            self.assertEqual(env['DEAR_EMBEDDING_BACKWARD'],'chunked')
            self.assertEqual(env['DEAR_LOSS_LOG_AFTER_STEP'],'1')
            self.assertEqual(env['HELIX_NSYS_ENABLED'],'0')
            self.assertEqual(env['HELIX_NVTX'],'0')
        self.assertEqual(calls[0][1]['DEAR_FORWARD_UPDATE_GRAPH'],'module')
        self.assertEqual(calls[0][1]['DEAR_BACKWARD_ENCODE_GRAPH'],'module')
        self.assertEqual(calls[0][1]['DEAR_TRAINING_GRAPH'],'off')
        self.assertEqual(calls[1][1]['DEAR_FORWARD_UPDATE_GRAPH'],'off')
        self.assertEqual(calls[1][1]['DEAR_BACKWARD_ENCODE_GRAPH'],'off')
        self.assertEqual(calls[1][1]['DEAR_TRAINING_GRAPH'],'full')

    def test_full_training_graph_validation_and_mpi_forwarding(self):
        self.assertEqual(self.c['runtime']['training_graph'], 'off')
        self.c['runtime'].update(training_graph='full', forward_update_graph='off')
        self.c['compression'].update(rank_schedule='fixed', refresh_k=0, warmup=100)
        launcher.validate(self.c)
        with patch.dict(os.environ, SLURM_JOB_ID='FULL_GRAPH_TEST'):
            env=launcher.job_environment(self.c,HERE/'experiment.conf','/result')
        self.assertEqual(env['DEAR_TRAINING_GRAPH'],'full')
        self.assertEqual(env['NCCL_GRAPH_MIXING_SUPPORT'],'0')
        env['HELIX_HOSTFILE']='/hosts'
        cmd=launcher.mpi_command(self.c,env)
        for key in ('DEAR_TRAINING_GRAPH','DEAR_TRAINING_GRAPH_WARMUP','NCCL_GRAPH_MIXING_SUPPORT'):
            self.assertEqual(cmd[cmd.index(key)-1],'-x')
        for section,key,value in [('runtime','forward_update_graph','module'),
                                  ('runtime','training_graph','typo'),('runtime','training_graph_warmup',3),
                                  ('runtime','fp16',True),('compression','rank_schedule','gentle'),
                                  ('capture','start_step',105)]:
            c=copy.deepcopy(self.c);c[section][key]=value
            with self.subTest(key=key),self.assertRaises(ValueError):launcher.validate(c)
        self.c['runtime']['training_graph']='eager'
        launcher.validate(self.c)

    def test_old_config_omits_new_training_graph_fields(self):
        text=(HERE/'experiment.conf').read_text(encoding='utf-8')
        text='\n'.join(l for l in text.splitlines() if not l.startswith(('training_graph =','training_graph_warmup =')))
        with tempfile.TemporaryDirectory() as tmp:
            p=Path(tmp)/'old.conf';p.write_text(text,encoding='utf-8')
            c=launcher.load_config(p)
        self.assertEqual(c['runtime']['training_graph'],'off')
        self.assertEqual(c['runtime']['training_graph_warmup'],4)

    def test_forward_graph_constraints_and_worker_environment(self):
        self.assertEqual(self.c['runtime']['forward_update_graph'], 'off')
        self.c['compression'].update(rank_schedule='fixed', refresh_k=0)
        self.c['runtime']['forward_update_graph']='module'
        launcher.validate(self.c)
        with patch.dict(os.environ, SLURM_JOB_ID='GRAPH_TEST'):
            env=launcher.job_environment(self.c,HERE/'experiment.conf','/result')
        self.assertEqual(env['DEAR_FORWARD_UPDATE_GRAPH'],'module')
        env['HELIX_HOSTFILE']='/hosts'
        cmd=launcher.mpi_command(self.c,env)
        self.assertEqual(cmd[cmd.index('DEAR_FORWARD_UPDATE_GRAPH')-1],'-x')
        for ag_mode in ('all', 'hook'):
            self.c['runtime']['ag_submit_mode'] = ag_mode
            launcher.validate(self.c)
            with patch.dict(os.environ, SLURM_JOB_ID='GRAPH_TEST'):
                self.assertEqual(launcher.job_environment(self.c,HERE/'experiment.conf','/result')['DEAR_AG_SUBMIT_MODE'],ag_mode)
        for section,key,value in [('compression','rank_schedule','gentle'),('compression','refresh_k',2),
                                  ('runtime','event_sync',False),('runtime','forward_update_graph','typo')]:
            c=copy.deepcopy(self.c);c[section][key]=value
            with self.subTest(key=key),self.assertRaises(ValueError):launcher.validate(c)

    def test_training_graph_supports_both_ag_modes_with_events(self):
        self.c['compression'].update(rank_schedule='fixed', refresh_k=0, warmup=100)
        for training_mode in ('eager', 'full'):
            for ag_mode in ('all', 'hook'):
                self.c['runtime'].update(training_graph=training_mode,forward_update_graph='off',
                                         ag_submit_mode=ag_mode,event_sync=True)
                with self.subTest(training_mode=training_mode,ag_mode=ag_mode):
                    launcher.validate(self.c)
                    self.c['runtime']['event_sync']=False
                    with self.assertRaises(ValueError):launcher.validate(self.c)

    def test_server_defaults_and_source_window_are_preserved(self):
        t, p = self.c['training'], self.c['compression']
        self.assertEqual((self.c['job']['nodes'], t['batch_size'], t['sentence_len']), (4, 64, 64))
        self.assertEqual((t['num_warmup_batches'], t['num_batches_per_iter'], t['num_iters']), (10, 10, 1000))
        self.assertEqual((p['warmup'], p['rank_schedule'], p['stable_rank_levels']),
                         (5000, 'update_norm_stable', '16,12,8'))
        self.assertEqual(launcher.total_steps(self.c), 10011)
        args = launcher.benchmark_args(self.c)
        def value(flag): return args[args.index(flag) + 1]
        self.assertEqual(value('--num-warmup-batches'), '10')
        self.assertEqual(value('--compress-warmup'), '5000')
        self.assertEqual(value('--nvtx-capture-start'), '5211')
        self.assertEqual(value('--nvtx-capture-steps'), '40')
        self.assertNotIn('--overlap-profile', args)

    def test_typo_and_invalid_windows_fail_before_submission(self):
        cases = [('capture', 'start_step', 5000), ('capture', 'steps', 10000),
                 ('capture', 'nvtx_enabled', False), ('training', 'loss_log_every', 1),
                 ('job', 'gpus_per_node', 2), ('job', 'cpus_per_task', 0), ('job', 'time_limit', '00:99:00'),
                 ('capture', 'sample', 'system-wide')]
        for section, key, value in cases:
            c = copy.deepcopy(self.c); c[section][key] = value
            with self.subTest(key=key), self.assertRaises(ValueError): launcher.validate(c)
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp)/'bad.conf'
            p.write_text((HERE/'experiment.conf').read_text(encoding='utf-8').replace(
                'num_iters = 1000', 'num_itres = 1000'), encoding='utf-8')
            with self.assertRaisesRegex(ValueError, 'num_itres'): launcher.load_config(p)

    def test_cpu_sampling_scope_is_checked_and_forwarded_to_mpi(self):
        for mode in ('none', 'process-tree'):
            with self.subTest(mode=mode):
                self.c['capture']['sample'] = mode
                launcher.validate(self.c)
                env = dict(SLURM_JOB_ID='CPU_TEST')
                with patch.dict(os.environ, env):
                    effective = launcher.job_environment(self.c, HERE/'experiment.conf', '/result')
                self.assertEqual(effective['HELIX_NSYS_SAMPLE'], mode)
                effective['HELIX_HOSTFILE'] = '/hosts'
                command = launcher.mpi_command(self.c, effective)
                self.assertIn('HELIX_NSYS_SAMPLE', command)

    def test_cpu_count_can_be_omitted_or_explicitly_requested(self):
        text = (HERE/'experiment.conf').read_text(encoding='utf-8')
        original = next(line for line in text.splitlines() if line.startswith('cpus_per_task ='))
        for setting, expected in [('', None), ('# '+original, None),
                                  ('cpus_per_task =', None), ('cpus_per_task = auto', None),
                                  ('cpus_per_task = 1', 1), ('cpus_per_task = 8', 8)]:
            with self.subTest(setting=setting), tempfile.TemporaryDirectory() as tmp:
                conf = Path(tmp)/'test.conf'
                conf.write_text(text.replace(original, setting), encoding='utf-8')
                c = launcher.load_config(conf)
                self.assertEqual(c['job']['cpus_per_task'], expected)
                command = launcher.sbatch_command(c, Path(tmp)/'results', conf)
                cpu_flags = [arg for arg in command if arg.startswith('--cpus-per-task=')]
                self.assertEqual(cpu_flags, [] if expected is None else ['--cpus-per-task='+str(expected)])

    def test_node_selection_is_optional_and_hostlist_expressions_are_preserved(self):
        text = (HERE/'experiment.conf').read_text(encoding='utf-8')
        for field in ('nodelist', 'exclude'):
            text = '\n'.join(line for line in text.splitlines()
                             if not line.startswith(field+' =')) + '\n'
        cases = [('', []), ('nodelist =\nexclude =\n', []),
                 ('nodelist = g0014,g0022\n', ['--nodelist=g0014,g0022']),
                 ('exclude = g[0017-0018]\n', ['--exclude=g[0017-0018]']),
                 ('nodelist = g[0014,0022]\nexclude = g0017,g0018\n',
                  ['--nodelist=g[0014,0022]', '--exclude=g0017,g0018'])]
        for settings, expected in cases:
            with self.subTest(settings=settings), tempfile.TemporaryDirectory() as tmp:
                conf = Path(tmp)/'test.conf'
                conf.write_text(text.replace('[job]', '[job]\n'+settings), encoding='utf-8')
                c = launcher.load_config(conf)
                command = launcher.sbatch_command(c, Path(tmp)/'results', conf)
                flags = [arg for arg in command if arg.startswith(('--nodelist=', '--exclude='))]
                self.assertEqual(flags, expected)
                self.assertEqual(command[-3], str(conf.resolve()))

    def test_baseline_bypasses_nsys_and_capture_but_keeps_training(self):
        for key in ('nsys_enabled', 'nvtx_enabled', 'autograd'): self.c['capture'][key] = False
        args = launcher.benchmark_args(self.c)
        self.assertEqual(args[args.index('--nvtx-capture-steps')+1], '0')
        self.assertEqual(args[args.index('--num-iters')+1], '1000')
        env = dict(HELIX_HOSTFILE='/tmp/hosts', PYTHON='/conda/bin/python', MPIPATH='/mpi')
        command = launcher.mpi_command(self.c, env)
        self.assertNotIn(str(HERE/'profile_rank.sh'), command)
        self.assertEqual(command[command.index('-np')+1], '4')
        self.assertEqual(command[command.index('--prefix')+1], '/mpi')

    def test_dry_run_has_no_submission_or_filesystem_writes(self):
        with patch.object(launcher, 'preflight'), patch.object(launcher, 'preview'), \
             patch.object(launcher.subprocess, 'run') as submit, patch.object(Path, 'mkdir') as mkdir, \
             redirect_stdout(io.StringIO()):
            launcher.submit(HERE/'experiment.conf', True)
        submit.assert_not_called(); mkdir.assert_not_called()

    def test_submission_passes_original_conf_and_creates_no_snapshot_files(self):
        with tempfile.TemporaryDirectory() as tmp:
            conf = Path(tmp)/'test.conf'
            text = (HERE/'experiment.conf').read_text(encoding='utf-8')
            conf.write_text(text.replace('output_root = dear/logs/nvtx', 'output_root = '+Path(tmp).as_posix()), encoding='utf-8')
            done = subprocess.CompletedProcess([], 0, '12345;cluster\n', '')
            with patch.object(launcher, 'preflight'), patch.object(launcher, 'preview'), \
                 patch.object(launcher.subprocess, 'run', return_value=done) as submit, \
                 redirect_stdout(io.StringIO()):
                launcher.submit(conf, False)
            command = submit.call_args.args[0]
            self.assertIn('--nodes=4', command)
            self.assertIn('--time=02:00:00', command)
            self.assertEqual(Path(command[-3]), conf.resolve())
            run_dir = Path(command[-1])
            self.assertTrue(run_dir.is_dir())
            self.assertEqual(list(run_dir.iterdir()), [])
            conf.write_text(text.replace('num_iters = 1000', 'num_iters = 900'), encoding='utf-8')
            self.assertEqual(launcher.load_config(command[-3])['training']['num_iters'], 900)

    @unittest.skipUnless(os.name == 'posix', 'Bash integration runs on Linux')
    def test_rank_wrapper_passes_configured_trace_and_preserves_target_arguments(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp); fake = root/'nsys'
            fake.write_text('#!/bin/bash\nprintf "%s\\n" "$@" > "$TEST_NSYS_ARGS"\n')
            fake.chmod(0o755)
            env = os.environ.copy()
            env.update(NSYS_BIN=str(fake), HELIX_REPORT_DIR=str(root), HELIX_NSYS_TRACE='nvtx,cuda',
                       HELIX_NSYS_CUDA_GRAPH_TRACE='node:nvtx-precapture',
                       HELIX_NSYS_SAMPLE='none', TEST_NSYS_ARGS=str(root/'args'),
                       OMPI_COMM_WORLD_RANK='3', SLURM_JOB_ID='CPU_TEST')
            completed = subprocess.run(['bash', str(HERE/'profile_rank.sh'), '/python path/bin/python',
                                        'bert_benchmark.py', '--compress-rank', '16'], env=env)
            self.assertEqual(completed.returncode, 0)
            args = (root/'args').read_text().splitlines()
            self.assertIn('--trace=nvtx,cuda', args)
            self.assertIn('--cuda-graph-trace=node:nvtx-precapture', args)
            self.assertIn('--capture-range=cudaProfilerApi', args)
            self.assertIn('--output='+str(root/'helix_CPU_TEST_rank3'), args)
            self.assertEqual(args[-4:], ['/python path/bin/python', 'bert_benchmark.py', '--compress-rank', '16'])

    @unittest.skipUnless(os.name == 'posix', 'Bash integration runs on Linux')
    def test_cpu_sampling_preflight_stops_on_failed_native_sampling(self):
        for supported in (False, True):
            with self.subTest(supported=supported), tempfile.TemporaryDirectory() as tmp:
                root = Path(tmp); fake = root/'nsys'
                state = 'OK' if supported else 'Fail'
                fake.write_text('#!/bin/bash\nif [[ "$1" == status ]]; then\n'
                                'echo "- CPU Profiling Environment (process-tree): '+state+'"\n'
                                'else\nprintf "%s\\n" "$@" > "$TEST_NSYS_ARGS"\nfi\n')
                fake.chmod(0o755)
                env = os.environ.copy()
                env.update(NSYS_BIN=str(fake), HELIX_REPORT_DIR=str(root), HELIX_NSYS_SAMPLE='process-tree',
                           TEST_NSYS_ARGS=str(root/'args'), OMPI_COMM_WORLD_RANK='0')
                completed = subprocess.run(['bash', str(HERE/'profile_rank.sh'), 'python', 'bert_benchmark.py'],
                                           env=env, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
                self.assertEqual(completed.returncode, 0 if supported else 1)
                self.assertEqual((root/'args').exists(), supported)
                if supported:
                    self.assertIn('--sample=process-tree', (root/'args').read_text())

    @unittest.skipUnless(os.name == 'posix', 'Bash integration runs on Linux')
    def test_job_shell_and_mpi_use_dynamic_node_count_without_gpus(self):
        # Fake scheduler/MPI binaries record calls; no sbatch, CUDA or GPU work.
        for profiling in (False, True):
            with self.subTest(profiling=profiling), tempfile.TemporaryDirectory() as tmp:
                root = Path(tmp); (root/'dear').mkdir(); binaries = root/'bin'; binaries.mkdir()
                fake_env = root/'env.sh'
                fake_env.write_text('export PYTHON='+sys.executable+'\nexport MPIRUN='+str(binaries/'mpirun')+'\n')
                scripts = {
                    'scontrol': '#!/bin/bash\nprintf "node1\\nnode2\\nnode3\\nnode4\\n"\n',
                    'srun': '#!/bin/bash\nprintf "%s\\n" "$@" > "$TEST_SRUN_ARGS"\n',
                    'mpirun': '#!/bin/bash\nprintf "%s\\n" "$@" > "$TEST_MPI_ARGS"\nprintf "%s\\n" "$HELIX_NVTX:$NCCL_DEBUG" > "$TEST_MPI_ENV"\n',
                }
                for name, source in scripts.items():
                    f = binaries/name; f.write_text(source); f.chmod(0o755)
                text = (HERE/'experiment.conf').read_text(encoding='utf-8')
                text = text.replace('project_root = auto', 'project_root = '+str(root))
                text = text.replace('env_script = env_sczd744.sh', 'env_script = '+str(fake_env))
                if not profiling:
                    for key in ('nsys_enabled', 'nvtx_enabled', 'autograd'):
                        text = text.replace(key+' = 1', key+' = 0')
                conf = root/'experiment.conf'; conf.write_text(text, encoding='utf-8')
                env = os.environ.copy()
                env.update(PATH=str(binaries)+os.pathsep+env['PATH'], SLURM_NNODES='4',
                           SLURM_JOB_ID='CPU_TEST', SLURM_JOB_NODELIST='node[1-4]',
                           TEST_SRUN_ARGS=str(root/'srun_args'), TEST_MPI_ARGS=str(root/'mpi_args'),
                           TEST_MPI_ENV=str(root/'mpi_env'))
                completed = subprocess.run(['bash', str(HERE/'job.sbatch'), str(conf), str(HERE), str(root/'result')],
                                           env=env, text=True, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
                self.assertEqual(completed.returncode, 0, completed.stderr)
                args = (root/'mpi_args').read_text().splitlines()
                self.assertEqual(args[args.index('-np')+1], '4')
                self.assertEqual(args[args.index('--compress-warmup')+1], '5000')
                self.assertEqual((root/'srun_args').exists(), profiling)
                if profiling:
                    self.assertIn('--nodes=4', (root/'srun_args').read_text())
                    self.assertIn('--ntasks=4', (root/'srun_args').read_text())
                    self.assertIn(str(HERE/'profile_rank.sh'), args)
                else:
                    self.assertNotIn(str(HERE/'profile_rank.sh'), args)
                self.assertEqual((root/'mpi_env').read_text().strip(), ('1' if profiling else '0')+':INFO')
                self.assertEqual({p.name for p in (root/'result').iterdir()}, {'reports'})


if __name__ == '__main__': unittest.main()
