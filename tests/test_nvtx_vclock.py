"""vClock config forwarding and provider/profiler lifecycle; no GPU jobs."""
import copy
import importlib.util
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
import uuid
from unittest.mock import patch

HERE = Path(__file__).resolve().parents[1] / 'dear' / 'measurement_nvtx'
spec = importlib.util.spec_from_file_location('vclock_launcher_test', HERE / 'submit_experiment.py')
launcher = importlib.util.module_from_spec(spec)
spec.loader.exec_module(launcher)


class ClockConfigTests(unittest.TestCase):
    def test_old_config_defaults_to_off_and_invalid_modes_fail(self):
        text = (HERE / 'experiment.conf').read_text(encoding='utf-8')
        text = '\n'.join(line for line in text.splitlines() if not line.startswith('clock_sync ='))
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / 'old.conf'
            path.write_text(text, encoding='utf-8')
            config = launcher.load_config(path)
        self.assertEqual(config['capture']['clock_sync'], 'none')
        for mode, profiling in [('ntp', True), ('vclock', False)]:
            broken = copy.deepcopy(config)
            broken['capture'].update(clock_sync=mode, nsys_enabled=profiling)
            with self.subTest(mode=mode), self.assertRaises(ValueError):
                launcher.validate(broken)

    def test_vclock_environment_is_shared_and_exported_without_training_flags(self):
        config = launcher.load_config(HERE / 'experiment_vclock.conf')
        with patch.dict(os.environ, {'SLURM_JOB_ID': '1407531'}):
            env = launcher.job_environment(config, HERE / 'experiment_vclock.conf', '/result')
            second = launcher.job_environment(config, HERE / 'experiment_vclock.conf', '/other')
        self.assertEqual(env['HELIX_NSYS_CLOCK_SYNC'], 'vclock')
        self.assertEqual(env['HELIX_VCLOCK_WORKERS'], '4')
        uuid.UUID(env['VCLOCK_DOMAIN_ID'])
        self.assertTrue(40000 <= int(env['VCLOCK_PORT']) < 60000)
        self.assertNotEqual(env['VCLOCK_SOCKET_DIRECTORY'], second['VCLOCK_SOCKET_DIRECTORY'])
        env.update(HELIX_HOSTFILE='/hosts', VCLOCK_PEERS='node1,node2,node3,node4')
        command = launcher.mpi_command(config, env)
        for key in ('HELIX_NSYS_CLOCK_SYNC', 'HELIX_VCLOCK_WORKERS', 'VCLOCK_PEERS',
                    'VCLOCK_DOMAIN_ID', 'VCLOCK_PORT', 'VCLOCK_SOCKET_DIRECTORY'):
            self.assertIn('-x', command[command.index(key)-1:command.index(key)])
        off = copy.deepcopy(config)
        off['capture']['clock_sync'] = 'none'
        self.assertEqual(launcher.benchmark_args(config), launcher.benchmark_args(off))

    def test_calibration_preset_keeps_the_original_capture_and_compression(self):
        config = launcher.load_config(HERE / 'experiment_vclock.conf')
        self.assertEqual(config['job']['nodelist'], 'g0014,g0023,g0048,g0053')
        self.assertEqual(config['compression']['rank'], 8)
        self.assertEqual(config['compression']['warmup'], 100)
        self.assertEqual(config['compression']['rank_schedule'], 'fixed')
        self.assertEqual(config['training']['num_iters'], 104)
        self.assertEqual(launcher.total_steps(config), 1051)
        self.assertEqual((config['capture']['start_step'], config['capture']['steps'],
                          config['capture']['tail_steps']), (1031, 4, 1))


@unittest.skipUnless(os.name == 'posix', 'Provider lifecycle integration requires Bash on Linux')
class ClockLifecycleTests(unittest.TestCase):
    def fixture(self, root, provider_ok, profiler_status, provider_socket=True):
        binaries = root / 'bin'
        binaries.mkdir()
        provider = binaries / 'plugins' / 'vclock' / 'vclock_plugin'
        provider.parent.mkdir(parents=True)
        provider.write_text('#!' + sys.executable + '\n' + (
            'raise SystemExit(23)\n' if not provider_ok else
            'import os, signal, socket, sys, time\n'
            'from pathlib import Path\n'
            'args = sys.argv[1:]\n'
            'Path(os.environ["TEST_PROVIDER_ARGS"]).write_text("\\n".join(args))\n'
            'Path(os.environ["TEST_PROVIDER_ENV"]).write_text("\\n".join(k for k in os.environ if k.startswith("VCLOCK_")))\n'
            'Path(os.environ["TEST_PROVIDER_PID"]).write_text(str(os.getpid()))\n'
            'def stop(*unused):\n'
            '    Path(os.environ["TEST_PROVIDER_STOPPED"]).touch()\n'
            '    raise SystemExit(0)\n'
            'signal.signal(signal.SIGTERM, stop)\n'
            'signal.signal(signal.SIGINT, stop)\n' + (
                'sock = socket.socket(socket.AF_UNIX)\n'
                'directory = args[args.index("--socket-dir")+1]\n'
                'domain = args[args.index("--domain-id")+1]\n'
                'sock.bind(str(Path(directory) / (domain+"-vclock.sock")))\n'
                'sock.listen(1)\n'
                'while True: time.sleep(.05)\n' if provider_socket else
                'time.sleep(.25)\nraise SystemExit(29)\n')))
        nsys = binaries / 'nsys'
        nsys.write_text('#!/bin/bash\nprintf "%s\\n" "$@" > "$TEST_NSYS_ARGS"\n'
                        'printf "%s\\n" "${!VCLOCK_@}" > "$TEST_CONSUMER_ENV"\n'
                        f'exit {profiler_status}\n')
        hostname = binaries / 'hostname'
        hostname.write_text('#!/bin/bash\necho node1\n')
        sleep = binaries / 'sleep'
        sleep.write_text('#!/bin/bash\nexec /bin/sleep .02\n')
        for path in (provider, nsys, hostname, sleep):
            path.chmod(0o755)
        reports = root / 'reports'
        (reports / 'vclock').mkdir(parents=True)
        (reports / 'vclock' / 'provider_rank1.started').touch()
        env = os.environ.copy()
        env.update(PATH=str(binaries) + os.pathsep + env['PATH'], NSYS_BIN=str(nsys),
                   HELIX_REPORT_DIR=str(reports), HELIX_NSYS_CLOCK_SYNC='vclock',
                   HELIX_NSYS_TRACE='nvtx,cuda', HELIX_NSYS_SAMPLE='none',
                   HELIX_NSYS_CUDA_GRAPH_TRACE='node:nvtx-precapture',
                   HELIX_VCLOCK_WORKERS='2', VCLOCK_PEERS='node1,node2',
                   VCLOCK_MODE='provider', VCLOCK_BASE_CLOCK='must-not-leak',
                   VCLOCK_DOMAIN_ID='00000000-0000-0000-0000-000000000001', VCLOCK_PORT='54001',
                   VCLOCK_SOCKET_DIRECTORY=str(root / 'socket'), OMPI_COMM_WORLD_RANK='0',
                   SLURM_JOB_ID='CLOCK_TEST', TEST_PROVIDER_ARGS=str(root / 'provider_args'),
                   TEST_PROVIDER_PID=str(root / 'provider_pid'), TEST_PROVIDER_STOPPED=str(root / 'stopped'),
                   TEST_PROVIDER_ENV=str(root / 'provider_env'),
                   TEST_NSYS_ARGS=str(root / 'nsys_args'), TEST_CONSUMER_ENV=str(root / 'consumer_env'))
        return env

    def test_provider_is_isolated_target_arguments_preserved_and_cleanup_runs(self):
        for status in (0, 37):
            with self.subTest(status=status), tempfile.TemporaryDirectory() as tmp:
                root = Path(tmp)
                env = self.fixture(root, True, status)
                completed = subprocess.run(['bash', str(HERE / 'profile_rank.sh'), '/python path/bin/python',
                                            'bert_benchmark.py', '--compress-rank', '8'],
                                           env=env, stdout=subprocess.PIPE, stderr=subprocess.PIPE, timeout=15)
                self.assertEqual(completed.returncode, status, completed.stderr.decode())
                args = (root / 'nsys_args').read_text().splitlines()
                self.assertIn('--enable=vclock,--domain-id,' + env['VCLOCK_DOMAIN_ID'] +
                              ',--socket-dir,' + env['VCLOCK_SOCKET_DIRECTORY'], args)
                self.assertIn('--trace=nvtx,cuda', args)
                self.assertIn('--cuda-graph-trace=node:nvtx-precapture', args)
                self.assertEqual(args[-4:], ['/python path/bin/python', 'bert_benchmark.py', '--compress-rank', '8'])
                provider_args = (root / 'provider_args').read_text().splitlines()
                self.assertEqual(provider_args[provider_args.index('--peers')+1], 'node2')
                self.assertIn(env['VCLOCK_DOMAIN_ID'], provider_args)
                self.assertIn(env['VCLOCK_SOCKET_DIRECTORY'], provider_args)
                self.assertEqual((root / 'consumer_env').read_text().strip(), '')
                self.assertEqual((root / 'provider_env').read_text().strip(), '')
                self.assertIn('vClock requested', completed.stdout.decode())
                self.assertTrue((root / 'stopped').is_file())
                with self.assertRaises(ProcessLookupError):
                    os.kill(int((root / 'provider_pid').read_text()), 0)

    def test_failed_provider_stops_before_training(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            env = self.fixture(root, False, 0)
            completed = subprocess.run(['bash', str(HERE / 'profile_rank.sh'), 'python', 'bert_benchmark.py'],
                                       env=env, stdout=subprocess.PIPE, stderr=subprocess.PIPE, timeout=15)
            self.assertNotEqual(completed.returncode, 0)
            self.assertFalse((root / 'nsys_args').exists())

    def test_alive_provider_without_socket_does_not_start_profiler(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            env = self.fixture(root, True, 0, provider_socket=False)
            completed = subprocess.run(['bash', str(HERE / 'profile_rank.sh'), 'python', 'bert_benchmark.py'],
                                       env=env, stdout=subprocess.PIPE, stderr=subprocess.PIPE, timeout=15)
            self.assertNotEqual(completed.returncode, 0)
            self.assertTrue((root / 'provider_args').exists())
            self.assertFalse((root / 'nsys_args').exists())


if __name__ == '__main__':
    unittest.main()
