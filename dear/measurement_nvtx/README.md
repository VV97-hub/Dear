# 用一份 conf 提交 Helix 测量

日常只修改同目录的 `experiment.conf`。这是 INI 配置：一行一个参数，可写中文注释；等号右边不要加引号，不写 `export`。参数名写错或漏填会在提交前报错。

`[job]` 的 `cpus_per_task` 为可选项：可以删除、注释、留空或填 `auto`，提交时均不传 `--cpus-per-task`。当前集群 `gpu` 分区默认 `DefCpuPerGPU=8`，已通过 `sbatch --test-only` 和历史 `AllocCPUS` 验证，每节点一张 GPU 时默认分配 8 个 CPU。显式填 `1` 就是覆盖默认值，申请每任务 1 个 CPU。已提交作业的 CPU 申请不会随 conf 修改而改变，需要在下次提交时生效。

## 节点选择

在 `[job]` 中填写，两个新选项均可留空、注释或省略：

```ini
[job]
nodes = 2
nodelist = g0014,g0022
exclude = g0017,g0018
```

`nodes` 是节点数量；`nodelist` 对应 `sbatch --nodelist`（`-w`），请求指定节点；`exclude` 对应 `sbatch --exclude`（`-x`），禁止分配这些节点。上例会将 `--nodes=2 --nodelist=g0014,g0022 --exclude=g0017,g0018` 加入提交命令。节点名单也可写成 `g[0014,0022]` 或 `g[0017-0018]`，INI 中不加引号。

如希望固定在列出的节点上运行，请让 `nodes` 与指定节点数量一致。不要把 `nodelist` 当作可任选部分节点的候选池；节点可用性、表达式及与排除名单的冲突由 Slurm 检查。指定节点忙时仍可能排队。只想排除某些节点时，将 `nodelist` 留空；两项均留空时由 Slurm 自动选择。

修改后先执行 `bash submit.sh --dry-run`，在输出末尾核对完整 `sbatch` 命令。节点选择仅影响新提交的作业，不能修改已排队作业的资源申请。MPI hostfile 继续使用 Slurm 最终分配的节点。

## 提交

在服务器的本目录执行：

```bash
# 1. 编辑配置
nano experiment.conf

# 2. 检查最终参数和采集窗口；不会提交任务或申请 GPU
bash submit.sh --dry-run

# 3. 提交。此命令会申请配置中的 GPU 资源
bash submit.sh
```

也可以复制配置，为不同实验分别保存一份：

```bash
cp experiment.conf experiment_p1.local.conf
nano experiment_p1.local.conf
bash submit.sh experiment_p1.local.conf --dry-run
bash submit.sh experiment_p1.local.conf
```

提交成功后会显示 Job ID、日志文件和报告目录。不复制 conf，不生成配置 JSON 或提交命令记录。资源按提交时的配置申请；训练与采集参数在作业启动时从原 conf 读取，排队期间修改 conf 会影响尚未启动的任务。Python 训练开始后，参数不会随 conf 的后续修改动态变化。

仓库中的 `experiment.conf` 是可复用的默认模板。个人实验参数使用 `*.local.conf`，Git 会忽略这类文件；需要长期保存的实验方案可另取明确文件名后有意提交。原始日志、Nsight 报告和本机数据不随启动代码提交。修改本地模板不会自动覆盖服务器上正在使用的配置。

## 参数分别在哪里

| 文件／分组 | 修改内容 |
|---|---|
| `experiment.conf` 的 `[job]` | 节点数、指定/排除节点、GPU、CPU、分区、QoS、时限、输出根目录 |
| `[training]` | 模型、每卡 batch、句长、训练预热、每轮 batch 数、轮数、通信流数和融合阈值 |
| `[compression]` | 压缩器、rank、压缩启用时间、refresh、embedding、动态 rank 策略及其阈值 |
| `[runtime]` | event sync、通信 fp16 开关、NCCL 日志等 |
| `[capture]` | Nsight／NVTX 开关、自动算子标记、采集窗口、trace 类型 |
| `[paths]` | 项目、环境脚本和 Nsight 安装包路径 |
| `env_sczd744.sh` | Conda、CUDA/MPI 库路径、NCCL 网卡、HCA、GID、IB 设置；换环境才修改 |
| `submit.sh`、`submit_experiment.py`、`job.sbatch` | 固定执行逻辑，日常不修改参数 |
| `bootstrap_nsys.sh` | 每个计算节点解压当前 2026.5.1 Nsight CLI；换安装包版本时检查此文件 |
| `profile_rank.sh` | 固定的 Nsight 捕获方式和报告命名；trace/sample 来自 conf |
| `bert_benchmark.py`、`helix_capture.py` | 训练与捕获实现；更改实现时才修改 |

新链路：`submit.sh → submit_experiment.py → sbatch job.sbatch → 环境/每节点 CLI → MPI → 每个 rank 的 Nsight/Python`。

**此入口不经过旧的 `submission_command.txt`、`measurement_runtime/submit_smoke.sbatch`、`submit_nvtx.sbatch`、`run_mpi_nvtx.sh` 或 `horovod_mpi_cj.sh`。**这些旧入口保留用于历史复现；修改它们不会覆盖新 conf。

## 默认值来源与窗口

训练默认值于 2026-11-26 通过 SSH 核对服务器 `/data/home/sczd744/run/dear_pytorch-master/dear/horovod_mpi_cj.sh` 及 `bert_benchmark.py`，为 4 rank、每卡 batch 64、句长 64、10 步训练预热、每轮 10 batch、1000 轮、`compress_warmup=5000`、`rank_schedule=update_norm_stable`。rank 初始为 16，可按稳定性选择 16/12/8，不能把整个窗口假定成固定 rank 16。

CPU 数默认不指定，沿用集群的 GPU 配套 CPU 分配。时限 2 小时和采集窗口是本测量入口的申请/测量设置，不是 Python 原默认值。2 小时为申请上限，不保证训练一定在此时限内完成。

全局 step 从 0 开始：step 0 为初始调用，step 1--10 为训练预热，`Iter #0` 为 step 11--20。

```text
Iter #i 的首步 = 1 + num_warmup_batches + i * num_batches_per_iter
总训练调用 = 1 + num_warmup_batches + num_iters * num_batches_per_iter
```

默认核心采集 step 5211--5250，对应 `Iter #520--523`，再记录尾步 5251 来消费源 step 5250 的延迟更新。分析脚本依据核心 `source_step` 筛选；报告还包含边界/尾步活动。该窗口晚于压缩开始的 step 5001；仍需用时间线检查实际稳定性。

窗口选择不改变训练长度。采集结束后训练继续执行剩余轮次；若只想运行到该窗口附近，应显式缩短 `num_iters`，这属于训练参数变更。

## 开关

跨节点时钟关系可在 `[capture]` 设置 `clock_sync = vclock`；`none` 关闭。省略此项的旧配置保持关闭。四rank校准短测及启动、报告检查方法见 [VCLOCK.md](VCLOCK.md)，可直接执行 `bash submit.sh experiment_vclock.conf --dry-run`。

算子分析使用：

```ini
[capture]
nsys_enabled = 1
nvtx_enabled = 1
autograd = 1
```

只想保留手工阶段标记时，将 `autograd` 改为 0。无采集吞吐对照请将以上三项都设为 0，此时不解压 CLI、不启动 Nsight，直接启动 Python。单独设置 `nsys_enabled=0` 不会自动关闭手工 NVTX 标记；自动算子 profiler 则只在 Nsight 窗口中启用。

Nsight 开始/结束和自动算子标记会引入边界开销；带采集的控制台吞吐统计不能直接当作无采集吞吐。

## CPU 热点

在 `[capture]` 设置：

```ini
trace = cuda,nvtx,osrt
sample = process-tree
```

CPU 指令位置/调用栈采样范围为每个 rank 的进程及其子进程，采集窗口仍使用 `start_step/steps/tail_steps`。`sample=none` 关闭此类采样，但保留 CUDA、NVTX、OSRT。新入口不开放与本实验无关的整机采样 `system-wide`。Nsight 关闭时不会启动 CPU 采样。

每个 rank 会先在实际计算节点执行 `nsys status --environment`。如诊断明确显示 `CPU Profiling Environment (process-tree): Fail`，立即停止启动并给出原因。普通用户的原生 CPU 采样通常需要 `perf_event_paranoid<=2` 且 `perf_event_open` 可用；由管理员评估设置或授予适当权限，不在提交脚本中修改系统参数。

2026-11-26 检查登录节点 ln01：`perf_event_paranoid=4`、`perf_event_open: Fail`、process-tree 采样检查失败。计算节点诊断未获资源，尚不能确认计算节点的权限。不能把仅配置为 process-tree 当作已经采到了 CPU 数据。

采集成功后，在 Nsight GUI 打开 rank 报告，选中目标时间段/线程并筛选采样，查看 CPU Sampling 的 Bottom-Up、Top-Down 或 Flat 函数表。按自身样本数/占比查找热点，再用 Top-Down 查看调用路径；线程等待结合 OSRT 时间线分析。原生采样不等于 Python 函数级统计：当前 py38 环境不能使用 Nsight 要求 Python 3.9+ 的 `--python-sampling` 功能。

CPU 热点建议使用比两个 step 更长的窗口（例如 20--40 步），以获得足够样本；CPU 采样也会增加测量开销。纯吞吐对照仍应关闭 Nsight/NVTX。

## 结果

每次提交自动创建独立目录，默认在项目的 `dear/logs/nvtx/<时间_实验名_随机后缀>/`：

```text
job_<JobID>.out           作业日志
reports/                 每个 rank 的 nsys 报告及 hostfile
```

每个节点的 CLI 解压发生在作业内，节点数读取实际 `SLURM_NNODES`，不再写死为两个节点。新入口只支持每节点一个 rank、一张 GPU，MPI rank 数从节点数推导，无需再单独维护 `NWORKERS`。

本地修改需同步到服务器后再提交；修改本地归档 TXT 不会改变服务器任务。学习率 `5e-5`、AdamW `eps=1e-6` 仍来自现有训练源码，本 conf 没有伪造不可生效的学习率参数。

### 第一阶段 CUDA Graph：模块内解码、平均、AdamW

`[runtime] forward_update_graph = off` 为默认原路径。设置 `module` 时，支持 `ag_submit_mode = all` 或 `hook`，要求 `event_sync = 1`，以及 `[compression] compressor = halfrankk`、`rank_schedule = fixed`、`refresh_k = 0`。其他训练、Nsight窗口参数不自动改变。仍用 `bash submit.sh experiment.conf --dry-run` 检查和 `bash submit.sh experiment.conf` 提交。

每个前向模块沿用原有 AG 完成事件等待，随后重放连续的因子装载/解码 → 梯度平均 → AdamW更新；模型前向、BP、编码与NCCL不在图内。P/Q各建一个缓存。压缩预热期间仍走原更新路径；第一次使用每个模块/因子时建图，建议观测窗口安排在这两轮建图之后。

AdamW的Python整数step在每次成功提交重放后逐参数递增，bias correction仍按原Python公式在重放前计算，系数用固定GPU缓冲区读取，每模块一次异步H2D更新。两个固定pinned host槽及完成事件防止异步拷贝尚未完成时被CPU覆写。此方式仍保留部分CPU准备成本，并非捕获了CPU逻辑。GPU更新采用含动态系数的addcmul_，需要以容差比较数值，不能保证逐位一致。

建图前有一次设备同步；预热仅操作参数、动量、因子、输入的副本，捕获本身不执行数值更新，不会多走AdamW步。系数传输及重放沿用同一计算流，故继承AG等待。适用范围为连续CUDA FP32参数、固定形状/压缩秩与AdamW超参数；指针、布局或超参数变化会明确报错，不静默回退。图可能增加显存占用；首次建图耗时不是稳态重放性能。

日志有 `[Forward graph] mode=...` 和逐模块的 `captured` 记录。NVTX外层为 `forward_graph_capture` / `forward_graph_replay`；内部CPU注解只在预热/捕获时运行，不会随GPU图重放，当前分析脚本不能沿用逐CPU启动关联来准确拆分图内解码和优化器阶段。GPU时间线可查看具体kernel；细分图节点需另核查Nsight图追踪设置。

数值验证（不需要comm_core、MPI、BERT或数据集）：在仓库根目录执行 `python -m unittest discover -s tests -p test_forward_update_graph.py`。有PyTorch可执行CPU对照；有CUDA可执行真实捕获、P/Q交替、多步step与动量对照。完整分布式训练吞吐和收敛需另测。

当前 BERT DataLoader 使用 `persistent_workers=True`、`pin_memory=False`：前者在数据迭代器耗尽后复用 worker，减少重复 fork 和初始化；后者避免后台 pin-memory 线程在默认 global 捕获期间调用 CUDA API。Graph 系数使用的两个 pinned host 槽仍然保留。关闭 Graph 开关不会自动恢复这两项 DataLoader 设置。

复用已完成的短测时，编辑现有 `experiment.conf` 中相应字段（以下不是完整配置文件）：

```ini
[training]
num_warmup_batches = 10
num_batches_per_iter = 10
num_iters = 120
loss_log_every = 500

[compression]
rank = 8
rank_schedule = fixed
warmup = 100
refresh_k = 0

[runtime]
forward_update_graph = module
ag_submit_mode = all
event_sync = 1

[capture]
nsys_enabled = 0
nvtx_enabled = 0
autograd = 0
```

随后在 `measurement_nvtx` 目录执行 `bash submit.sh experiment.conf --dry-run` 检查，再执行 `bash submit.sh experiment.conf` 提交。需要采集 GPU 时间线时，将 `loss_log_every=0`、`nsys_enabled=1`、`nvtx_enabled=1`、`autograd=1`，并设置建图完成后的 capture 窗口；例如上述短测使用 `start_step=501`、`steps=8`、`tail_steps=1`。配置默认仍为 Graph 关闭，不自动覆盖原训练参数。

四节点训练 job1416201（模块图）、job1417309（另启用 persistent workers）及 job1418299（关闭采集、稀疏输出 loss）均已完成 120 个 Iter。最后一次仅记录 rank0 的 3 个 loss，未见非有限值；不同节点和采集设置不能构成严格的性能 A/B，稀疏 loss 也不能替代多步 GPU 数值等价测试。测试脚本在无 PyTorch/CUDA 时会明确跳过相应检查，应查看 skipped 数量。

### 第二阶段：整批训练图（实验路径）

在现有 `[runtime]` 中使用 `training_graph = full`，同时设 `forward_update_graph = off`，避免嵌套捕获。`training_graph = eager` 是同路径但不捕获的对照；`off` 保留原入口。两种新路径均要求固定 HalfRankK、`refresh_k=0`、`event_sync=1`、FP32，支持 `ag_submit_mode=all` 或 `hook`，继续使用当前 DataLoader 的 persistent workers、pin-memory 关闭设置。不要在这个阶段启用动态 rank、AMP、refresh、激活 checkpoint 或旧 overlap 同步探针。

AG 对比直接使用现有 `ag_submit_mode`，分别提交两个任务；无需新增比较模式。`all` 在完整训练片段开头提交所有组；`hook` 只预提交 group0，后续组沿用原前向 hook 的逐组提交顺序。两者均保留每组 AG 完成事件到该组解码/更新的依赖。完整图的 Python hook 只在预热/捕获期间执行，重放时运行的是已捕获节点和事件边，而非再次从 CPU 逐 hook 提交通信；若两种捕获得到相同 GPU 依赖图，重放性能可能接近。子模块图的通信位于图外，hook 模式仍由 CPU 每批逐组提交。报告新增 `ag_submit_mode`、`ag` 和 `ag_wait` 记录，用于核对顺序；运行期间不允许切换 AG 模式。

每张图的边界是：

```text
上一批的 RS shard
  → AG 全组按序入队
  → 本组 AG 完成事件 → 本模块解码 / 平均 / AdamW → 本模块前向
  → loss → backward
             梯度 hook → 本参数编码 → 打包 → 组内全 ready 时立即 RS
             后续 BP 与已提交 RS 继续交错
  → 最后 RS 的事件回接计算流 → 下一张图
```

不是等 backward 返回后才集中编码/RS。现有 `_make_hook()`、组 ready 标志和 `collective_async_()` 在捕获期间照常执行，其 GPU 提交和事件边被记录；重放不再次运行 Python hook。AG 沿用单通信流顺序，每组的前向消费仍通过事件等待。AG/RS 流从捕获原点 fork，RS 最后完成事件回接原计算流；AG 通过原有前向 consumer wait 回接，不允许悬空的捕获分支。

使用两张图：偶数 step 的 `G_P` 消费上一批 Q、产生本批 P；奇数 step 的 `G_Q` 消费上一批 P、产生本批 Q。CPU 每个 batch 更新一次所有参数的动态 AdamW 系数，固定 GPU 系数表一次 H2D，再提交一次整批 replay；逐参数 Python step 只在实际提交后递增一次。默认 `training_graph_warmup = 4`，使用四个真实 batch 在侧计算流训练预热，计入正常步数；每张图捕获本身不执行训练更新，首次 capture 后立即 replay 当前 batch。参数、P/Q、残差、pad/shard、模型 buffer 地址和超参数变化会报错，不自动回退。

切换时会先同步、清理旧事件，并从仍有效的上一批 shard 再提交一次 AG；这是一次性过渡成本。稳态把上一批 AG 放到下一张图开头，参数更新仍保持一批延迟。图末回接最后 RS，可能减少跨 batch 的拷贝重叠；它是先保证依赖封闭的原型，不等同于零边界成本的最终最优流水线。

Hugging Face SDPA 的 mask 辅助函数可能通过 `bool(torch.all(...))` 触发 CPU 等待，无法捕获。因此 `eager/full` 两种新路径统一设置 BERT eager attention。性能 A/B 必须比较 `training_graph=eager` 和 `full`，不能把它们与旧 SDPA 路径的差值全部归因于 Graph。Dropout 使用 PyTorch 默认 CUDA RNG，由 CUDAGraph 维护重放 RNG 状态；输入数据和 MLM mask 的 CPU 准备、H2D 在图外。

PyTorch 2.1.2 / CUDA 11.8 的原生 embedding 反向在输入索引数大于 3072 时会进入另一分支，本环境的 `unique_by_key` 在捕获中触发同步错误（batch64×seq64=4096，旧的小 batch 短测不会触发）。`graph_embedding.py` 对大输入分块调用原生 dense embedding backward，每块最多 2048 个索引，再累加权重梯度；保留 padding 和共享权重语义，浮点加法次序可能不同。仅支持 `max_norm=None, scale_grad_by_freq=False, sparse=False` 的 embedding。`training_graph=eager/full` 默认启用该兼容路径；整批与子模块对照时强制两阶段都启用，不能把更换 embedding 反向的收益单独归因于 Graph。单独验证用 `tests/test_graph_embedding.py`，包含重复索引、padding、共享权重梯度与大输入 CUDA 捕获/重放对照。

建议先关闭 Nsight，密集检查 loss，并对比上述两种模式。编辑现有 conf 的相应字段：

```ini
[training]
num_warmup_batches = 10
num_batches_per_iter = 10
num_iters = 120
loss_log_every = 10

[compression]
rank = 8
rank_schedule = fixed
warmup = 100
refresh_k = 0

[runtime]
forward_update_graph = off
training_graph = full
training_graph_warmup = 4
ag_submit_mode = all
event_sync = 1

[capture]
nsys_enabled = 0
nvtx_enabled = 0
autograd = 0
clock_sync = none
```

仍用 `bash submit.sh experiment.conf --dry-run` 和 `bash submit.sh experiment.conf`。提交器给所有 rank 透传同一模式，`full` 设置 `NCCL_GRAPH_MIXING_SUPPORT=0`。每次捕获前在图外用控制 collective 核对各 rank 的 step、输入形状、组结构和预热 hook 顺序；所有 rank 必须一致进入 P/Q 捕获与重放。若顺序变化、RS 提前/漏提交或某模块重复更新，立即失败。报告目录的 `training_graph_rank*.json` 记录捕获时的 CPU 提交顺序，不能当 GPU 实际执行时间线。

需要 Nsight 时关闭 loss 输出，在两张图都建成后采集；上述配置可用 `start_step=501, steps=8, tail_steps=1`。稳态 NVTX 只有 `training_graph_replay` 外层，不会重跑捕获时的细粒度 Python NVTX。原 `analyze_nvtx.py` 不支持图内节点归属，不能拿它的旧结果声称新的重叠率或空闲比例；应在 Nsight 中检查 graph/node 追踪记录。

测试：`python -m unittest discover -s tests -p test_training_graph.py -v`。无 CUDA 时运行提交顺序协议检查并跳过真实重放测试；有 CUDA 时用生产 hook、编解码及通信 wrapper，在两条独立 CUDA 通信流上比较 P/Q 多步重放与 eager 的 loss、参数、动量和残差。默认的 copy transport 不验证 NCCL；真实多 rank 验证需在原 MPI/CUDA 环境中设置 `HELIX_GRAPH_TEST_NCCL=1`、`NCCL_GRAPH_MIXING_SUPPORT=0`，由 MPI 启动同一测试。完整 BERT 和真实 NCCL 都需要 GPU 实测通过后才能判断正确性及性能。

集群短测脚本为 `tests/run_training_graph_smoke.sh`，复用现有 `env_sczd744.sh`。Graph 单元测试和 BERT 集成短测统一保存在 `dear/logs/graph_tests/`，与常规实验的 `dear/logs/nvtx/` 同级。默认 Slurm 日志为 `graph_tests/graph_smoke_<jobid>.out`，报告和 hostfile 为 `graph_tests/training_graph_unit_<jobid>/`；命令行显式传入 `sbatch --output` 时应使用同一目录。在仓库根目录提交（每节点一张 GPU）：

```bash
mkdir -p dear/logs/graph_tests
sbatch -N 2 -p gpu --gres=gpu:1 --ntasks-per-node=1 --qos=gpugpu --time=00:06:00 --exclude=g0052,g0087,g0005 tests/run_training_graph_smoke.sh
```

不加参数运行上述数值对照；脚本后追加 `--bert` 则运行 batch=4、seq=16、rank=2 的 35-batch BERT 集成短测。后者参数仅为快速排错，日常实验继续用 conf 提交链路。

2026-12-06 验证：job1418708 在两节点真实 NCCL 上完成 P/Q 连续重放数值对照，loss、参数、AdamW 一二阶矩与 EF 残差均在 `rtol=3e-5, atol=3e-6` 内一致。job1418714 完成上述 BERT 集成短测（35 个 rank0 loss 均有限）；step11/12 分别捕获 Q/P，此后持续重放。两个 rank 的每张图均记录 105 次模块更新、206 次梯度/编码/打包和 16 次 RS，RS 顺序为 group15→0；第一次 RS 提交后仍有 191 个梯度 hook 未执行。这验证了捕获的提交交错与端到端可执行性，不是实际 GPU 重叠率或大 batch 性能/收敛结论。

参考：[PyTorch 2.1 whole-network capture 与约束](https://docs.pytorch.org/docs/2.1/notes/cuda.html#whole-network-capture)、[NCCL CUDA Graph 要求](https://docs.nvidia.com/deeplearning/nccl/user-guide/docs/usage/cudagraph.html)。

### 同一节点分配内对比子模块图与整批图

设置 `[runtime] graph_comparison = module_full` 后，仍执行 `bash submit.sh experiment.conf`。一个 Slurm 作业依次启动两次全新的 MPI 训练进程，先前向更新图和反向编码图（`forward_update_graph=module, backward_encode_graph=module, training_graph=off`），再整批图（`forward_update_graph=off, backward_encode_graph=off, training_graph=full`），复用同一组节点、GPU、CPU 分配与 hostfile。两阶段读取同一份 conf 的训练、压缩和采集参数，请在作业结束后再编辑该 conf。

该对照允许按 `[capture]` 配置 NVTX、Nsight、autograd 标记及 vClock，两阶段继承相同采集设置，报告分别写入 `module/reports/` 和 `full/reports/`。开启 Nsight 时仍要求 `loss_log_every=0`，采集窗口必须在压缩及整批 P/Q 建图完成后；未采集时允许自行设置 loss 输出频率。纯吞吐比较可关闭监控，带监控的结果用于分析执行时间线。为控制已有实现差异，两阶段固定 eager attention、分块原生 embedding 反向、batch 末读取 loss、`NCCL_GRAPH_MIXING_SUPPORT=0`；日志打印实际控制值。现有子模块更新图的 GPU 数学实现保持不变，原单模式运行在 `graph_comparison=off` 时保留原行为。

例如四节点、batch64、seq64、固定 rank8、压缩 warmup100、训练 warmup10、每 Iter10 batch、120 Iter，设 `loss_log_every=10`。完整日志分别保存为任务目录内 `module/training.out` 和 `full/training.out`；主 `job_*.out` 记录阶段切换，`comparison_result.json` 记录退出码与阶段日志位置。若第一阶段失败，停止后续测试。恢复单模式训练时设置 `graph_comparison=off`。

这是新整批实现与原模块实现的端到端比较，包含 AG 提交边界、计算流及 Python 调度路径的变化。虽然相同节点可减少节点差异，但只有一组顺序测试仍有运行顺序和系统负载影响；不能视为已得到重复实验的统计结论。

### AG 提前提交实验

在 `experiment.conf` 的 `[runtime]` 设置 `ag_submit_mode = all`（集中入队）或 `hook`（旧路径），然后统一执行 `bash submit.sh experiment.conf`。显式 conf 值优先于同名环境变量；旧 conf 省略或留空此项时，仍读取 `DEAR_AG_SUBMIT_MODE`，未设置则为 `all`。`all` 要求 `event_sync = 1`，配置校验会在提交前检查。dry-run 显示最终生效模式；Slurm/MPI 透传至所有 rank。

当前源码默认 `DEAR_AG_SUBMIT_MODE=all`：在 `_bp_barrier()` 完成 P/Q 布局准备、设置 RS→AG 依赖后，将本批各组 AG 按 `0..num_groups-1` 入队。AG 仍在单一通信流中顺序执行；前向 hook 只为计算流安排对应组完成事件的等待，随后按原顺序解码、更新参数并前向，不再逐组启动后续 AG。

此模式要求 `event_sync = 1`、当前单流 `CommReduceScatter` 和支持事件等待的 `comm_core`。不满足条件会报错，不会悄悄退回整队主机同步。各组等待均已入队后才清理事件；新批次开始前检查旧 handles 已清理。refresh step 仍走原来的 refresh 路径。输入、P/Q 因子、布局、通信尺寸和解码/优化器公式不因调度改变。

在服务器同步并验证新源码后，沿用现有入口进行对照：

```bash
# 默认：barrier 中提前入队全部 AG
bash submit.sh experiment.conf

# 对照：将 conf 的 [runtime] ag_submit_mode 改为 hook 后提交
bash submit.sh experiment.conf
```

现有 Slurm/MPI 链路显式透传此变量，rank0 日志输出 `[AG schedule] submit_mode=... event_sync=...`。所有 rank 必须选择相同模式；不要在同一个作业内混用。对照时保持其他训练和采集参数一致。

本地调度回归见 `tests/test_ag_submission.py`：直接执行生产调度方法，使用确定性队列检查 RS fence、AG 组序、逐组等待、乱序 hook、事件清理、缺失 handle、P/Q 视图和 refresh 路径。它不验证真实 NCCL 传输、张量数值或吞吐；上线前仍需 GPU 短测和原路径数值对照。性能测试关闭强制同步探针（`DEAR_OVERLAP_NEEDS_SYNC=0`），主结果使用无 Nsight 训练计时。

`[capture] cuda_graph_trace` 控制 Nsight 的 `--cuda-graph-trace`，支持 `graph`（默认，整图边界）、`node`（图内节点）、`node:nvtx-precapture`（图内节点及采集开始前建图时的 NVTX 投影）。后者适合先建图、后开启采集的短窗口诊断，需要支持该选项的 Nsight；节点采集、提前记录都会增加监控开销，不能据此替代无监控吞吐测试。仅在 `nsys_enabled=1` 时生效，普通采集、vClock 和 module/full 对照的两阶段均透传相同设置。旧 conf 未填写时仍使用 `graph`。旧报告不能通过重新导出补出图内节点。

反向编码图：`[runtime] backward_encode_graph=off|module`，参数名保持兼容，默认 off，可独立于 `forward_update_graph=module` 开启。只支持固定 HalfRankK、refresh_k=0、event_sync=1、FP32、nstreams=1、training_graph=off。当前按需要压缩的参数分别建 P/Q 图：梯度 hook 使用必要的 `grad + residual` 加法直接写入固定工作区，随后立即重放正交化／投影／残差更新／打包图，不再复制完整梯度到中转区，也不等待同模块其他参数。未压缩参数走原来的直接打包路径，不创建纯拷贝图。RS 仍由原有图外通信组就绪门控提交，计算流事件保证打包→RS 依赖；不会等待 RS 完成才继续 BP。前两种 P/Q bootstrap 使用原路径，在 BP 结束、GPU/RS 同步后的安全位置建图，稳态不增加全设备同步。缺失或重复梯度、流/布局变化均报错，不支持梯度累积或动态缺失参数。

旧／新反向实现对照：在相同的 `backward_encode_ab.sbatch` 命令后添加 `--previous-source /absolute/path/to/saved/backward_encode_graph.py`，执行“仅前向、旧A、新A、新B、旧B”五阶段，每阶段120个 Iter。每阶段冻结 Python 源码、记录 encoder SHA256，模型与数据使用现有目录；不改写或生成 conf。需按五阶段总时长设置 Slurm time limit。结果仍进入 `logs/nvtx/<YYYYMMDD_HHMMSS>_<experiment_name>_<6位标识>/`。

正确性短测可用 `tests/run_training_graph_smoke.sh --bert-backward`，先执行 GPU 数值测试，再执行 35 个 batch 的 BERT 前向和反向图短测。正式无监控对照在仓库根目录用 `sbatch -N 4 -p gpu --gres=gpu:1 --qos=gpugpu --time=00:30:00 --exclude=g0052,g0087,g0005 dear/measurement_nvtx/backward_encode_ab.sbatch` 提交。它依次运行仅前向图与前向加反向图，各 120 个 Iter，loss 每 10 个 batch 输出一次，模型、batch、序列长度、压缩和 AG 参数取自现有 conf。结果保存在 `dear/logs/nvtx/<YYYYMMDD_HHMMSS>_<experiment_name>_<6位标识>/`，含 `job_<job>.out`、阶段日志、`backward_comparison.json` 和各 rank 的图数、重放数、工作区字节数及显存峰值。


`graph_comparison=module_full` 的当前语义为：第一阶段 `module` 同时启用前向更新图和反向编码图（forward_update_graph=module、backward_encode_graph=module、training_graph=off）；第二阶段 `full` 关闭两种子模块图并启用整批图（off、off、full）。入口自动覆盖父配置的三个图开关，每阶段保留其他训练／压缩／采集参数，分别启动全新 MPI 进程，结果仍保存到 module/ 和 full/。日志与 comparison_result.json 的 graph_modes 明确记录实际开关；旧结果不能仅凭 module 目录名判断是否启用了反向图，应查看当时日志。本次语义变更不影响 dear/measurement_nvtx/run_backward_encode_ab.py 的“仅前向 vs 前向＋反向”独立实验。

正式性能／收敛对照统一保存在 `logs/nvtx/`；`logs/graph_tests/` 仅保存单元测试和集成冒烟短测，不再通过 smoke 入口提交正式 AB 实验。
