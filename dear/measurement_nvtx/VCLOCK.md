# 用 vClock 采集跨节点时间关系

在 conf 的 `[capture]` 中设置 `clock_sync = vclock`。`none` 关闭；省略此项的旧配置仍按关闭处理。vClock 需要 `nsys_enabled = 1`。关闭 Nsight 做吞吐对照时，同时设 `clock_sync = none`。

直接使用四 rank 短测配置：

```bash
cd /data/home/sczd744/run/helix_nvtx_smoke_20261125_1874nh6s/dear/measurement_nvtx
bash submit.sh experiment_vclock.conf --dry-run
bash submit.sh experiment_vclock.conf
```

该配置固定在 g0014、g0023、g0048、g0053 上运行；节点忙时会排队。它沿用 job1407531 的采集前训练配置：BERT base、每卡 batch64、句长64、训练预热10 batch、固定 rank8、压缩预热100 batch，从 step1031 记录4个核心 batch及1个尾步。总 Iter 由200缩短为104，在记录结束后尽快退出。它仍需先执行到 step1031，并非只训练5个 batch。

## 自动启动的内容

`submit_experiment.py` 为该作业生成共享的 vClock domain UUID、UDP端口和每节点独立的临时 socket目录，从实际 Slurm hostfile 得到节点名单，再通过 MPI 传给各 rank。每个节点的 Nsight CLI 仍由 `bootstrap_nsys.sh` 从现有安装包解出。

`profile_rank.sh` 检查 CPU采样配置后，将校准任务交给 `profile_vclock_rank.sh`。后者在每节点启动一个 provider，等待所有 provider 启动并预留3秒交换时钟测量，确认本节点的 Unix socket 已就绪，随后执行：

```bash
nsys profile --enable="vclock,--domain-id,$VCLOCK_DOMAIN_ID,--socket-dir,$VCLOCK_SOCKET_DIRECTORY" ...
```

provider 与 profiler consumer 通过命令行显式使用同一 domain和socket目录。脚本分别清理这两个子进程继承的 `VCLOCK_*` 环境变量，避免 `VCLOCK_PEERS` 或 `VCLOCK_MODE` 将 consumer 误启动为 provider；父进程和 MPI 配置保持原样。provider会在本 rank的profiler退出后被清理；provider启动失败、socket 未就绪或采集中退出时，本 rank停止。不修改节点系统时间，也不需要 sudo。

各节点之间必须能经选定的 UDP端口通信。端口由启动器从作业编号分配到40000--59999；每次作业还使用独立 UUID，不复用其他作业的校准服务。

## 输出与成功检查

新作业仍在独立结果目录下保存 `job_<ID>.out`、`reports/helix_<ID>_rank<N>.nsys-rep`；额外保存 `reports/vclock/provider_rank<N>.log` 和启动标记。日志中应出现每个 rank 的 `vClock requested`，表示已请求采集，最终应以报告中的 `VCLOCK` 对齐方式为准。

启动日志只说明已请求vClock采集。采集完成后，在 Nsight Systems **File → New multi-report view** 中一起加入本次作业的四份报告。在非参考报告的 Analysis Summary 中检查 **Report alignment method = VCLOCK**（部分版本称 `Report alignment source`）；参考报告可能没有此属性。仅分别打开四个独立标签页，不能据各自的零点判断同时发生。

vClock属于实验功能，实际精度取决于节点之间的网络质量；不能仅凭开关已开启就假定微秒级精度。保留原始报告及provider日志，以便进一步验证校准信息。

旧报告不能事后补入当时的vClock测量。开启此选项只影响新作业。分析导出时，可按官方方式使用 `nsys export --ts-normalize=true` 得到vClock域的时间戳；不要再对已归一化时间重复叠加UTC偏移。当前 `analyze_nvtx.py` 的跨rank入口按UTC元数据映射；新校准报告应先按上面的多报告视图确认对齐，后续绘图需使用实际vClock导出信息。

官方说明：<https://docs.nvidia.com/nsight-systems/UserGuide/#vclock-plugin>
