from __future__ import print_function

import argparse
import numpy as np
from transformers import BertTokenizer, BertForPreTraining, BertConfig
from transformers import AdamW
import torch.optim as optim
import torch
import torch.backends.cudnn as cudnn
import os
import helix_nvtx
import helix_capture
from compression import compressors
from datasets import load_dataset
import dopt_rsag as hvd
from torch.utils.data import Dataset, DataLoader
from transformers.utils import logging
import math
logging.set_verbosity_error()

# Pin each local MPI rank to its GPU before Horovod/NCCL initialization.
# This is required when a Slurm node exposes multiple GPUs to one job.
_local_rank_env = int(os.environ.get("OMPI_COMM_WORLD_LOCAL_RANK", os.environ.get("LOCAL_RANK", "0")))
if torch.cuda.is_available():
    torch.cuda.set_device(_local_rank_env)

hvd.init()

os.environ['HOROVOD_FUSION_THRESHOLD'] = '0'
os.environ['HOROVOD_CACHE_CAPACITY'] = '0'
os.environ['HOROVOD_CYCLE_TIME'] = '0'

# 全局变量
seed = 0 + hvd.rank()
np.random.seed(seed)
torch.manual_seed(seed)
step = 0


#import dopt_rsag_bo as hvd

import timeit
from profiling import benchmark
import time

# Benchmark settings
parser = argparse.ArgumentParser(description='PyTorch Synthetic Benchmark',
                                 formatter_class=argparse.ArgumentDefaultsHelpFormatter)
parser.add_argument('--fp16', action='store_true', default=False,
                    help='use fp16 compression during allreduce')

parser.add_argument('--model', type=str, default='bert',
                    help='model to benchmark')
parser.add_argument('--batch-size', type=int, default=8,
                    help='input batch size')
parser.add_argument('--sentence-len', type=int, default=128,
                    help='input sentence len')

parser.add_argument('--num-warmup-batches', type=int, default=10,
                    help='number of warm-up batches that don\'t count towards benchmark')
parser.add_argument('--num-batches-per-iter', type=int, default=10,
                    help='number of batches per benchmark iteration')
parser.add_argument('--num-iters', type=int, default=1000,
                    help='number of benchmark iterations')

parser.add_argument('--no-cuda', action='store_true', default=False,
                    help='disables CUDA training')

parser.add_argument('--use-adasum', action='store_true', default=False,
                    help='use adasum algorithm to do reduction')
parser.add_argument('--mgwfbp', action='store_true', default=False, help='Use MG-WFBP')
parser.add_argument('--asc', action='store_true', default=False, help='Use MG-WFBP')
parser.add_argument('--nstreams', type=int, default=1, help='Number of communication streams')
parser.add_argument('--threshold', type=int, default=536870912, help='Set threshold if mgwfbp is False')
parser.add_argument('--rdma', action='store_true', default=False, help='Use RDMA')
parser.add_argument('--compressor', type=str, default='none', choices=compressors.keys(), help='Specify the compressors if density < 1.0')
parser.add_argument('--density', type=float, default=1, help='Density for sparsification')
parser.add_argument('--exclude-parts', type=str, default='', help='choices: reducescatter, allgather')
parser.add_argument('--overlap-profile', action='store_true', default=False,
                    help='profile forward/backward compute and communication overlap')
parser.add_argument('--overlap-summary', action='store_true', default=False,
                    help='enable overlap summary statistics output')
parser.add_argument('--overlap-timeline', action='store_true', default=False,
                    help='enable detailed overlap timeline jsonl output')
parser.add_argument('--overlap-summary-mode', type=str, default='strict',
                    choices=['strict', 'light'],
                    help='summary measurement mode: strict uses extra synchronize, light avoids extra synchronize')
parser.add_argument('--overlap-timeline-mode', type=str, default='light',
                    choices=['light', 'strict'],
                    help='timeline measurement mode: light avoids extra synchronize, strict uses extra synchronize')
parser.add_argument('--overlap-log-every', type=int, default=10,
                    help='print overlap running average every N completed steps')
parser.add_argument('--overlap-warmup', type=int, default=0,
                    help='skip first N profiled steps when averaging')
parser.add_argument('--overlap-output', type=str, default='',
                    help='optional file path for per-step overlap records')
parser.add_argument('--overlap-timeline-output', type=str, default='',
                    help='optional file path for detailed overlap timeline jsonl records')
parser.add_argument('--overlap-console', type=int, default=1,
                    help='whether to print overlap summary to console: 1 or 0')
parser.add_argument('--loss-log-every', type=int, default=0,
                    help='print and record training loss every N steps; 0 disables loss.item() logging')
parser.add_argument('--convergence-output', type=str, default='',
                    help='optional rank-0 CSV path for step, elapsed time, loss, lr, and samples')
parser.add_argument('--comm-stats-output', type=str, default='',
                    help='optional rank-0 CSV path for per-step compressed communication volume')
parser.add_argument('--comm-stats-every', type=int, default=1,
                    help='record compressed communication stats every N compressed steps when output is enabled')
# 动态rank增加：
parser.add_argument('--compress-rank', type=int, default=16)
parser.add_argument('--compress-rank-overrides', type=str, default='',
                    help='comma-separated parameter-specific rank overrides, e.g. name=32,other=16')
parser.add_argument('--compress-warmup', type=int, default=5000)
parser.add_argument('--compress-refresh-k', type=int, default=0,
                    help='every K compressed steps run a two-AllReduce P/Q refresh; 0 disables')
parser.add_argument('--compress-min-numel', type=int, default=16384,
                    help='do not apply low-rank compression when tensor.numel() is below this threshold')
parser.add_argument('--rank-reset-on-change', action='store_true', default=False,
                    help='reset P/Q/residual memory when the dynamic rank changes')
parser.add_argument('--active-prefix-enabled', type=int, default=1, choices=[0, 1],
                    help='use active prefix communication buffers for the current rank: 1 enables, 0 uses max-rank buffers')
parser.add_argument('--embedding-policy', type=str, default='word',
                    choices=['off', 'word', 'broad'],
                    help='embedding compression policy: off skips all embeddings, word compresses word embedding/decoder, broad applies generic rules')
# rank_schedule 用字符串表示预设方案，不在命令行里写dict
parser.add_argument('--rank-schedule', type=str, default='update_norm_stable',
                    choices=['fixed', 'aggressive', 'gentle', 'cosine', 'warmup_decay', 'update_norm_stable'])
parser.add_argument('--stable-rank-levels', type=str, default='16,12,8',
                    help='comma-separated rank levels for stable dynamic-rank schedules, default derives rank,0.75rank,0.5rank')
parser.add_argument('--update-norm-stable-tol', type=float, default=0.05,
                    help='relative synchronized-update-norm EMA change threshold regarded as stable')
parser.add_argument('--update-norm-critical-tol', type=float, default=0.8,
                    help='raw synchronized-update-norm change threshold that resets stability')
parser.add_argument('--update-norm-patience', type=int, default=20,
                    help='number of stable synchronized update norm observations before dropping rank')
parser.add_argument('--update-norm-smoothing', type=float, default=0.8,
                    help='EMA smoothing for synchronized update norm in update_norm_stable schedule')
parser.add_argument('--update-norm-debug-every', type=int, default=101,
                    help='print update_norm_stable diagnostics every N steps on rank 0; 0 disables')
parser.add_argument('--local-rank', type=int, default=0)

# TODO 打印上面四个值；方便查看

helix_capture.add_arguments(parser)
args = parser.parse_args()
args.cuda = not args.no_cuda and torch.cuda.is_available()
nvtx_capture = helix_capture.Capture(args)
overlap_enabled = args.overlap_summary or args.overlap_timeline
overlap_needs_sync = (
    (args.overlap_summary and args.overlap_summary_mode == 'strict') or
    (args.overlap_timeline and args.overlap_timeline_mode == 'strict')
)
os.environ['HOROVOD_NUM_NCCL_STREAMS'] = str(args.nstreams)
os.environ['DEAR_OVERLAP_PROFILE'] = '1' if overlap_enabled else '0'
os.environ['DEAR_OVERLAP_SUMMARY'] = '1' if args.overlap_summary else '0'
os.environ['DEAR_OVERLAP_TIMELINE'] = '1' if args.overlap_timeline else '0'
os.environ['DEAR_OVERLAP_NEEDS_SYNC'] = '1' if overlap_needs_sync else '0'
os.environ['DEAR_OVERLAP_LOG_EVERY'] = str(args.overlap_log_every)
os.environ['DEAR_OVERLAP_WARMUP'] = str(args.overlap_warmup)
os.environ['DEAR_OVERLAP_OUTPUT'] = args.overlap_output
os.environ['DEAR_OVERLAP_TIMELINE_OUTPUT'] = args.overlap_timeline_output
os.environ['DEAR_OVERLAP_CONSOLE'] = str(args.overlap_console)
os.environ['DEAR_COMM_STATS_OUTPUT'] = args.comm_stats_output
os.environ['DEAR_COMM_STATS_EVERY'] = str(args.comm_stats_every)
if args.convergence_output and hvd.rank() == 0:
    convergence_dir = os.path.dirname(args.convergence_output)
    if convergence_dir:
        os.makedirs(convergence_dir, exist_ok=True)
    with open(args.convergence_output, 'w') as f:
        f.write('step,elapsed_time_s,loss,lr,samples_seen\n')

# rank动态变化预设方案映射
RANK_SCHEDULES = {
    'fixed':    None,
    'update_norm_stable': None,
    'aggressive': {
        0: args.compress_rank,
        args.compress_warmup + 250: max(1, round(args.compress_rank * 0.75)),
        args.compress_warmup + 450: max(1, args.compress_rank // 2),
    },
    'gentle': {
        0: args.compress_rank,
        args.compress_warmup + 5000: max(1, round(args.compress_rank * 0.75)),
        args.compress_warmup + 20000: max(1, args.compress_rank // 2),
    },
    # 自定义复杂机制：用函数表达任意逻辑
    'cosine':     lambda step: max(1, round(args.compress_rank * 0.5 * (1 + math.cos(math.pi * step / 10000)))),
    # step=0 → max rank，step=5000 → half rank，step=10000 → rank=1，余弦平滑衰减
    
    'warmup_decay': lambda step: (
        args.compress_rank if step < args.compress_warmup          # 热身阶段高rank
        else max(1, args.compress_rank - step // 3000)  # 之后线性衰减
    ),
}


print(
    "PID", os.getpid(),
    "OMPI_RANK", os.environ.get("OMPI_COMM_WORLD_RANK"),
    "LOCAL_RANK", os.environ.get("OMPI_COMM_WORLD_LOCAL_RANK"),
    "CUDA_VISIBLE_DEVICES", os.environ.get("CUDA_VISIBLE_DEVICES"),
    "current_device", torch.cuda.current_device() if torch.cuda.is_available() else None,
    flush=True
)

# 动态rank的config打印
print("===== Dynamic_rank Training Config =====")
print(f"compress_rank: {args.compress_rank}")
print(f"compress_warmup: {args.compress_warmup}")
print(f"compress_min_numel: {args.compress_min_numel}")
print(f"rank_schedule: {args.rank_schedule}")
if args.rank_schedule == 'update_norm_stable':
    print(f"stable_rank_levels: {args.stable_rank_levels or 'auto'}")
    print(f"update_norm_stable_tol: {args.update_norm_stable_tol}")
    print(f"update_norm_critical_tol: {args.update_norm_critical_tol}")
    print(f"update_norm_patience: {args.update_norm_patience}")
    print(f"update_norm_smoothing: {args.update_norm_smoothing}")
    print(f"update_norm_debug_every: {args.update_norm_debug_every}")
print(f"local_rank: {args.local_rank}")
print("========================================")

if args.cuda:
    # Horovod: pin GPU to local rank.
    #print('local rank: ', hvd.local_rank())
    # torch.cuda.set_device(hvd.rank()%4) # GPU全都是节点内时可以用，跨节点时不可用，会导致rank和GPU不对应的
    pass



cudnn.benchmark = True

DATAPATH='/datasets/shshi'
pretrained_path='%s/pretrained'%DATAPATH

#tokenizer = BertTokenizer.from_pretrained(pretrained_path)
# 新增数据代码
tokenizer = BertTokenizer.from_pretrained('./bert-base-uncased-local')
# 这是加载本地的 parquet 文件
dataset = load_dataset("parquet", data_files="./wikitext-local/train-00000-of-00001.parquet", split="train")
# dataset = load_dataset("ag_news", split="train[:1%]") 更小的数据集

texts = [x["text"] for x in dataset if len(x["text"].strip()) > 0]

import nltk
nltk.data.path.append('/data/home/sczd744/run/dear_pytorch-master/dear/wikitext-local/nltk_data')

try:
    nltk.data.find('tokenizers/punkt')
except LookupError:
    if hvd.rank() == 0:
        nltk.download('punkt')

from nltk.tokenize import sent_tokenize

# ===== 新增：构造 documents =====
documents = []
current_doc = []

for text in texts:
    if text.strip() == "":
        if len(current_doc) > 1:
            documents.append(current_doc)
        current_doc = []
    else:
        sentences = sent_tokenize(text)
        current_doc.extend(sentences)

# 最后一个文档
if len(current_doc) > 1:
    documents.append(current_doc)

# model = BertForPreTraining.from_pretrained(pretrained_path) # 原文的bert结构
# model = BertForPreTraining(config) 
# model = BertForPreTraining.from_pretrained('./bert-base-uncased-local') # 读取已经训练过的副本
config = BertConfig.from_pretrained('./bert-base-uncased-local')  # 只读结构，不加载权重
_training_graph_mode = os.environ.get('DEAR_TRAINING_GRAPH', 'off')
if _training_graph_mode not in ('off', 'eager', 'full'):
    raise ValueError('DEAR_TRAINING_GRAPH must be off, eager or full')
_attention_backend = os.environ.get('DEAR_ATTENTION_BACKEND', 'auto')
if _attention_backend not in ('auto', 'eager'):
    raise ValueError('DEAR_ATTENTION_BACKEND must be auto or eager')
_loss_log_after_step = os.environ.get('DEAR_LOSS_LOG_AFTER_STEP', '0') == '1'
if _training_graph_mode != 'off' or _attention_backend == 'eager':
    # HF's SDPA mask helper may call bool(torch.all(mask == 1)), which is a
    # CPU/GPU synchronization. Both experimental eager/full modes use eager
    # attention so their capture-safety and attention backend match.
    config._attn_implementation = 'eager'
model = BertForPreTraining(config)                                 # 权重随机初始化
if hvd.rank() == 0:
    print('[Execution controls] attention=%s loss_position=%s' %
          (model.config._attn_implementation,
           'after_step' if _loss_log_after_step or _training_graph_mode != 'off' else 'before_backward'), flush=True)
vocab_size = model.config.vocab_size

if args.cuda:
    model.cuda()

model.train()   # 保证训练行为正确
_embedding_backward = os.environ.get('DEAR_EMBEDDING_BACKWARD', 'auto')
if _embedding_backward not in ('auto', 'native', 'chunked'):
    raise ValueError('DEAR_EMBEDDING_BACKWARD must be auto, native or chunked')
if _embedding_backward == 'chunked' or (_embedding_backward == 'auto' and _training_graph_mode != 'off'):
    from graph_embedding import install as install_graph_embedding
    _embedding_count = install_graph_embedding(model)
    if hvd.rank() == 0:
        print('[Embedding backward] mode=chunked_native chunk=2048 modules=%d' % _embedding_count, flush=True)

# dataloader类
class BertPretrainingDataset(Dataset):
    def __init__(self, documents, tokenizer, max_len, dataset_size=10000):
        self.documents = documents
        self.tokenizer = tokenizer
        self.max_len = max_len
        self.dataset_size = dataset_size  # 虚拟长度，控制每个epoch的步数

    def __len__(self):
        return self.dataset_size

    def __getitem__(self, idx):
        # 原来 create_batch 里单条样本的逻辑，搬过来
        while True:
            doc = self.documents[np.random.randint(0, len(self.documents))]
            if len(doc) < 2:
                continue

            i = np.random.randint(0, len(doc) - 1)
            sent_a = doc[i]

            if np.random.rand() < 0.5:
                sent_b = doc[i + 1]
                label = 0
            else:
                if len(self.documents) > 1:
                    rand_idx = np.random.randint(0, len(self.documents) - 1)
                    if self.documents[rand_idx] is doc:
                        rand_idx = len(self.documents) - 1
                    rand_doc = self.documents[rand_idx]
                else:
                    rand_doc = doc
                sent_b = rand_doc[np.random.randint(0, len(rand_doc))]
                label = 1

            encoded = self.tokenizer(
                sent_a, sent_b,
                truncation=True,
                padding='max_length',
                max_length=self.max_len,
                return_tensors='pt',
                return_overflowing_tokens=False
            )

            input_ids = encoded['input_ids'][0]
            attention_mask = encoded['attention_mask'][0]
            token_type_ids = encoded['token_type_ids'][0]

            # MLM mask
            rand = torch.rand(input_ids.shape)
            mask_arr = (rand < 0.15) & (input_ids != self.tokenizer.pad_token_id)

            labels = input_ids.clone()
            labels[~mask_arr] = -100

            rand2 = torch.rand(input_ids.shape)
            mask_80 = mask_arr & (rand2 < 0.8)
            input_ids[mask_80] = self.tokenizer.mask_token_id

            mask_10 = mask_arr & (rand2 >= 0.8) & (rand2 < 0.9)
            random_tokens = torch.randint(0, self.tokenizer.vocab_size, input_ids.shape)
            input_ids[mask_10] = random_tokens[mask_10]

            return {
                'input_ids': input_ids,
                'attention_mask': attention_mask,
                'token_type_ids': token_type_ids,
                'next_sentence_label': torch.tensor(label, dtype=torch.long),
                'masked_lm_labels': labels
            }

max_len = args.sentence_len
batch_size = args.batch_size

# 新增：构建 Dataset 和 DataLoader
dataset_train = BertPretrainingDataset(documents, tokenizer, max_len, dataset_size=50000)

# 分布式训练需要 DistributedSampler 保证每个rank数据不重叠
from torch.utils.data.distributed import DistributedSampler
sampler = DistributedSampler(
    dataset_train,
    num_replicas=hvd.size(),
    rank=hvd.rank(),
    shuffle=True
)

train_loader = DataLoader(
    dataset_train,
    batch_size=batch_size,
    sampler=sampler,
    num_workers=2,        # 后台预加载线程数
    persistent_workers=True,  # 数据迭代器耗尽后保留 worker，复用到下一趟
    pin_memory=False,     # CUDA Graph 排错对照：关闭后台锁页线程，保持 global 捕获模式
    drop_last=True        # 丢弃最后不足一个batch的数据
)

# 构造一个可以循环取数据的迭代器
data_iter = iter(train_loader)


""" 
# 数据生成老版本，会产生nan的问题
input_ids = (torch.rand(batch_size, max_len) * 2000).long()
attention_masks = torch.rand(batch_size, max_len).long()
token_type_ids = torch.rand(batch_size, max_len).long()
position_ids = (torch.rand(batch_size, max_len) * 10).long()
next_sentence_label = torch.rand(batch_size, 1).long()
masked_lm_labels = torch.rand(batch_size, max_len).long()

input_ids = torch.randint(0, vocab_size, (batch_size, max_len))
attention_masks = torch.ones(batch_size, max_len).long()
token_type_ids = torch.zeros(batch_size, max_len).long()
position_ids = torch.arange(max_len).unsqueeze(0).expand(batch_size, -1).long()
next_sentence_label = torch.randint(0, 2, (batch_size,))
masked_lm_labels = torch.randint(0, vocab_size, (batch_size, max_len))  # 改成合法词表 id
"""

""" 随机配置batch数据，不如dataloader
def create_batch(documents, tokenizer, batch_size, max_len):
    input_ids_list = []
    attention_masks_list = []
    token_type_ids_list = []
    masked_lm_labels_list = []
    next_sentence_labels_list = []

    while len(input_ids_list) < batch_size:
        # ===== 新的 NSP 采样 =====
        # 随机选一个文档
        doc = documents[np.random.randint(0, len(documents))]

        # 保证文档长度足够，不够就跳过，继续采
        if len(doc) < 2:
            continue

        idx = np.random.randint(0, len(doc) - 1)
        sent_a = doc[idx]

        if np.random.rand() < 0.5:
            # 正样本（下一句）
            sent_b = doc[idx + 1]
            label = 0
        else:
            # 负样本（随机句）
            if len(documents) > 1:
                rand_idx = np.random.randint(0, len(documents) - 1)
                if documents[rand_idx] is doc:
                    rand_idx = len(documents) - 1
                rand_doc = documents[rand_idx]
            else:
                rand_doc = doc  # fallback（不会影响运行）
                
            sent_b = rand_doc[np.random.randint(0, len(rand_doc))]
            label = 1

        encoded = tokenizer(
            sent_a,
            sent_b,
            truncation=True,
            padding='max_length',
            max_length=max_len,
            return_tensors='pt',
            return_overflowing_tokens=False  # 加这一行
        )

        input_ids = encoded['input_ids'][0]
        attention_mask = encoded['attention_mask'][0]
        token_type_ids = encoded['token_type_ids'][0]

        # ===== MLM mask =====
        rand = torch.rand(input_ids.shape)
    
        mask_arr = (rand < 0.15)
        # 不mask padding
        mask_arr = mask_arr & (input_ids != tokenizer.pad_token_id)

        labels = input_ids.clone()
        labels[~mask_arr] = -100

        # 80% → MASK
        rand2 = torch.rand(input_ids.shape)
        mask_80 = mask_arr & (rand2 < 0.8)
        input_ids[mask_80] = tokenizer.mask_token_id

        # 10% → random token
        mask_10 = mask_arr & (rand2 >= 0.8) & (rand2 < 0.9)
        random_tokens = torch.randint(
            0,
            tokenizer.vocab_size,
            input_ids.shape,
            device=input_ids.device
        )
        input_ids[mask_10] = random_tokens[mask_10]

# 剩下10%保持不变

        input_ids_list.append(input_ids)
        attention_masks_list.append(attention_mask)
        token_type_ids_list.append(token_type_ids)
        masked_lm_labels_list.append(labels)
        next_sentence_labels_list.append(label)

    return (
        torch.stack(input_ids_list),
        torch.stack(attention_masks_list),
        torch.stack(token_type_ids_list),
        torch.tensor(next_sentence_labels_list, dtype=torch.long),
        torch.stack(masked_lm_labels_list)
    )
"""
        
class BertPretrainingCriterion(torch.nn.Module):
    def __init__(self, vocab_size):
        super(BertPretrainingCriterion, self).__init__()
        self.loss_fn = torch.nn.CrossEntropyLoss(ignore_index=-100)
        self.vocab_size = vocab_size

    def forward(self, prediction_scores, seq_relationship_score, masked_lm_labels, next_sentence_labels):
        # print(type(prediction_scores),type(masked_lm_labels)) # Debug
        masked_lm_loss = self.loss_fn(prediction_scores.view(-1, self.vocab_size), masked_lm_labels.view(-1))
        next_sentence_loss = self.loss_fn(seq_relationship_score.view(-1, 2), next_sentence_labels.view(-1))
        total_loss = masked_lm_loss + next_sentence_loss
        return total_loss
criterion = BertPretrainingCriterion(model.config.vocab_size)

seq_layernames, layerwise_times = None, None



optimizer = torch.optim.AdamW(model.parameters(),
        lr = 5e-5, # args.learning_rate - default is 5e-5, our notebook had 2e-5
        eps = 1e-6 # args.adam_epsilon  - default is 1e-8.
        )
# optimizer = optim.SGD(model.parameters(), lr=5e-6, momentum=0.9, weight_decay=0.01)

# optimizer = AdamW(model.parameters(), lr=5e-5) 
#使用SGD优化器（学习率2e-5）

#compression = hvd.Compression.fp16 if args.fp16_allreduce else hvd.Compression.none
# Horovod: wrap optimizer with DistributedOptimizer.
#optimizer = hvd.DistributedOptimizer(optimizer,
#                                     named_parameters=model.named_parameters(),
#                                     compression=compression,
#                                     op=hvd.Average)
if hvd.size() > 1:
    optimizer = hvd.DistributedOptimizer(optimizer, model=model, compression=compressors[args.compressor]
                                         (device=torch.device('cuda', args.local_rank),
    rank=args.compress_rank,
    rank_schedule=RANK_SCHEDULES[args.rank_schedule],
    rank_overrides=args.compress_rank_overrides,
    warmup_steps=args.compress_warmup,
    min_compression_numel=args.compress_min_numel,
    update_norm_stable_rank=args.rank_schedule == 'update_norm_stable',
    stable_rank_levels=args.stable_rank_levels,
    update_norm_stable_tol=args.update_norm_stable_tol,
    update_norm_critical_tol=args.update_norm_critical_tol,
    update_norm_patience=args.update_norm_patience,
    update_norm_smoothing=args.update_norm_smoothing,
    update_norm_debug_every=args.update_norm_debug_every,
    rank_reset_on_change=args.rank_reset_on_change,
    embedding_policy=args.embedding_policy,),

    is_sparse=args.density<1, density=args.density, seq_layernames=seq_layernames, layerwise_times=layerwise_times, norm_clip=1, threshold=args.threshold, writer=None, gradient_path='./', fp16=args.fp16, mgwfbp=args.mgwfbp, rdma=args.rdma, exclude_parts=args.exclude_parts, refresh_k=args.compress_refresh_k, active_prefix_enabled=bool(args.active_prefix_enabled))
    
    # Horovod: broadcast parameters & optimizer state.
    hvd.broadcast_parameters(model.state_dict(), root_rank=0)

    #hvd.broadcast_optimizer_state(optimizer, root_rank=0)
# 如果分布式（Horovod size > 1），则用Horovod的DistributedOptimizer包装：
# 支持梯度压缩、稀疏化（密度<1时使用指定压缩器）、阈值、MG-WFBP等高级功能。广播模型参数和优化器状态以同步多GPU。


# 清零梯度、前向传播计算预测分数和序列关系分数、计算损失、反向传播、优化步骤、CUDA同步。

""" 原本benchmark_step开头：用create_batch配置batch的代码。
def benchmark_step():
    global step
    # --------构造数据集----------
    batch = create_batch(documents, tokenizer, batch_size, max_len)

    if args.cuda:
        batch = tuple(item.cuda() for item in batch)

    input_ids, attention_masks, token_type_ids, next_sentence_label, masked_lm_labels = batch
"""


"""压缩引入了梯度噪声，等效于给每一步加了一个随机扰动，学习率越大这个扰动的影响越大。
PowerSGD 类方法的经验做法是压缩开始时把 lr 降到原来的 0.3-0.5 倍，再用 cosine decay 继续衰减。"""
BASE_LR = 5e-5 #  与optimizer定义时保持一致
WARMUP_STEPS = args.compress_warmup   # 和压缩的 warmup 对齐
"""
# 压缩步骤时降低一次学习率lr
def _adjust_lr(step):
    if step != WARMUP_STEPS:          # 只在切换点触发一次
        return
    new_lr = BASE_LR * 0.5
    for group in optimizer.param_groups:
        group['lr'] = new_lr
    if hvd.rank() == 0:
        print(f"[LR] step={step}, compression activated, lr: {BASE_LR:.2e} -> {new_lr:.2e}")
"""

"""
# cosine decay
def _adjust_lr(step):
    if step < WARMUP_STEPS:
        return
    # 压缩阶段：从 0.5*BASE_LR 开始做 cosine decay
    compress_step = step - WARMUP_STEPS
    total_compress_steps = args.num_iters * args.num_batches_per_iter - WARMUP_STEPS
    cosine_decay = 0.5 * (1 + math.cos(math.pi * compress_step / total_compress_steps))
    new_lr = BASE_LR * 0.5 * cosine_decay
    for group in optimizer.param_groups:
        group['lr'] = new_lr
"""
def _adjust_lr(step):
    # 暂时停用压缩阶段的 lr / optimizer state 调整，先单独观察压缩算法本身。
    return


def _training_graph_loss(batch):
    with helix_nvtx.range('forward'):
        result = model(input_ids=batch['input_ids'], token_type_ids=batch['token_type_ids'],
                       attention_mask=batch['attention_mask'])
    with helix_nvtx.range('loss'):
        return criterion(result.prediction_logits, result.seq_relationship_logits,
                         batch['masked_lm_labels'], batch['next_sentence_label'])


training_graph = None
if _training_graph_mode != 'off':
    from training_graph import TrainingGraphs
    training_graph = TrainingGraphs(optimizer, model, _training_graph_loss,
        hvd.reduce_scatter_comm, hvd.all_gather_comm, hvd.size(), hvd.rank(),
        mode=_training_graph_mode,
        warmup_steps=int(os.environ.get('DEAR_TRAINING_GRAPH_WARMUP', '4')))
    if hvd.rank() == 0:
        print('[Training graph] mode=%s attention=eager' % _training_graph_mode, flush=True)

run_start_time = time.perf_counter()


def _current_lr():
    if len(optimizer.param_groups) == 0:
        return 0.0
    return float(optimizer.param_groups[0].get('lr', 0.0))


def _record_convergence(step, loss_value):
    if hvd.rank() != 0:
        return
    elapsed_time_s = time.perf_counter() - run_start_time
    samples_seen = int((step + 1) * args.batch_size * hvd.size())
    lr = _current_lr()
    print(
        "CONVERGENCE step=%d elapsed_time_s=%.6f loss=%.6f lr=%.8g samples_seen=%d"
        % (step, elapsed_time_s, loss_value, lr, samples_seen),
        flush=True,
    )
    if args.convergence_output:
        with open(args.convergence_output, 'a') as f:
            f.write(
                '%d,%.9f,%.9f,%.12g,%d\n'
                % (step, elapsed_time_s, loss_value, lr, samples_seen)
            )

        
            
@nvtx_capture.annotate_step
def benchmark_step():
    global step, data_iter

    # 从 DataLoader 取一个 batch，耗尽时重新循环
    try:
        with helix_nvtx.range('data_next'):
            batch = next(data_iter)
    except StopIteration:
        sampler.set_epoch(step)   # 每轮重新shuffle
        data_iter = iter(train_loader)
        with helix_nvtx.range('data_next'):
            batch = next(data_iter)

    if args.cuda:
        with helix_nvtx.range('batch_h2d'):
            batch = {k: v.cuda() for k, v in batch.items()}

    input_ids         = batch['input_ids']
    attention_masks   = batch['attention_mask']
    token_type_ids    = batch['token_type_ids']
    next_sentence_label = batch['next_sentence_label']
    masked_lm_labels  = batch['masked_lm_labels']

    # 压缩切换后降低学习率并做cosine衰减，缓解压缩噪声带来的优化震荡
    if args.compressor != 'none':
        _adjust_lr(step)

    if training_graph is not None and training_graph.ready():
        if step != optimizer._num_steps:
            raise RuntimeError('Benchmark and optimizer training steps diverged')
        loss = training_graph.run(batch)
        if args.loss_log_every > 0 and step % args.loss_log_every == 0:
            _record_convergence(step, float(loss.detach().item()))
        step += 1
        return

    if overlap_enabled and hasattr(optimizer, 'profile_step_begin'):
        optimizer.profile_step_begin()
    optimizer.zero_grad()

    # 测试NaN的来源 SHAN with torch.autograd.detect_anomaly():
    if overlap_needs_sync and args.cuda:
        torch.cuda.synchronize()
    if overlap_enabled and hasattr(optimizer, 'profile_forward_start'):
        optimizer.profile_forward_start()
    with helix_nvtx.range('forward', step=step):
        outputs = model(input_ids=input_ids, token_type_ids=token_type_ids, attention_mask=attention_masks)
    prediction_scores = outputs.prediction_logits
    seq_relationship_score = outputs.seq_relationship_logits
    with helix_nvtx.range('loss', step=step):
        loss = criterion(prediction_scores, seq_relationship_score, masked_lm_labels, next_sentence_label)
    if overlap_needs_sync and args.cuda:
        torch.cuda.synchronize()
    if overlap_enabled and hasattr(optimizer, 'profile_forward_done'):
        optimizer.profile_forward_done()

    if not _loss_log_after_step and args.loss_log_every > 0 and step % args.loss_log_every == 0:
        loss_value = float(loss.detach().item())
        _record_convergence(step, loss_value)

    if overlap_enabled and hasattr(optimizer, 'profile_backward_start'):
        optimizer.profile_backward_start()
    if overlap_needs_sync and args.cuda:
        torch.cuda.synchronize()
    with helix_nvtx.range('backward', step=step):
        loss.backward()
    if overlap_needs_sync and args.cuda:
        torch.cuda.synchronize()
    if overlap_enabled and hasattr(optimizer, 'profile_backward_done'):
        optimizer.profile_backward_done()
    
    with helix_nvtx.range('step_submit', step=step):
        optimizer.step()

    if _loss_log_after_step and args.loss_log_every > 0 and step % args.loss_log_every == 0:
        _record_convergence(step, float(loss.detach().item()))

    """ # 这里可以打印一轮训练中：forward、backward、optimizer_step、total等时间
    timings = {
        "zero_grad": t1 - t0,
        "forward": t2 - t1,
        "backward": t3 - t2,
        "optimizer_step": t4 - t3,
        "total": t4 - t0,
    }
    print("\n=== Benchmark_time Results ===")
    for key, value in timings.items():
        print(f"{key:20s}: {value*1000:.2f} ms")
    print("=" * 25)
    """

    
    step += 1

benchmark_step()



def log(s, nl=True):
    if hvd.rank() != 0:
        return
    print(s, end='\n' if nl else '')

# 运行warmup batches（默认10次），不计入基准。
log('Running warmup...')
timeit.timeit(benchmark_step, number=args.num_warmup_batches)

log('BERT Large Pretraining, Sentence len: %d' % max_len)
log('Running benchmark...')
img_secs = []
iter_times = []
# 运行基准迭代（默认5次，每迭代默认10 batches），使用timeit测量时间，计算每GPU的句子/秒吞吐量。
for x in range(args.num_iters):
    total_time = timeit.timeit(benchmark_step, number=args.num_batches_per_iter)
    sen_sec = args.batch_size * args.num_batches_per_iter / total_time
    log('Iter #%d: %.1f sentences/sec per GPU' % (x, sen_sec))
    img_secs.append(sen_sec)
    iter_times.append(total_time / args.num_batches_per_iter)

nvtx_capture.finish()

# Results 输出每个迭代的吞吐量、平均迭代时间（带置信区间）、单GPU和总多GPU的句子/秒性能。
img_sec_mean = np.mean(img_secs)
img_sec_conf = 1.96 * np.std(img_secs)
log('Iteraction time: %.3f +-%.3f' % (np.mean(iter_times), 1.96*np.std(iter_times)))
log('Sen/sec per %s: %.1f +-%.1f' % ('GPU', img_sec_mean, img_sec_conf))
log('Total sen/sec on %d %s(s): %.1f +-%.1f' %
    (hvd.size(), 'GPU', hvd.size() * img_sec_mean, hvd.size() * img_sec_conf))

if overlap_enabled and hasattr(optimizer, 'profile_summary'):
    overlap_summary = optimizer.profile_summary()
    if hvd.rank() == 0 and args.overlap_console and overlap_summary.get('num_steps', 0) > 0:
        log(
            'Overlap summary: steps=%d, '
            'forward_total=%.6f s, backward_total=%.6f s, rs_tail=%.6f s, '
            'ag_wait=%.6f s, update=%.6f s'
            % (
                overlap_summary['num_steps'],
                overlap_summary['forward_total_s'],
                overlap_summary['backward_total_s'],
                overlap_summary['rs_tail_wait_s'],
                overlap_summary['ag_wait_s'],
                overlap_summary['update_s'],
            )
        )
