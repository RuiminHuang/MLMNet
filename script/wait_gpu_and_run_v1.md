v1 版本：不指定具体哪几块卡，只指定**需要几张卡**（`-c`）和**每张卡至少要有多少空闲显存**（`-m`，单位 MiB）。脚本轮询所有显卡，当"数量够、每张的剩余显存也够"时自动选卡（优先选空闲显存最多的），然后启动训练；否则一直等待。

命令里的 `--gpu_ids` 必须写成占位符 `{GPUS}`，启动时脚本会把它替换成实际选中的物理卡号（例如 `2,3`），同时也会设置 `CUDA_VISIBLE_DEVICES`。各命令分别手动执行，均在仓库根目录运行。

```shell
mkdir -p logs/wait_run
setsid script/wait_gpu_and_run_v1.sh -c 2 -m 17000 -- \
  /home/hrm/anaconda3/envs/Deep-MIST/bin/python -m torch.distributed.run \
  --nproc_per_node=2 \
  --master_port=29612 \
  train.py \
  --config configs/train_MLMNet_MIST.yaml \
  --gpu_ids {GPUS} \
  --DataParallel False \
  > logs/wait_run/train_MLMNet_MIST_$(date +%Y%m%d_%H%M%S).log 2>&1 < /dev/null &
```

```shell
mkdir -p logs/wait_run
setsid script/wait_gpu_and_run_v1.sh -c 2 -m 17000 -- \
  /home/hrm/anaconda3/envs/Deep-MIST/bin/python -m torch.distributed.run \
  --nproc_per_node=2 \
  --master_port=29613 \
  train.py \
  --config configs/train_MLMNet_NUDTMIRSDT.yaml \
  --gpu_ids {GPUS} \
  --DataParallel False \
  > logs/wait_run/train_MLMNet_NUDTMIRSDT_$(date +%Y%m%d_%H%M%S).log 2>&1 < /dev/null &
```

说明：

- `-c 2 -m 17000` 表示：任意 2 张卡、每张各自空闲 ≥ 17000 MiB 时启动。
- `-c` 的数量必须和 `--nproc_per_node` 一致（几张卡就几个进程）；增减显卡时同时改这两处，`--gpu_ids {GPUS}` 保持不变。
- `--gpu_ids` 写 `{GPUS}`，不要写具体卡号。train.py 会用这个参数设置 `CUDA_VISIBLE_DEVICES`，脚本替换成选中的物理卡号后二者正好一致。
- 选中的卡在训练期间被文件锁占住，锁和 wait_gpu_and_run.sh（v0 指定卡版本）共用同一套，两个版本的任务可以混挂：v1 会自动避开 v0 任务占用/排队中的卡，反之亦然。
- 同时挂多条 v1 命令时，各任务通过锁互相避让、不会选中同一批卡；可用的卡不够就继续等，谁先凑齐条件谁先跑。
- 等卡与选卡过程写在各自的 `logs/wait_run/train_*.log` 里，`tail -f` 查看；日志文件名的时间戳是挂起等待的时间，不是训练实际开始的时间。
- 取消排队中的任务：`pgrep -af wait_gpu_and_run` 找到对应 PID 后 `kill <PID>`（`pkill -f wait_gpu_and_run` 会把所有等待任务全部清掉）。
- 可选参数：`-i` 轮询间隔秒数（默认 30），`-n` 连续满足次数（默认 2，防止别人的任务在间隙短暂释放显存造成误判）。
- 增加或者减少显卡时，记得同时更改：-c、--nproc_per_node
