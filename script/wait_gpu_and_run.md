两条命令分别手动执行，均在仓库根目录运行。脚本内置文件锁排队：同一张卡上同时只有一个任务在等待/训练，所以第二条命令随时可以执行——若第一个任务还在等卡或训练中，第二个会自动排在它结束之后，不会同时启动挤爆显存。

```shell
mkdir -p logs/wait_run
setsid script/wait_gpu_and_run.sh -g 0,1 -m 17000 -- \
  /home/hrm/anaconda3/envs/Deep-MIST/bin/python -m torch.distributed.run \
  --nproc_per_node=2 \
  --master_port=29612 \
  train.py \
  --config configs/train_MLMNet_MIST.yaml \
  --gpu_ids 0,1 \
  --DataParallel False \
  > logs/wait_run/train_MLMNet_MIST_$(date +%Y%m%d_%H%M%S).log 2>&1 < /dev/null &
```

```shell
mkdir -p logs/wait_run
setsid script/wait_gpu_and_run.sh -g 0,1 -m 17000 -- \
  /home/hrm/anaconda3/envs/Deep-MIST/bin/python -m torch.distributed.run \
  --nproc_per_node=2 \
  --master_port=29613 \
  train.py \
  --config configs/train_MLMNet_NUDTMIRSDT.yaml \
  --gpu_ids 0,1 \
  --DataParallel False \
  > logs/wait_run/train_MLMNet_NUDTMIRSDT_$(date +%Y%m%d_%H%M%S).log 2>&1 < /dev/null &
```

说明：

- `-m 16000` 表示 GPU 0 和 1 每张卡各自空闲 ≥ 16000 MiB 才启动。
- 排队和等卡的进度都写在各自的 `logs/wait_run/train_*.log` 里，用 `tail -f` 查看。
- 日志文件名的时间戳是执行命令（挂起等待）的时间，不是训练实际开始的时间。
- 取消还在排队/等卡的任务：`pkill -f wait_gpu_and_run.sh`；训练已启动后按正常方式 kill 训练进程。
- 增加或者减少显卡时，记得同时更改：-g、--nproc_per_node、--gpu_ids
