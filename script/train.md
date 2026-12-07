```shell
/home/hrm/anaconda3/envs/Deep-MIST/bin/python -m torch.distributed.run \
  --nproc_per_node=2 train.py \
  --config configs/train_MLMNet_MIST.yaml \
  --gpu_ids 0,1 \
  --DataParallel False
```


```shell
/home/hrm/anaconda3/envs/Deep-MIST/bin/python -m torch.distributed.run \
  --nproc_per_node=2 train.py \
  --config configs/train_MLMNet_NUDTMIRSDT.yaml \
  --gpu_ids 2,3 \
  --DataParallel False
```

---

```shell
mkdir -p logs/nohup && nohup /home/hrm/anaconda3/envs/Deep-MIST/bin/python -m torch.distributed.run \
  --nproc_per_node=2 train.py \
  --config configs/train_MLMNet_MIST.yaml \
  --gpu_ids 0,1 \
  --DataParallel False \
  > logs/nohup/train_MLMNet_MIST_$(date +%Y%m%d_%H%M%S).log 2>&1 &
```


```shell
mkdir -p logs/nohup && nohup /home/hrm/anaconda3/envs/Deep-MIST/bin/python -m torch.distributed.run \
  --nproc_per_node=2 train.py \
  --config configs/train_MLMNet_NUDTMIRSDT.yaml \
  --gpu_ids 2,3 \
  --DataParallel False \
  > logs/nohup/train_MLMNet_NUDTMIRSDT_$(date +%Y%m%d_%H%M%S).log 2>&1 &
```


---


```shell
mkdir -p logs/run
setsid /home/hrm/anaconda3/envs/Deep-MIST/bin/python -m torch.distributed.run \
  --nproc_per_node=2 train.py \
  --config configs/train_MLMNet_MIST.yaml \
  --gpu_ids 0,1 \
  --DataParallel False \
  > logs/run/train_MLMNet_MIST_$(date +%Y%m%d_%H%M%S).log 2>&1 < /dev/null &
```


```shell
mkdir -p logs/run
setsid /home/hrm/anaconda3/envs/Deep-MIST/bin/python -m torch.distributed.run \
  --nproc_per_node=2 \
  --master_port=29611 \
  train.py \
  --config configs/train_MLMNet_NUDTMIRSDT.yaml \
  --gpu_ids 2,3 \
  --DataParallel False \
  > logs/run/train_MLMNet_NUDTMIRSDT_$(date +%Y%m%d_%H%M%S).log 2>&1 < /dev/null &
```

