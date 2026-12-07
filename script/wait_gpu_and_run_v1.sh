#!/usr/bin/env bash
# 等待"任意 COUNT 张"显卡各自空闲显存达到阈值后，自动选卡并运行命令（不指定具体哪几张卡）。
# 选中的卡号会:
#   1) 替换命令参数中的占位符 {GPUS}（例如 --gpu_ids {GPUS} 会变成 --gpu_ids 2,3）
#   2) 同时写入环境变量 CUDA_VISIBLE_DEVICES
#
# 用法:
#   ./wait_gpu_and_run_v1.sh -c <显卡数量> -m <每卡最小空闲显存MiB> [-i 轮询间隔秒] [-n 连续满足次数] -- <命令...>
#
# 示例（等任意 2 张卡各空出 16GB 后启动训练）:
#   ./wait_gpu_and_run_v1.sh -c 2 -m 16000 -- python -m torch.distributed.run \
#       --nproc_per_node=2 train.py --gpu_ids {GPUS} ...
set -euo pipefail

COUNT=""
MIN_FREE=""
INTERVAL=30   # 轮询间隔（秒）
STABLE=2      # 需要连续满足阈值的次数（含选卡那次），防止别人的任务短暂释放显存造成误判

usage() {
  grep '^# ' "$0" | sed 's/^# //'
  exit 1
}

while getopts "c:m:i:n:h" opt; do
  case "$opt" in
    c) COUNT="$OPTARG" ;;
    m) MIN_FREE="$OPTARG" ;;
    i) INTERVAL="$OPTARG" ;;
    n) STABLE="$OPTARG" ;;
    *) usage ;;
  esac
done
shift $((OPTIND - 1))

[[ -z "$COUNT" || -z "$MIN_FREE" || $# -eq 0 ]] && usage
[[ "$COUNT" =~ ^[0-9]+$ && "$MIN_FREE" =~ ^[0-9]+$ ]] || usage

TOTAL=$(nvidia-smi --list-gpus | wc -l)
if (( COUNT < 1 || COUNT > TOTAL )); then
  echo "错误: 本机共 ${TOTAL} 张卡，-c ${COUNT} 不合法" >&2
  exit 1
fi

HAVE_FLOCK=1
if ! command -v flock >/dev/null 2>&1; then
  HAVE_FLOCK=0
  echo "[$(date '+%F %T')] 警告: 未找到 flock，跳过排队锁（多个任务同时等卡时可能选中同一批卡）"
fi
# 与 wait_gpu_and_run.sh 共用同一套锁，两个脚本挂的任务互相排队、互不抢卡
LOCK_DIR="${TMPDIR:-/tmp}/wait_gpu_and_run_$(id -un).locks"
mkdir -p "$LOCK_DIR"

lock_fds=()
release_locks() {
  local fd
  for fd in "${lock_fds[@]}"; do
    exec {fd}>&-
  done
  lock_fds=()
}

echo "[$(date '+%F %T')] 等待任意 ${COUNT} 张 GPU 各自空闲显存 >= ${MIN_FREE} MiB（每 ${INTERVAL}s 检查，需连续满足 ${STABLE} 次）"

while true; do
  # 1) 找出显存达标的卡，按空闲显存从大到小排序（同显存时卡号小的优先）
  mapfile -t rows < <(nvidia-smi --query-gpu=index,memory.free --format=csv,noheader,nounits | tr -d ' ')
  eligible=()
  for row in "${rows[@]}"; do
    idx="${row%%,*}"
    freev="${row##*,}"
    [[ "$idx" =~ ^[0-9]+$ && "$freev" =~ ^[0-9]+$ ]] || continue
    (( freev >= MIN_FREE )) && eligible+=("$freev $idx")
  done
  if (( ${#eligible[@]} < COUNT )); then
    echo "[$(date '+%F %T')] 显存达标的卡 ${#eligible[@]}/${COUNT} 张，继续等待..."
    sleep "$INTERVAL"
    continue
  fi

  # 2) 优先选空闲显存最多的卡，逐张非阻塞加锁，锁不到（已被其他排队任务占用）就换下一张
  mapfile -t sorted < <(printf '%s\n' "${eligible[@]}" | sort -k1,1nr -k2,2n)
  chosen=()
  for e in "${sorted[@]}"; do
    idx="${e##* }"
    if (( HAVE_FLOCK )); then
      exec {fd}>>"$LOCK_DIR/gpu_${idx}.lock"
      if flock -n "$fd"; then
        lock_fds+=("$fd")
        chosen+=("$idx")
      else
        exec {fd}>&-
      fi
    else
      chosen+=("$idx")
    fi
    (( ${#chosen[@]} == COUNT )) && break
  done
  if (( ${#chosen[@]} < COUNT )); then
    echo "[$(date '+%F %T')] 显存达标 ${#eligible[@]} 张，但未被其他排队任务占用的只有 ${#chosen[@]}/${COUNT} 张，继续等待..."
    release_locks
    sleep "$INTERVAL"
    continue
  fi

  mapfile -t chosen < <(printf '%s\n' "${chosen[@]}" | sort -n)
  ids_csv=$(IFS=,; echo "${chosen[*]}")

  # 3) 持锁复核稳定性（锁已挡住自己挂的其他任务，复核是防其他用户的进程在间隙抢占）
  count=1
  ok=1
  echo "[$(date '+%F %T')] 已锁定 GPU ${ids_csv}，复核 ${count}/${STABLE}"
  while (( count < STABLE )); do
    sleep "$INTERVAL"
    mapfile -t free < <(nvidia-smi -i "$ids_csv" --query-gpu=memory.free --format=csv,noheader,nounits)
    (( ${#free[@]} != COUNT )) && ok=0
    for f in "${free[@]}"; do
      f="${f//[[:space:]]/}"
      if ! [[ "$f" =~ ^[0-9]+$ ]] || (( f < MIN_FREE )); then
        ok=0
      fi
    done
    (( ok )) || break
    count=$((count + 1))
    echo "[$(date '+%F %T')] 复核通过 (${free[*]} MiB) ${count}/${STABLE}"
  done
  if (( ! ok )); then
    echo "[$(date '+%F %T')] 复核未通过（显存被其他进程占走），释放 GPU ${ids_csv} 重新等待..."
    release_locks
    sleep "$INTERVAL"
    continue
  fi

  # 4) 选中的卡号替换占位符 {GPUS}，并写入 CUDA_VISIBLE_DEVICES
  export CUDA_DEVICE_ORDER=PCI_BUS_ID   # 保证 CUDA 的卡号顺序与 nvidia-smi 一致
  export CUDA_VISIBLE_DEVICES="$ids_csv"
  cmd=()
  replaced=0
  for a in "$@"; do
    [[ "$a" == *'{GPUS}'* ]] && replaced=1
    cmd+=("${a//'{GPUS}'/$ids_csv}")
  done
  (( replaced )) || echo "[$(date '+%F %T')] 提示: 命令中没有 {GPUS} 占位符，选卡结果仅通过 CUDA_VISIBLE_DEVICES 传递"
  echo "[$(date '+%F %T')] 显存就绪，选用 GPU ${ids_csv}，启动: ${cmd[*]}"
  exec "${cmd[@]}"
done
