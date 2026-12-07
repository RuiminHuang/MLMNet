#!/usr/bin/env bash
# 等待指定 GPU 的空闲显存达到阈值后，自动运行给定命令。
#
# 用法:
#   ./wait_gpu_and_run.sh -g <gpu_ids> -m <最小空闲显存MiB> [-i 轮询间隔秒] [-n 连续满足次数] -- <命令...>
#
# 示例（等 GPU 0,1 各空出 20GB 后启动训练）:
#   ./wait_gpu_and_run.sh -g 0,1 -m 20000 -- python train.py ...
set -euo pipefail

GPU_IDS=""
MIN_FREE=""
INTERVAL=30   # 轮询间隔（秒）
STABLE=2      # 需要连续满足阈值的次数，防止别人的任务在间隙短暂释放显存造成误判

usage() {
  grep '^# ' "$0" | sed 's/^# //'
  exit 1
}

while getopts "g:m:i:n:h" opt; do
  case "$opt" in
    g) GPU_IDS="$OPTARG" ;;
    m) MIN_FREE="$OPTARG" ;;
    i) INTERVAL="$OPTARG" ;;
    n) STABLE="$OPTARG" ;;
    *) usage ;;
  esac
done
shift $((OPTIND - 1))

[[ -z "$GPU_IDS" || -z "$MIN_FREE" || $# -eq 0 ]] && usage

# 文件锁排队：同一张卡同时只允许一个 wait_gpu_and_run 任务（等待中或训练中均算占用）。
# 锁的文件描述符会被训练进程继承，训练结束才释放，后来的任务自动排在其后。
if command -v flock >/dev/null 2>&1; then
  LOCK_DIR="${TMPDIR:-/tmp}/wait_gpu_and_run_$(id -un).locks"
  mkdir -p "$LOCK_DIR"
  mapfile -t lock_ids < <(tr ',' '\n' <<< "$GPU_IDS" | sort -n)
  for id in "${lock_ids[@]}"; do
    exec {lock_fd}>>"$LOCK_DIR/gpu_${id}.lock"
    if ! flock -n "$lock_fd"; then
      echo "[$(date '+%F %T')] GPU ${id} 已有排队/运行中的任务，排在其后等待..."
      flock "$lock_fd"
      echo "[$(date '+%F %T')] GPU ${id} 前面的任务已结束，轮到本任务"
    fi
  done
else
  echo "[$(date '+%F %T')] 警告: 未找到 flock，跳过排队锁（多个任务盯同一批卡时可能同时启动）"
fi

echo "[$(date '+%F %T')] 等待 GPU $GPU_IDS 空闲显存 >= ${MIN_FREE} MiB（每 ${INTERVAL}s 检查，需连续满足 ${STABLE} 次）"

count=0
expected=$(awk -F',' '{print NF}' <<< "$GPU_IDS")
while true; do
  mapfile -t free < <(nvidia-smi -i "$GPU_IDS" --query-gpu=memory.free --format=csv,noheader,nounits)
  if (( ${#free[@]} != expected )); then
    echo "[$(date '+%F %T')] nvidia-smi 查询异常（期望 ${expected} 行，实际 ${#free[@]} 行），重试..."
    count=0
    sleep "$INTERVAL"
    continue
  fi
  ok=1
  for f in "${free[@]}"; do
    f="${f//[[:space:]]/}"
    if ! [[ "$f" =~ ^[0-9]+$ ]] || (( f < MIN_FREE )); then
      ok=0
    fi
  done
  if (( ok )); then
    count=$((count + 1))
    echo "[$(date '+%F %T')] 满足条件 (${free[*]} MiB) ${count}/${STABLE}"
    (( count >= STABLE )) && break
  else
    (( count > 0 )) && echo "[$(date '+%F %T')] 条件中断，重新计数"
    count=0
    echo "[$(date '+%F %T')] 空闲: ${free[*]} MiB，继续等待..."
  fi
  sleep "$INTERVAL"
done

echo "[$(date '+%F %T')] 显存就绪，启动: $*"
exec "$@"
