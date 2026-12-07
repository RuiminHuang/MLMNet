"""训练入口：构建 Trainer 并执行 训练/验证/保存 主循环。

单卡启动：
    python train.py --config configs/train_MLMNet_NUDTMIRSDT.yaml
DDP 多卡启动（完整命令见 script/train.md）：
    python -m torch.distributed.run --nproc_per_node=2 train.py \\
        --config ... --DataParallel False

模块内容：CLI 解析（parse_args）、DDP 初始化辅助（setup_distributed 等）
与核心的 Trainer 类；数据/模型/损失/指标分别来自 datasets、models、
losses、metrics 包，通用辅助函数在 utils.runtime。
"""
import argparse
import os
import time

import torch
import torch.distributed as dist
import torch.nn as nn
import yaml
from torch.nn.parallel import DistributedDataParallel
from torch.utils.data.distributed import DistributedSampler
from tqdm import tqdm

from datasets import DataLoaderX, SequenceChunkBatchSampler, build_dataset
from losses import build_loss
from metrics import PdFaMetric, ROCMetric, mIoUMetric, nIoUMetric, summarize_metrics
from models import build_model, run_model
from utils import (
    DummyLogger,
    DummyTensorboardLogger,
    get_current_lr,
    get_loss_dict,
    get_meta_value,
    get_model_core,
    get_sequence_name,
    init_env,
    log_test_info,
    log_train_info,
    log_train_iter_info,
    make_dir,
    ordered_yaml,
    parse_bool,
    reset_loss_dict,
    reset_model_memory,
    save_pred_visualization,
    set_bn_momentum,
    set_logger,
    set_lr_scheduler,
    set_optimizer,
    set_seed,
    unpack_batch,
    update_lr,
)


def parse_args() -> argparse.Namespace:
    """解析命令行参数（config 路径、随机种子、设备与多卡选项）。"""
    parser = argparse.ArgumentParser(description='Implement of Multi-Frame')
    # parser.add_argument('--config', type=str,
    #                     default='./configs/train_MLMNet_MIST.yaml',
    #                     help='path to config file')
    parser.add_argument('--config', type=str,
                        default='./configs/train_MLMNet_NUDTMIRSDT.yaml',
                        help='path to config file')
    parser.add_argument('--seed', type=int, default=0, help='random seed')
    parser.add_argument('--device', type=str, default='cuda', help='device (use cuda or cpu)')
    parser.add_argument('--DataParallel', default=True, help='use DataParallel or not')
    parser.add_argument('--gpu_ids', type=str, default='0,1', help='the ids of gpus')
    parser.add_argument('--local_rank', type=int, default=None, help='local rank for legacy distributed launch')

    return parser.parse_args()


def setup_distributed(args: argparse.Namespace) -> None:
    """从环境变量读取 DDP 进程信息并初始化进程组（原地写入 args）。

    torch.distributed.run 启动时会注入 WORLD_SIZE/RANK/LOCAL_RANK；
    单进程直接运行时 WORLD_SIZE 缺省为 1，即非分布式模式。

    Args:
        args: parse_args 的结果；本函数为其补充 distributed/rank/
            world_size/local_rank 四个属性。

    Raises:
        RuntimeError: 分布式模式下无可用 CUDA 设备。
    """
    world_size = int(os.environ.get('WORLD_SIZE', '1'))
    rank = int(os.environ.get('RANK', '0'))
    env_local_rank = os.environ.get('LOCAL_RANK')
    # 优先用环境变量；兼容旧式 --local_rank 传参的启动方式
    local_rank = int(env_local_rank) if env_local_rank is not None else (args.local_rank or 0)

    args.distributed = world_size > 1
    args.rank = rank
    args.world_size = world_size
    args.local_rank = local_rank

    if args.distributed:
        if args.device == 'cpu' or not torch.cuda.is_available():
            raise RuntimeError('DDP training requires CUDA devices.')
        torch.cuda.set_device(local_rank)
        dist.init_process_group(backend='nccl', init_method='env://')


def cleanup_distributed() -> None:
    """销毁 DDP 进程组（未初始化时静默跳过），训练结束时调用。"""
    if dist.is_available() and dist.is_initialized():
        dist.destroy_process_group()


def is_main_process() -> bool:
    """当前进程是否为主进程（rank 0；非分布式模式恒为 True）。"""
    return not (dist.is_available() and dist.is_initialized()) or dist.get_rank() == 0


def distributed_barrier() -> None:
    """跨进程同步屏障（非分布式模式为空操作）。"""
    if dist.is_available() and dist.is_initialized():
        dist.barrier()


GRAD_CLIP_MAX_NORM = 1.0  # 梯度裁剪的最大范数
VAL_ROC_BINS = 10  # 训练期验证使用的 ROC 分箱数（独立测试见 test.py）


class Trainer(object):
    """训练器：负责构建训练全流程组件并执行 训练/验证/保存 循环。

    初始化顺序（logger → 数据 → 设备 → 模型 → 优化器 → 损失 → 恢复）
    与随机数消耗顺序一致，勿随意调整。
    """

    def __init__(self, args: argparse.Namespace):
        """按固定顺序构建训练全流程组件（顺序说明见类 docstring）。

        Args:
            args: parse_args 的解析结果（须已经过 setup_distributed 补充
                distributed/rank 等属性）。
        """
        # 读取 YAML 配置（保持键序，见 utils.yaml_configs.ordered_yaml）
        with open(args.config, mode='r') as f:
            self.cfg = yaml.load(f, Loader=ordered_yaml()[0])

        self._setup_distributed_attrs(args)
        self._setup_logger()
        self._build_dataloaders(args)
        self._setup_device(args)
        self._build_model(args)
        self._build_optimizer_and_scheduler()
        self._build_losses_and_metrics()
        self._maybe_resume()
        self._setup_train_settings()

    def _setup_distributed_attrs(self, args: argparse.Namespace) -> None:
        """记录 DDP 相关属性（单机单卡时全部为默认值）。"""
        self.distributed = getattr(args, 'distributed', False)
        self.rank = getattr(args, 'rank', 0)
        self.local_rank = getattr(args, 'local_rank', 0)
        self.world_size = getattr(args, 'world_size', 1)
        self.is_main_process = self.rank == 0

    def _setup_logger(self) -> None:
        """主进程创建真实日志器并广播实验目录；其余进程使用空日志器。"""
        if self.is_main_process:
            self.logger, self.tb_logger = set_logger(self.cfg)
            exp_root = self.cfg['train']['exp_root']
        else:
            self.logger, self.tb_logger = DummyLogger(), DummyTensorboardLogger()
            exp_root = None

        if self.distributed:
            # exp_root 含时间戳，必须由 rank0 统一生成后广播，否则各进程目录不一致
            exp_root_list = [exp_root]
            dist.broadcast_object_list(exp_root_list, src=0)
            self.cfg['train']['exp_root'] = exp_root_list[0]

    def _build_dataloaders(self, args: argparse.Namespace) -> None:
        """构建训练/验证 DataLoader。

        sequence batching 模式下按序列成块采样（配合长时序记忆库），
        否则按常规方式随机打乱（DDP 时使用 DistributedSampler）。
        """
        self.train_dataset, self.val_dataset, self.val_hard_dataset = build_dataset(self.cfg['dataset'], mode='train')
        self.sequence_batching_cfg = self.cfg['train'].get('sequence_batching', {})
        self.use_sequence_batching = bool(self.sequence_batching_cfg.get('enabled', False))
        self.sequence_chunk_length = int(self.sequence_batching_cfg.get('chunk_length', 1))
        if self.use_sequence_batching:
            train_batch_sampler = SequenceChunkBatchSampler(
                self.train_dataset,
                streams_per_batch=self.cfg['train']['batch_size'],
                chunk_length=self.sequence_chunk_length,
                temporal_stride=int(self.sequence_batching_cfg.get('temporal_stride', 1)),
                coverage_mode=bool(self.sequence_batching_cfg.get('coverage_mode', False)),
                num_groups_per_epoch=self.sequence_batching_cfg.get('num_groups_per_epoch'),
                seed=self.sequence_batching_cfg.get('seed', args.seed),
                drop_last=self.sequence_batching_cfg.get('drop_last', True),
                rank=self.rank,
                world_size=self.world_size
            )
            self.train_loader = DataLoaderX(self.train_dataset, batch_sampler=train_batch_sampler,
                                            num_workers=self.cfg['train']['num_workers'], pin_memory=True)
        else:
            if self.distributed:
                train_sampler = DistributedSampler(
                    self.train_dataset,
                    num_replicas=self.world_size,
                    rank=self.rank,
                    shuffle=True,
                    drop_last=True
                )
                self.train_loader = DataLoaderX(self.train_dataset, batch_size=self.cfg['train']['batch_size'],
                                                sampler=train_sampler, num_workers=self.cfg['train']['num_workers'],
                                                pin_memory=True, drop_last=True)
            else:
                self.train_loader = DataLoaderX(self.train_dataset, batch_size=self.cfg['train']['batch_size'],
                                                shuffle=True, num_workers=self.cfg['train']['num_workers'],
                                                pin_memory=True, drop_last=True)
        self.val_loader = DataLoaderX(self.val_dataset, batch_size=1,
                                      num_workers=self.cfg['train']['num_workers'], pin_memory=True)
        self.val_hard_loader = DataLoaderX(self.val_hard_dataset, batch_size=1,
                                           num_workers=self.cfg['train']['num_workers'], pin_memory=True)

    def _setup_device(self, args: argparse.Namespace) -> None:
        """确定训练设备：DDP 用本 rank 对应的卡，否则按 args.device。"""
        if self.distributed:
            self.device = torch.device('cuda', self.local_rank)
        else:
            self.device = torch.device(args.device if torch.cuda.is_available() else 'cpu')

    def _build_model(self, args: argparse.Namespace) -> None:
        """构建模型并按运行模式包裹 DDP/DataParallel。

        注意：sequence batching 依赖模型内的有状态记忆库，DataParallel
        会在多卡间复制模型导致记忆不一致，因此强制禁用。
        """
        self.model, self.model_name = build_model(self.cfg['model']['network'])
        self.use_data_parallel = parse_bool(args.DataParallel)
        if self.distributed and self.use_data_parallel:
            self.logger.warning('DDP is enabled; DataParallel is disabled.')
            self.use_data_parallel = False
        if self.use_sequence_batching and self.use_data_parallel:
            self.logger.warning('sequence_batching uses stateful memory; DataParallel is disabled. Use DDP for multi-GPU.')
            self.use_data_parallel = False
        self.model = self.model.to(self.device)

        # BN momentum 调整须在 SyncBN 转换前：convert_sync_batchnorm 会
        # 复制原 BN 层的 momentum 等属性
        bn_momentum = self.cfg['train'].get('bn_momentum')
        if bn_momentum is not None:
            set_bn_momentum(self.model, float(bn_momentum))
            self.logger.info(f'BatchNorm momentum is set to {float(bn_momentum)}.')
        if self.cfg['train'].get('sync_batchnorm', False):
            if self.distributed:
                self.model = nn.SyncBatchNorm.convert_sync_batchnorm(self.model)
                self.logger.info('SyncBatchNorm is enabled for DDP training.')
            else:
                self.logger.warning('sync_batchnorm requires DDP; ignored in non-distributed mode.')

        if self.distributed:
            self.model = DistributedDataParallel(
                self.model,
                device_ids=[self.local_rank],
                output_device=self.local_rank,
                find_unused_parameters=True
            )
        elif self.use_data_parallel:
            self.model = nn.DataParallel(self.model)

    def _build_optimizer_and_scheduler(self) -> None:
        """构建优化器与学习率调度器，并换算总迭代数。"""
        # 优化器
        optim_params = self.model.parameters()
        self.optimizer, self.init_lr = set_optimizer(optim_params, self.cfg['model']['optimizer'])

        # 学习率调度器（依赖 train_loader 长度换算总迭代数，须在其后构建）
        self.total_epochs = self.cfg['train']['total_epochs']
        self.iters_per_epoch = len(self.train_loader)
        self.total_iters = self.total_epochs * self.iters_per_epoch
        self.lr_scheduler, self.step_interval, self.warmup_iters = \
            set_lr_scheduler(self.optimizer, self.total_epochs, self.total_iters, self.cfg['model']['lr_scheduler'])

    def _build_losses_and_metrics(self) -> None:
        """构建损失函数（含统计字典）与验证指标。"""
        self.loss_fn, self.loss_weight, self.train_loss, self.train_iter_loss, self.test_loss = \
            build_loss(self.cfg['model']['loss'])

        self.mIoU_metric = mIoUMetric()
        self.nIoU_metric = nIoUMetric()
        self.PdFa_metric = PdFaMetric()
        self.bins = VAL_ROC_BINS
        self.ROC_metric = ROCMetric(bins=self.bins)

    def _maybe_resume(self) -> None:
        """若配置了 resume，恢复模型/优化器/调度器状态与训练进度。"""
        self.cur_iter = 0
        self.cur_epoch = 1
        if self.cfg['train'].get('resume'):
            checkpoint = torch.load(self.cfg['train']['resume'], map_location='cpu')
            # checkpoint 保存的是未包裹模型的权重（见 save_model），直接加载进核心模型
            get_model_core(self.model).load_state_dict(checkpoint['model'])
            self.optimizer.load_state_dict(checkpoint['optimizer'])
            self.lr_scheduler.load_state_dict(checkpoint['lr_scheduler'])
            self.cur_epoch = checkpoint['epoch'] + 1
            self.cur_iter = checkpoint['epoch'] * self.iters_per_epoch
            self.logger.info(f"resume training from epoch: {checkpoint['epoch']}")

    def _setup_train_settings(self) -> None:
        """读取训练节奏配置（日志/保存/验证间隔）并创建输出目录。"""
        self.log_interval = self.cfg['train']['log_interval']
        self.save_interval = self.cfg['train']['save_interval']
        self.val_interval = self.cfg['train']['val_interval']
        self.val_start_epoch = self.cfg['train'].get('val_start_epoch', 30)
        self.val_max_batches = self.cfg['train'].get('val_max_batches')
        self.pred_vis_dir = os.path.join(self.cfg['train']['exp_root'], 'pred_vis')
        self.checkpoint_dir = os.path.join(self.cfg['train']['exp_root'], 'checkpoints')
        if self.is_main_process:
            make_dir(self.pred_vis_dir)
            make_dir(self.checkpoint_dir)
        self.validation_history = []

    def _forward_train(self, frames: torch.Tensor, seq_ids, frame_ids):
        """训练阶段前向。

        sequence batching 时直接调用模型以携带 seq_ids/frame_ids 并写入
        记忆库；否则走通用的 run_model 入口。

        Returns:
            模型预测（deep_supervision 时为各级预测列表，否则为单个张量）。
        """
        if self.use_sequence_batching:
            preds = self.model(
                frames,
                seq_ids=seq_ids,
                frame_ids=frame_ids,
                update_memory=True
            )
        else:
            preds = run_model(self.model, self.model_name, frames)
        return preds

    def _forward_eval(self, frames: torch.Tensor):
        """验证阶段前向：绕过 DataParallel 包装直接使用核心模型。"""
        model_core = get_model_core(self.model)
        return model_core(frames)

    def _accumulate_losses(self, preds, mask: torch.Tensor, loss_dicts: tuple) -> torch.Tensor:
        """计算全部损失、累积到统计字典并返回总损失。

        训练与验证共用：训练传 (train_loss, train_iter_loss)，
        验证传 (test_loss,)。

        Args:
            preds: 预测列表（深监督时含多个预测头）。
            loss_dicts: 要累积的统计字典元组。

        Returns:
            本 batch 的总损失（各损失加权求和）。
        """
        total_loss = 0.
        for loss_type, criterion in self.loss_fn.items():
            for i, pred in enumerate(preds):
                loss = criterion(pred, mask) * self.loss_weight[loss_type][i]
                for loss_dict in loss_dicts:
                    loss_dict[loss_type + '_' + str(i)] += loss.detach().clone()
                total_loss += loss
        return total_loss


    def _reset_metrics(self) -> None:
        """重置各项指标的累积状态（每轮评测开始时调用）。"""
        self.mIoU_metric.reset()
        self.nIoU_metric.reset()
        self.PdFa_metric.reset()
        self.ROC_metric.reset()

    def _update_metrics(self, pred: torch.Tensor, mask: torch.Tensor) -> None:
        """用一个 batch 的预测/标签更新全部指标。"""
        self.mIoU_metric.update(pred, mask)
        self.nIoU_metric.update(pred, mask)
        self.PdFa_metric.update(pred, mask)
        self.ROC_metric.update(pred, mask)

    def _record_validation_history(self, epoch: int, summary: dict) -> None:
        """把本次验证的标量指标记入历史（供训练结束后的汇总表格）。"""
        self.validation_history.append({
            'epoch': epoch,
            'mIoU': summary['mIoU'],
            'nIoU': summary['nIoU'],
            'PD': summary['PD'],
            'FA': summary['FA'],
            'tp_rate': summary['tp_rate_05'],
            'fp_rate': summary['fp_rate_05'],
            'AUC': summary['AUC'],
            'precision': summary['precision_05'],
            'recall': summary['recall_05'],
            'f_score': summary['f_score_05'],
        })

    def _train_one_iter(self, data, iter_idx: int) -> None:
        """执行单次迭代的优化：取数 -> 前向 -> 损失 -> 反向 -> 步进。

        Args:
            data: DataLoader 产出的一个 batch。
            iter_idx: epoch 内迭代索引（从 0 起，chunk 边界判断需要）。
        """
        frames, mask, _, _, _, meta = unpack_batch(data)
        frames, mask = frames.to(self.device), mask.to(self.device)
        seq_ids = get_meta_value(meta, 'seq_id')
        frame_ids = get_meta_value(meta, 'frame_id')

        # 每个 chunk 开始时清空记忆库：chunk 之间序列会切换，跨 chunk 的
        # 记忆属于其他序列，不能带入
        if self.use_sequence_batching and iter_idx % self.sequence_chunk_length == 0:
            reset_model_memory(self.model)

        preds = self._forward_train(frames, seq_ids, frame_ids)

        if not isinstance(preds, (list, tuple)):
            preds = [preds]

        total_loss = self._accumulate_losses(preds, mask, (self.train_loss, self.train_iter_loss))

        self.optimizer.zero_grad()
        total_loss.backward()
        torch.nn.utils.clip_grad_norm_(self.model.parameters(), max_norm=GRAD_CLIP_MAX_NORM)
        self.optimizer.step()

    def training(self, epoch: int) -> None:
        """执行一个 epoch 的训练。"""
        self.model.train()
        if self.use_sequence_batching and hasattr(self.train_loader.batch_sampler, 'set_epoch'):
            self.train_loader.batch_sampler.set_epoch(epoch)
        elif hasattr(self.train_loader.sampler, 'set_epoch'):
            self.train_loader.sampler.set_epoch(epoch)

        self.logger.info(f"[{self.cfg['train']['exp_name']}][epoch:{epoch}][trainset]\n")

        epoch_start_time = time.time()
        interval_start_time = epoch_start_time

        for iter_idx, data in enumerate(self.train_loader):

            # cur_iter 为跨 epoch 的全局迭代计数（从 1 起），
            # 供调度器步进与 warm-up 判断；iter_idx 为 epoch 内索引（从 0 起）
            self.cur_iter += 1

            # 更新学习率（warm-up 期间覆盖调度器 lr，见 utils.update_lr）
            update_lr(self.optimizer, self.init_lr, self.lr_scheduler, self.step_interval, self.warmup_iters,
                      self.cur_iter, iter_idx)

            self._train_one_iter(data, iter_idx)

            # 每 log_interval 次迭代输出一次区间日志（区间平均损失与耗时）
            if (iter_idx + 1) % self.log_interval == 0:
                iter_time = time.time() - interval_start_time
                log_train_iter_info(epoch, iter_idx + 1, self.iters_per_epoch, get_current_lr(self.optimizer),
                                    self.log_interval, iter_time, get_loss_dict(self.train_iter_loss),
                                    self.logger)
                interval_start_time = time.time()

        reset_loss_dict(self.train_iter_loss)

        # 输出整个 epoch 的训练日志
        epoch_time = time.time() - epoch_start_time
        # DDP 下这里只记录 rank0 本地的损失统计；梯度本身已由 DDP 跨卡同步
        log_train_info(epoch, get_current_lr(self.optimizer), epoch_time, get_loss_dict(self.train_loss),
                       self.logger, self.tb_logger)


    def validation(self, epoch: int, split: str = 'all') -> None:
        """在验证集上评测一次。

        Args:
            split: 'all'（全部序列，含损失统计与最后一个 epoch 的可视化）
                或 'hard'（困难子集，仅指标）。

        注意：验证按序列顺序逐帧推理，序列切换时清空记忆库。
        """
        self.model.eval()

        self.logger.info(f"[{self.cfg['train']['exp_name']}][epoch:{epoch}][testset]\n")

        self._reset_metrics()

        if split == 'all':
            val_loader = self.val_loader
        elif split == 'hard':
            val_loader = self.val_hard_loader
        else:
            raise ValueError(f"Invalid split '{split}'. It must be 'all' or 'hard'.")

        reset_model_memory(self.model)
        last_seq = None
        num_eval_iters = 0
        
        with torch.no_grad():
            for iter_idx, data in enumerate(tqdm(val_loader)):
                if self.val_max_batches is not None and iter_idx >= self.val_max_batches:
                    break
                frames, mask, h, w, name, _ = unpack_batch(data)
                cur_seq = get_sequence_name(name)
                if last_seq is not None and cur_seq != last_seq:
                    reset_model_memory(self.model)
                last_seq = cur_seq

                frames, mask = frames.to(self.device), mask.to(self.device)

                preds = self._forward_eval(frames)

                if not isinstance(preds, (list, tuple)):
                    preds = [preds]

                if split == 'all':
                    self._accumulate_losses(preds, mask, (self.test_loss,))


                pred = preds[0]  # 注意：深监督时多个预测头的顺序，取 0 还是 -1 须与模型输出约定一致
                # 裁掉 padding，恢复原始图像尺寸
                pred = pred[:, :, :h, :w]
                mask = mask[:, :, :h, :w]

                self._update_metrics(pred, mask)

                # 保存预测掩码可视化（仅最后一个 epoch）
                if split == 'all' and epoch == self.total_epochs:
                    save_pred_visualization(pred, name, self.pred_vis_dir)
                num_eval_iters += 1


        # 汇总各项指标
        summary = summarize_metrics(self.mIoU_metric, self.nIoU_metric,
                                    self.PdFa_metric, self.ROC_metric, self.bins)


        # 记入验证历史（供训练结束后的汇总表格）
        if split == 'all':
            self._record_validation_history(epoch, summary)

        # 输出本次验证日志（'hard' 子集不统计损失）
        test_loss = get_loss_dict(self.test_loss) if split == 'all' else None
        log_test_info(epoch, test_loss, summary['mIoU'], summary['nIoU'], summary['PD'], summary['FA'],
                      summary['tp_rate_05'], summary['fp_rate_05'], summary['AUC'], summary['precision_05'],
                      summary['recall_05'], summary['f_score_05'], self.logger, self.tb_logger, split)



    def save_model(self, epoch: int) -> None:
        """保存完整训练状态（模型/优化器/调度器/epoch/配置）。"""
        # 保存未包裹模型的权重：键不带 DDP/DataParallel 的 'module.' 前缀，
        # test.py 与 resume 均直接加载，无需任何键名转换
        checkpoint = {
            'model': get_model_core(self.model).state_dict(),
            'optimizer': self.optimizer.state_dict(),
            'lr_scheduler': self.lr_scheduler.state_dict(),
            'epoch': epoch,
            'config': self.cfg
        }
        checkpoint_path = os.path.join(self.checkpoint_dir, f'model_epoch_{epoch}.pth')
        torch.save(checkpoint, checkpoint_path)
        self.logger.info(f'Successfully saved the checkpoint in {checkpoint_path}.\n')


    def log_final_validation_summary(self) -> None:
        """训练结束后以表格形式输出各 epoch 的验证指标汇总。"""
        header = f"{'Epoch':<12} | {'mIoU':<12} | {'nIoU':<12} | {'PD':<12} | {'FA':<12} | {'AUC':<12} | {'F-Score':<12}"
        table_width = len(header)

        self.logger.info('=' * table_width)
        self.logger.info(f'FINAL VALIDATION RESULTS SUMMARY')
        self.logger.info('=' * table_width)
        
        self.logger.info(header)
        self.logger.info('-' * table_width)

        for results in self.validation_history:
            log_line = (
                f"{results['epoch']:<12} | "
                f"{results['mIoU']:<12.5f} | "
                f"{results['nIoU']:<12.5f} | "
                f"{results['PD']:<12.5f} | "
                f"{results['FA']:<12.5e} | "
                f"{results['AUC']:<12.5f} | "
                f"{results['f_score']:<12.5f}"
            )
            self.logger.info(log_line)

        self.logger.info('=' * table_width)



if __name__ == '__main__':

    args = parse_args()

    init_env(args.gpu_ids)
    setup_distributed(args)

    # 各 rank 使用不同种子（seed + rank），避免多卡数据增强完全相同
    set_seed(args.seed + getattr(args, 'rank', 0))

    trainer = Trainer(args)

    # cur_epoch 从 1 起；resume 时由 checkpoint 决定起点
    for epoch in range(trainer.cur_epoch, trainer.total_epochs + 1):
        # 训练一个 epoch
        trainer.training(epoch)
        # barrier：保存/验证仅主进程执行，其余 rank 在此等待对齐
        distributed_barrier()
        # 每 save_interval 个 epoch 保存一次 checkpoint
        if trainer.is_main_process and epoch % trainer.save_interval == 0:
            trainer.save_model(epoch)
        # val：从 val_start_epoch 起每 val_interval 个 epoch 验证一次
        if trainer.is_main_process and epoch >= trainer.val_start_epoch and epoch % trainer.val_interval == 0:
            trainer.validation(epoch, split='all')
            # trainer.validation(epoch, split='hard')
        distributed_barrier()

    if trainer.is_main_process:
        trainer.log_final_validation_summary()

    cleanup_distributed()
