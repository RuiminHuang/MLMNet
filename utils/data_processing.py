"""图像读取与数据增强工具。

职责：提供数据集（datasets/MISTDataset.py）在 __getitem__ 中使用的
PIL 图像读取函数与多帧一致的随机数据增强。

主要函数：
- rgb_loader / binary_loader: 读取帧图像 / 二值 mask；
- random_flip / random_crop / random_rotation: 几何增强，
  对多帧列表与 mask 施加同一变换以保持时空对齐；
- color_enhance: 仅作用于帧的颜色扰动（mask 不受影响）；
- random_pepper: 仅作用于 mask 的椒盐噪声（模拟标注噪声）。

注意：所有随机数来自全局 random/np.random，训练可复现性依赖
utils.envs.set_seed 统一设种。
"""
import random
from typing import List, Tuple

import numpy as np
from PIL import Image, ImageEnhance


def rgb_loader(path: str) -> Image.Image:
    """读取图像并转为 RGB 三通道 PIL Image。

    Args:
        path: 图像文件路径。

    Returns:
        PIL.Image，模式 'RGB'。
    """
    with open(path, 'rb') as f:
        img = Image.open(f)
        return img.convert('RGB')


def binary_loader(path: str) -> Image.Image:
    """读取 mask 并转为二值 PIL Image。

    Args:
        path: mask 文件路径。

    Returns:
        PIL.Image，模式 '1'（每像素 1 bit，0/255 二值），
        后续 ToTensor 会把其映射为 {0., 1.}。
    """
    with open(path, 'rb') as f:
        img = Image.open(f)
        return img.convert('1')  # 备选：'L' 灰度模式（当前用 '1' 二值模式）


def random_flip(frames: List[Image.Image], mask: Image.Image) -> Tuple[List[Image.Image], Image.Image]:
    """以 1/2 概率对全部帧与 mask 同步做左右翻转。

    Args:
        frames: PIL Image 列表（同一样本的多帧，须施加同一变换）。
        mask: 当前帧的 PIL mask。

    Returns:
        (frames, mask)，可能已翻转。
    """
    # 以 1/2 概率左右翻转
    flip_flag = random.randint(0, 1)
    if flip_flag == 1:
        for i in range(len(frames)):
            frames[i] = frames[i].transpose(Image.FLIP_LEFT_RIGHT)
        mask = mask.transpose(Image.FLIP_LEFT_RIGHT)

    # 上下翻转分支被有意关闭（保留代码备日后开启）：
    # 红外小目标场景中天地背景上下不对称，上下翻转会引入不真实样本
    # flip_flag2 = random.randint(0, 1)
    # if flip_flag2 == 1:
    #     for i in range(len(imgs)):
    #         imgs[i] = imgs[i].transpose(Image.FLIP_TOP_BOTTOM)
    #     label = label.transpose(Image.FLIP_TOP_BOTTOM)
    return frames, mask


def random_crop(frames: List[Image.Image], mask: Image.Image) -> Tuple[List[Image.Image], Image.Image]:
    """对全部帧与 mask 同步做居中随机裁剪（每边最多收缩 border 像素）。

    裁剪窗口尺寸在 [原尺寸-border, 原尺寸) 内随机，窗口始终居中，
    因此目标不会被裁到画面外太多；裁剪后由数据集的 Resize 恢复尺寸。

    Args:
        frames: PIL Image 列表。
        mask: 当前帧的 PIL mask。

    Returns:
        (frames, mask)，均已裁剪为同一区域。
    """
    border = 30
    image_width = frames[0].size[0]
    image_height = frames[0].size[1]
    crop_win_width = np.random.randint(image_width - border, image_width)
    crop_win_height = np.random.randint(image_height - border, image_height)
    # '>> 1' 即整除 2：左上角取 (全宽-窗宽)/2，右下角取 (全宽+窗宽)/2，保证窗口居中
    random_region = (
        (image_width - crop_win_width) >> 1, (image_height - crop_win_height) >> 1, (image_width + crop_win_width) >> 1,
        (image_height + crop_win_height) >> 1)
    for i in range(len(frames)):
        frames[i] = frames[i].crop(random_region)
    return frames, mask.crop(random_region)


def random_rotation(frames: List[Image.Image], mask: Image.Image) -> Tuple[List[Image.Image], Image.Image]:
    """以 0.2 概率对全部帧与 mask 同步旋转随机角度（[-15, 15) 度）。

    帧与 mask 使用同一 BICUBIC 插值；注意 BICUBIC 会让 mask 出现
    非二值边缘，由数据集后续的 NEAREST Resize + ToTensor 处理。

    Args:
        frames: PIL Image 列表。
        mask: 当前帧的 PIL mask。

    Returns:
        (frames, mask)，可能已旋转。
    """
    resample_mode = Image.BICUBIC
    if random.random() > 0.8:
        random_angle = np.random.randint(-15, 15)
        for i in range(len(frames)):
            frames[i] = frames[i].rotate(random_angle, resample_mode)
        mask = mask.rotate(random_angle, resample_mode)
    return frames, mask


def color_enhance(frames: List[Image.Image]) -> List[Image.Image]:
    """对每帧独立做亮度/对比度/色彩/锐度随机扰动（不动 mask）。

    各项扰动系数范围：亮度/对比度 [0.5, 1.5]、色彩 [0, 2.0]、
    锐度 [0, 3.0]；系数 1.0 表示不变。每帧独立采样，
    可模拟帧间光照波动。

    Args:
        frames: PIL Image 列表（原地修改并返回）。

    Returns:
        扰动后的 frames 列表。
    """
    for i in range(len(frames)):
        bright_intensity = random.randint(5, 15) / 10.0
        frames[i] = ImageEnhance.Brightness(frames[i]).enhance(bright_intensity)
        contrast_intensity = random.randint(5, 15) / 10.0
        frames[i] = ImageEnhance.Contrast(frames[i]).enhance(contrast_intensity)
        color_intensity = random.randint(0, 20) / 10.0
        frames[i] = ImageEnhance.Color(frames[i]).enhance(color_intensity)
        sharp_intensity = random.randint(0, 30) / 10.0
        frames[i] = ImageEnhance.Sharpness(frames[i]).enhance(sharp_intensity)
    return frames


def random_pepper(mask: Image.Image) -> Image.Image:
    """对 mask 施加椒盐噪声（模拟标注噪声，仅作用于标签不动图像）。

    噪声像素数为总像素的 0.15%；每个噪声点以各 1/2 概率置 False/True
    （即随机擦除或添加正类像素）。

    Args:
        mask: PIL mask（模式 '1'）。

    Returns:
        PIL.Image，模式 '1' 的加噪 mask。
    """
    mask = np.array(mask).astype(np.bool_)
    num_noise_pixels = int(0.0015 * mask.shape[0] * mask.shape[1])

    for _ in range(num_noise_pixels):
        noise_row = random.randint(0, mask.shape[0] - 1)
        noise_col = random.randint(0, mask.shape[1] - 1)

        if random.randint(0, 1) == 0:
            mask[noise_row, noise_col] = False
        else:
            mask[noise_row, noise_col] = True
    return Image.fromarray(mask.astype(np.bool_))  # 转回 '1' 模式（0/255）