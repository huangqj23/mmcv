## 教程：功能介绍与算子用法

本页介绍 mmcv `nv` 分支有哪些功能，以及每个算子怎么用。只想查某一个算子，可以直接看[算子速查表](#算子速查表)；遇到报错，先查页末的[报错速查](#报错速查)。

关于示例代码：

- 每个小节的代码都可以单独运行，注释里的结果是实际运行得到的。
- 标了“需要 CUDA”的小节，要有 NVIDIA GPU 和编译了 CUDA 算子的 mmcv。其余小节在 CPU 上就能运行。

本分支已对全部 CPU / CUDA 算子与相关网络/变换组件完成全量测试与缺陷修复，详细的问题排查与修复记录见文末[算子测试与 Bug 修复清单](#算子测试与-bug-修复清单)。

### 安装与检查

需要 Python 3.10+、torch 2.6+、mmengine 0.8+。安装命令见仓库 [README 的“nv 分支说明”](https://github.com/huangqj23/mmcv/blob/nv/README_zh-CN.md)。装好后运行下面的代码，能输出 `[0]` 就说明算子可用：

```python
import torch
import mmcv
from mmcv.ops import get_compiling_cuda_version, nms

print(mmcv.__version__)  # 例如 2.2.0+nv.1
print(get_compiling_cuda_version())  # 例如 12.4；只编译了 CPU 算子时是 not available

device = 'cuda' if torch.cuda.is_available() else 'cpu'
boxes = torch.tensor([[0., 0., 10., 10.], [1., 1., 10., 10.]], device=device)
scores = torch.tensor([0.9, 0.8], device=device)
print(nms(boxes, scores, iou_threshold=0.5)[1].tolist())  # [0]
```

### 功能一览

| 模块       | 提供什么                                                         | 入口                        |
| ---------- | ---------------------------------------------------------------- | --------------------------- |
| 图像处理   | 读写、缩放、裁剪、填充、旋转、归一化、颜色变换                   | `mmcv.imread` 等            |
| 数据变换   | 用配置拼出数据流水线、测试时增强                                 | `mmcv.transforms`           |
| 视频与光流 | 读视频、抽帧、合成视频，读写光流                                 | `mmcv.VideoReader` 等       |
| 可视化     | 在图上画框和标签，把光流转成彩色图                               | `mmcv.imshow_det_bboxes` 等 |
| 网络组件   | `ConvModule`、按配置构建层、注意力模块、主干网络、模型统计与融合 | `mmcv.cnn`                  |
| 算子       | 检测、分割常用的 CPU / CUDA 算子                                 | `mmcv.ops`                  |

`import mmcv` 只会导入前四项，`mmcv.cnn` 和 `mmcv.ops` 要单独导入。训练循环、配置文件、注册器、日志和文件读写不在 mmcv 里，由 [MMEngine](https://github.com/open-mmlab/mmengine) 提供。

下面先各用一个例子介绍前五项，算子从[使用算子之前](#使用算子之前)开始单独介绍。

#### 图像处理

```python
import numpy as np
import mmcv

# 生成一张高 300、宽 400 的图并存盘，目录不存在时会自动创建
img = np.full((300, 400, 3), 114, dtype=np.uint8)
img[100:200, 150:300] = (0, 0, 255)  # 红色方块，通道顺序是 BGR
mmcv.imwrite(img, 'work/demo.png')

img = mmcv.imread('work/demo.png')
print(img.shape)  # (300, 400, 3)

# 缩放到指定尺寸，按 (宽, 高) 给出
print(mmcv.imresize(img, (200, 100)).shape)  # (100, 200, 3)
# 保持长宽比缩放，长边不超过 1333，短边不超过 800
print(mmcv.imrescale(img, (1333, 800)).shape)  # (800, 1067, 3)
# 裁剪，框是 (x1, y1, x2, y2)，两端的像素都包含在内
print(mmcv.imcrop(img, np.array([10, 10, 99, 59])).shape)  # (50, 90, 3)
# 在右边和下边填充，使高和宽都是 32 的倍数
print(mmcv.impad_to_multiple(img, 32, pad_val=114).shape)  # (320, 416, 3)
# 顺时针旋转 30 度，并扩大画布以保留四个角
print(mmcv.imrotate(img, 30, auto_bound=True).shape)  # (460, 496, 3)

# 归一化，mean 和 std 按 RGB 顺序给出，to_rgb=True 会先把 BGR 转成 RGB
mean = np.array([123.675, 116.28, 103.53])
std = np.array([58.395, 57.12, 57.375])
x = mmcv.imnormalize(img, mean, std, to_rgb=True)
print(x.shape, x.dtype)  # (300, 400, 3) float32
```

- 读图默认得到 BGR。用 `imread(..., channel_order='rgb')` 读成 RGB 时，归一化要改成 `to_rgb=False`。
- `imresize`、`imrescale` 的尺寸是（宽, 高），`impad(img, shape=...)` 的尺寸是（高, 宽）。
- `imnormalize` 的 `mean`、`std` 必须是 ndarray，不能是 list。

翻转、色彩空间转换等其他操作见[数据处理](../understand_mmcv/data_process.md)。

#### 数据变换流水线

一条流水线由若干个变换组成，每个变换接收一个字典，修改后交给下一个。变换按 `type` 从注册器里查找，所以整条流水线可以写在配置文件里。

```python
import numpy as np
import mmcv
from mmcv.transforms import Compose

mmcv.imwrite(np.full((300, 400, 3), 114, dtype=np.uint8), 'work/demo.png')

pipeline = Compose([
    dict(type='LoadImageFromFile'),
    dict(type='LoadAnnotations', with_bbox=True, with_label=True),
    dict(type='Resize', scale=(1333, 800), keep_ratio=True),
    dict(type='RandomFlip', prob=1.0),  # 这里固定翻转，训练时常用 0.5
    dict(
        type='Normalize',
        mean=[123.675, 116.28, 103.53],
        std=[58.395, 57.12, 57.375],
        to_rgb=True),
    dict(type='Pad', size_divisor=32),
    dict(type='ImageToTensor', keys=['img']),
])

results = pipeline(
    dict(
        img_path='work/demo.png',
        instances=[dict(bbox=[50, 50, 200, 150], bbox_label=1)]))
print(results['img'].shape)  # torch.Size([3, 800, 1088])
print(results['gt_bboxes'].round(1))  # [[533.5 133.3 933.6 400. ]]
print(results['gt_bboxes_labels'])  # [1]
print(results['flip_direction'])  # horizontal
```

- 框会跟着图像一起缩放和翻转。
- `Resize` 的 `scale`、`Pad` 的 `size`、`CenterCrop` 的 `crop_size` 都是（宽, 高）。
- `RandomFlip` 的 `prob` 必须是浮点数，写成 `prob=1` 会报错。
- `to_tensor` / `ImageToTensor` 会自动处理负步长数组，因此 `RandomFlip` 后面可以直接接 `ImageToTensor`。

自定义变换、`KeyMapper`、`RandomChoice` 等见[数据变换](../understand_mmcv/data_transform.md)。

#### 视频与光流

```python
import numpy as np
import mmcv

# 生成 20 帧，再合成一段视频
for i in range(20):
    frame = np.zeros((120, 160, 3), dtype=np.uint8)
    frame[40:80, 4 * i:4 * i + 40] = 255
    mmcv.imwrite(frame, f'work/frames/{i:06d}.jpg')
mmcv.frames2video('work/frames', 'work/demo.avi', fps=10, show_progress=False)

video = mmcv.VideoReader('work/demo.avi')
print(len(video), video.resolution, video.fps)  # 20 (160, 120) 10.0
print(video[0].shape)  # (120, 160, 3)
print(len(video[5:10]))  # 5

# 从第 5 帧开始抽 10 帧存成图片
video.cvt2frames('work/clip', start=5, max_num=10, show_progress=False)

# 光流是 (高, 宽, 2) 的 float32 数组，两个通道依次是 x、y 方向的位移
flow = np.zeros((120, 160, 2), dtype=np.float32)
flow[..., 0] = 4
mmcv.flowwrite(flow, 'work/demo.flo')
flow = mmcv.flowread('work/demo.flo')
print(mmcv.flow2rgb(flow).shape)  # (120, 160, 3)
```

- `cvt2frames` 不指定 `start` 时，从 `VideoReader` 当前读到的位置开始，不会回到第 0 帧。要抽整段视频，请新建一个 `VideoReader`。
- `cut_video`、`resize_video`、`concat_video`、`convert_video` 调用系统里的 `ffmpeg`，需要另外安装。

剪辑视频、把光流压缩成 JPEG 存盘等用法见[数据处理](../understand_mmcv/data_process.md)。

#### 可视化

```python
import numpy as np
import mmcv

img = np.full((300, 400, 3), 114, dtype=np.uint8)
bboxes = np.array([[50, 50, 200, 150, 0.9],  # x1, y1, x2, y2, 分数
                   [100, 100, 300, 250, 0.4]])
labels = np.array([0, 1])
drawn = mmcv.imshow_det_bboxes(
    img.copy(),
    bboxes,
    labels,
    class_names=['cat', 'dog'],
    score_thr=0.5,  # 分数低于 0.5 的框不画
    show=False,  # 服务器上没有显示器，不弹窗
    out_file='work/det.jpg')
print(drawn.shape)  # (300, 400, 3)
```

传入 ndarray 时会直接画在这个数组上，要保留原图就先 `copy()`。在有显示器的机器上弹窗看图，见[可视化](../understand_mmcv/visualization.md)。

#### 网络组件

`ConvModule` 把卷积、归一化和激活打包成一个模块，三者都用配置指定：

```python
import torch
from mmcv.cnn import ConvModule, build_norm_layer, build_upsample_layer

conv = ConvModule(3, 16, 3, padding=1, norm_cfg=dict(type='BN'))
print([type(m).__name__ for m in conv.children()])
# ['Conv2d', 'BatchNorm2d', 'ReLU']
print(conv(torch.rand(1, 3, 32, 32)).shape)  # torch.Size([1, 16, 32, 32])

# 换掉归一化和激活
conv = ConvModule(
    3,
    16,
    3,
    norm_cfg=dict(type='GN', num_groups=4),
    act_cfg=dict(type='LeakyReLU', negative_slope=0.1))
# 只要卷积
conv = ConvModule(3, 16, 3, act_cfg=None)

# 单独构建某一层。build_norm_layer 返回 (名字, 层)
name, norm = build_norm_layer(dict(type='BN'), 16, postfix=1)
print(name)  # bn1
up = build_upsample_layer(dict(type='nearest', scale_factor=2))
```

各个构建函数支持的 `type`：

| 函数                     | `type`                                                                                                                           |
| ------------------------ | -------------------------------------------------------------------------------------------------------------------------------- |
| `build_conv_layer`       | `Conv1d`、`Conv2d`（`Conv`）、`Conv3d`、`ConvWS`、`ConvAWS`、`Conv2dAdaptivePadding`；算子 `DCN`、`DCNv2`、`SAC`                 |
| `build_norm_layer`       | `BN`、`BN1d`、`BN2d`、`BN3d`、`SyncBN`、`GN`、`LN`、`IN`、`IN1d`、`IN2d`、`IN3d`；算子 `MMSyncBN`                                |
| `build_activation_layer` | `ReLU`、`LeakyReLU`、`PReLU`、`RReLU`、`ReLU6`、`ELU`、`GELU`、`SiLU`、`Swish`、`HSwish`、`HSigmoid`、`Sigmoid`、`Tanh`、`Clamp` |
| `build_upsample_layer`   | `nearest`、`bilinear`、`pixel_shuffle`、`deconv`；算子 `carafe`                                                                  |
| `build_padding_layer`    | `zero`、`reflect`、`replicate`                                                                                                   |
| `build_plugin_layer`     | `ContextBlock`、`NonLocal2d`、`GeneralizedAttention`、`ConvModule`                                                               |

`type` 也可以直接写类，例如 `norm_cfg=dict(type=torch.nn.BatchNorm2d)`。标了“算子”的几项要先 `import mmcv.ops`。

两个常用的模型工具，统计计算量和融合 BN：

```python
import torch
from torch import nn
from mmcv.cnn import ConvModule, fuse_conv_bn, get_model_complexity_info

model = nn.Sequential(
    ConvModule(3, 16, 3, padding=1, norm_cfg=dict(type='BN')),
    ConvModule(16, 32, 3, stride=2, padding=1, norm_cfg=dict(type='BN')))
flops, params = get_model_complexity_info(
    model, (3, 224, 224), print_per_layer_stat=False)
print(flops, params)  # 0.08 GFLOPs 5.14 k

# 推理前把 BN 合并进前面的卷积
model.eval()
x = torch.rand(1, 3, 32, 32)
with torch.no_grad():
    before = model(x)
    after = fuse_conv_bn(model)(x)
print(torch.allclose(before, after, atol=1e-5))  # True
```

- `fuse_conv_bn` 支持 `mmcv.cnn.ResNet`（含 50/101/152 层）、`ConvModule` 自定义 `order` 以及 `affine=False` / `track_running_stats=False` 的 BN；对不可融合的卷积（`ConvWS`、`ConvAWS`、`SAC`、带 `spectral_norm` 的卷积）或卷积与 BN 之间隔有其他层的情况会自动跳过以保证数值一致。融合后仍建议像上面这样用同一输入核对一次输出。
- `mmcv.cnn.ResNet` 和 `VGG` 的 `train()`、`eval()` 均返回 `self`，可以直接链式写 `model = ResNet(50).eval()`。

怎样注册自己写的层，见[卷积神经网络](../understand_mmcv/cnn.md)。

### 使用算子之前

#### 三种调用方式

大部分算子同时提供函数和 `nn.Module` 两种接口，一部分还可以在配置里用 `type` 指定。

```python
import torch
from mmcv.cnn import build_conv_layer
from mmcv.ops import RoIAlign, roi_align  # 导入 mmcv.ops 时，算子会注册到 MODELS

feat = torch.rand(1, 64, 32, 32)
rois = torch.tensor([[0., 0., 0., 128., 128.]])

# 函数
a = roi_align(feat, rois, (7, 7), spatial_scale=1 / 8, sampling_ratio=2)
# nn.Module
b = RoIAlign((7, 7), spatial_scale=1 / 8, sampling_ratio=2)(feat, rois)
print(torch.equal(a, b))  # True

# 配置
dcn = build_conv_layer(dict(type='DCNv2'), 64, 64, 3, padding=1)
print(type(dcn).__name__)  # ModulatedDeformConv2dPack
print(dcn(feat).shape)  # torch.Size([1, 64, 32, 32])
```

用配置时要保证 `mmcv.ops` 已经导入，否则 `type='DCNv2'` 找不到。也可以写完整的导入路径 `type='mmcv.ops.ModulatedDeformConv2dPack'`，这样不需要提前导入。

#### 设备与编译库

- **只有 CUDA 实现**：CARAFE、RoIPool、DeformRoIPool、带 mask 的 MaskedConv2d、两种 focal loss、SyncBatchNorm 的训练模式。传入 CPU 张量会报错。
- **只有 CPU 实现**：`soft_nms`、`nms_match`。传入 GPU 张量也可以，会自动搬到 CPU 上计算，再把结果放回原来的 GPU。
- **不需要编译库**：CrissCrossAttention、CornerPool、MergeCells、`point_sample`、SimpleRoIAlign 是纯 PyTorch 实现。MultiScaleDeformableAttention 在没有编译库时自动改用 PyTorch 实现。

其他算子在 CPU 和 CUDA 上都能运行。编译库 `mmcv._ext` 在第一次调用编译算子时才加载，所以 `import mmcv.ops` 不报错，不代表编译库可用。

同一次调用的所有输入必须在同一个设备上。混用 CPU 与 GPU（或不同 GPU 卡）的张量时，算子会抛出 `RuntimeError`（提示 `must be on the same device`）并指明各自所在设备。最常见的情况是特征在 GPU 上，而 RoI 还在 CPU 上。

#### 框与 RoI 的约定

- 框是 `(x1, y1, x2, y2)`，浮点像素坐标，宽是 `x2 - x1`。`offset=1` 用来兼容宽为 `x2 - x1 + 1` 的旧约定，新代码保持默认的 `offset=0`。
- RoI 是 `(K, 5)` 的张量，每行为 `(图像序号, x1, y1, x2, y2)`。图像序号是这个框在 batch 里属于第几张图，坐标用**输入图像**的坐标。
- `spatial_scale` 是特征图与输入图像的尺寸之比。步长为 8 的特征图，写 `spatial_scale=1 / 8`。

把每张图的框拼成 RoI：

```python
import torch

boxes_per_img = [torch.tensor([[0., 0., 64., 64.]]),
                 torch.tensor([[8., 8., 40., 40.], [64., 32., 128., 96.]])]
rois = torch.cat([
    torch.cat([b.new_full((len(b), 1), i), b], dim=1)
    for i, b in enumerate(boxes_per_img)
])
print(rois)
# tensor([[  0.,   0.,   0.,  64.,  64.],
#         [  1.,   8.,   8.,  40.,  40.],
#         [  1.,  64.,  32., 128.,  96.]])
```

#### 数据类型与混合精度

在 `torch.autocast('cuda', ...)` 下，有些算子不能直接接收半精度的特征：

| 算子                                                              | float16             | bfloat16          |
| ----------------------------------------------------------------- | ------------------- | ----------------- |
| DCNv1、DCNv2、SAConv2d（`use_deform=True`）、CARAFE、MaskedConv2d | √                   | 改用 float32 计算 |
| DeformRoIPoolPack、ModulatedDeformRoIPoolPack                     | 改用 float32 计算   | 改用 float32 计算 |
| RoIAlign、RoIPool、DeformRoIPool                                  | 传入 `feat.float()` | 传入 `feat.float()` |
| PSAMask、SimpleRoIAlign、Focal loss、MultiScaleDeformableAttention 等其他算子 | √                   | √                 |

所以模型里有 DCN 或 CARAFE 时，混合精度选 float16 更省事。“改用 float32 计算”是指在这一层关掉 autocast，并把输入转成 float32：

```python
import torch
from torch import nn
from mmcv.ops import ModulatedDeformConv2dPack, roi_align

device = 'cuda' if torch.cuda.is_available() else 'cpu'
conv = nn.Conv2d(16, 16, 1).to(device)
dcn = ModulatedDeformConv2dPack(16, 16, 3, padding=1).to(device)
x = torch.rand(1, 16, 32, 32, device=device)
rois = torch.tensor([[0., 0., 0., 128., 128.]], device=device)

with torch.autocast(device, dtype=torch.bfloat16):
    feat = conv(x)
    print(feat.dtype)  # torch.bfloat16
    with torch.autocast(device, enabled=False):
        feat = dcn(feat.float())  # 只有这一层用 float32
    out = roi_align(feat.float(), rois, (7, 7), spatial_scale=1 / 8)
print(out.dtype)  # torch.float32
```

- 不要把 RoI 转成 float16 来迁就特征的类型。float16 表示不了大于 1024 的小数坐标，2048 以上连奇数都表示不了。
- 除 `PSAMask` 外，其余编译算子（含 `sigmoid_focal_loss`、`softmax_focal_loss`）不支持二阶导数，`create_graph=True` 时均会报 `NotImplementedError`。

### 算子速查表

| 算子                                                            | 用途                                 | 接口                                                               | CPU        | CUDA   | 配置里的 `type`                 |
| --------------------------------------------------------------- | ------------------------------------ | ------------------------------------------------------------------ | ---------- | ------ | ------------------------------- |
| [BBoxOverlaps](#bboxoverlaps)                                   | 计算两组框的 IoU 或 IoF              | `bbox_overlaps`                                                    | √          | √      |                                 |
| [NMS](#nms)                                                     | 去掉重叠的框                         | `nms`                                                              | √          | √      |                                 |
| [BatchedNMS](#batchednms)                                       | 按类别或按图像分组做 NMS             | `batched_nms`                                                      | √          | √      |                                 |
| [SoftNMS](#softnms)                                             | 降低重叠框的分数，而不是直接删掉     | `soft_nms`                                                         | √          | 转 CPU |                                 |
| [NMSMatch](#nmsmatch)                                           | 找出每个保留的框压制了哪些框         | `nms_match`                                                        | √          | 转 CPU |                                 |
| [RoIAlign](#roialign)                                           | 取出框内固定大小的特征，双线性采样   | `RoIAlign`、`roi_align`                                            | √          | √      |                                 |
| [RoIPool](#roipool)                                             | 取出框内固定大小的特征，最大值池化   | `RoIPool`、`roi_pool`                                              |            | √      |                                 |
| [DeformRoIPool](#deformroipool)                                 | 每个格子可以偏移的 RoIAlign          | `DeformRoIPoolPack`、`ModulatedDeformRoIPoolPack`、`DeformRoIPool` |            | √      |                                 |
| [PointSample、SimpleRoIAlign](#pointsamplesimpleroialign)       | 在任意点上采样特征                   | `point_sample`、`SimpleRoIAlign`                                   | √          | √      |                                 |
| [DCNv1、DCNv2](#dcnv1dcnv2)                                     | 可变形卷积                           | `DeformConv2dPack`、`ModulatedDeformConv2dPack` 等                 | √          | √      | `DCN`、`DCNv2`                  |
| [SAConv2d](#saconv2d)                                           | 在两种空洞率之间自动切换的卷积       | `SAConv2d`                                                         | √          | √      | `SAC`                           |
| [MaskedConv2d](#maskedconv2d)                                   | 只计算 mask 内的位置，用于推理加速   | `MaskedConv2d`                                                     | 无 mask 时 | √      |                                 |
| [MultiScaleDeformableAttention](#multiscaledeformableattention) | 多尺度可变形注意力                   | `MultiScaleDeformableAttention`                                    | √          | √      | `MultiScaleDeformableAttention` |
| [CrissCrossAttention](#crisscrossattention)                     | 每个位置只看同行同列的自注意力       | `CrissCrossAttention`                                              | √          | √      | `CrissCrossAttention`           |
| [PSAMask](#psamask)                                             | PSANet 的注意力图重排                | `PSAMask`                                                          | √          | √      |                                 |
| [CARAFE](#carafe)                                               | 用预测出的核做上采样                 | `CARAFEPack`、`CARAFE`、`carafe`                                   |            | √      | `carafe`                        |
| [MergeCells](#mergecells)                                       | 融合两张大小不同的特征图             | `SumCell`、`ConcatCell`、`GlobalPoolingCell`                       | √          | √      |                                 |
| [CornerPool](#cornerpool)                                       | 沿一个方向取累计最大值，用于角点检测 | `CornerPool`                                                       | √          | √      |                                 |
| [Focal loss](#focal-loss)                                       | 类别不平衡时的分类损失               | `sigmoid_focal_loss`、`softmax_focal_loss` 及对应的类              |            | √      |                                 |
| [SyncBatchNorm](#syncbatchnorm)                                 | 多卡同步的 BN                        | `SyncBatchNorm`                                                    | 推理时     | √      | `MMSyncBN`                      |

“转 CPU”表示 GPU 张量会先搬到 CPU 上计算。`mmcv.ops` 里还有 `Conv2d`、`ConvTranspose2d`、`Linear`、`MaxPool2d`，它们只为兼容旧代码保留，请改从 `mmcv.cnn` 导入。

### 检测框算子

#### BBoxOverlaps

计算两组框两两之间的 IoU。

```python
import torch
from mmcv.ops import bbox_overlaps

a = torch.tensor([[0., 0., 10., 10.], [10., 10., 20., 20.], [32., 32., 38., 42.]])
b = torch.tensor([[0., 0., 10., 20.], [0., 10., 10., 19.], [10., 10., 20., 20.]])

# IoU 矩阵，形状 (len(a), len(b))
print(bbox_overlaps(a, b))
# tensor([[0.5000, 0.0000, 0.0000],
#         [0.0000, 0.0000, 1.0000],
#         [0.0000, 0.0000, 0.0000]])

# IoF，即交集除以 a 中框的面积
print(bbox_overlaps(a, b, mode='iof'))
# tensor([[1., 0., 0.],
#         [0., 0., 1.],
#         [0., 0., 0.]])

# 一一对应地计算，a 和 b 的框数必须相同
print(bbox_overlaps(a, b, aligned=True))  # tensor([0.5000, 0.0000, 0.0000])
```

- 框必须是 `(N, 4)`，带分数的 `(N, 5)` 要先切成 `dets[:, :4]`。
- 不能用来计算 loss。梯度传不到框上（框的 `grad` 是 `None`），而且不报错，只有一条 `an autograd kernel was not registered` 警告。IoU 类的 loss 请用 `torchvision.ops.generalized_box_iou_loss` 等函数。

#### nms

按分数从高到低保留框，去掉与已保留的框 IoU **大于** `iou_threshold` 的框。

```python
import torch
from mmcv.ops import nms

boxes = torch.tensor([[6., 3., 8., 7.], [3., 6., 9., 11.],
                      [3., 7., 10., 12.], [1., 4., 13., 7.]])
scores = torch.tensor([0.6, 0.9, 0.7, 0.2])

dets, keep = nms(boxes, scores, iou_threshold=0.3)
print(dets)  # 每行是 x1, y1, x2, y2, 分数，按分数从高到低排列
# tensor([[ 3.0000,  6.0000,  9.0000, 11.0000,  0.9000],
#         [ 6.0000,  3.0000,  8.0000,  7.0000,  0.6000],
#         [ 1.0000,  4.0000, 13.0000,  7.0000,  0.2000]])
print(keep)  # 保留的框在输入里的下标
# tensor([1, 0, 3])

# 先丢掉分数不超过 0.5 的框，最多保留 100 个
dets, keep = nms(boxes, scores, 0.3, score_threshold=0.5, max_num=100)
print(keep)  # tensor([1, 0])
```

输入也可以是 ndarray，这时返回的也是 ndarray。没有框时返回 `(0, 5)` 的空张量。

#### BatchedNMS

不同组的框互不影响，常用于按类别做 NMS。`idxs` 是每个框的组号，一般就是类别。

```python
import torch
from mmcv.ops import batched_nms

boxes = torch.tensor([[6., 3., 8., 7.], [3., 6., 9., 11.],
                      [3., 7., 10., 12.], [1., 4., 13., 7.]])
scores = torch.tensor([0.6, 0.9, 0.7, 0.2])
labels = torch.tensor([0, 0, 1, 1])

nms_cfg = dict(type='nms', iou_threshold=0.3)
dets, keep = batched_nms(boxes, scores, labels, nms_cfg)
print(keep)  # tensor([1, 2, 0, 3])
# 下标 2 与下标 1 重叠，但类别不同，所以都保留

# 不区分类别
dets, keep = batched_nms(boxes, scores, labels, nms_cfg, class_agnostic=True)
print(keep)  # tensor([1, 0, 3])
```

`nms_cfg` 可以包含的键：

| 键                                           | 含义                                                                             |
| -------------------------------------------- | -------------------------------------------------------------------------------- |
| `type`                                       | `'nms'`（默认）或 `'soft_nms'`                                                   |
| `class_agnostic`                             | 不区分类别，优先于同名参数                                                       |
| `split_thr`                                  | 框数达到这个值时逐组计算以节省显存，默认 10000                                   |
| `iou_threshold`、`max_num`、`sigma` 等其他键 | 原样传给对应的 NMS 函数。`max_num` 只有 `'nms'` 支持，限制的是所有类别合计的数量 |

- `nms_cfg=None` 时不做 NMS，只按分数排序。
- 支持包含负坐标的框，内部会按坐标跨度自动平移各组避免跨类碰撞；当框数达到 `split_thr` 且设了 `class_agnostic=True` 时，也会正确做跨类别 NMS。

#### SoftNMS

重叠的框不直接删掉，而是降低分数，分数低于 `min_score` 才丢弃。适合目标密集、互相遮挡的场景。

```python
import torch
from mmcv.ops import soft_nms

boxes = torch.tensor([[6., 3., 8., 7.], [3., 6., 9., 11.],
                      [3., 7., 10., 12.], [1., 4., 13., 7.]])
scores = torch.tensor([0.6, 0.9, 0.7, 0.2])

dets, keep = soft_nms(boxes, scores, iou_threshold=0.3, method='linear')
print(keep)  # tensor([1, 0, 2, 3])
print(dets[:, 4])  # tensor([0.9000, 0.6000, 0.2902, 0.2000])

dets, keep = soft_nms(boxes, scores, sigma=0.5, method='gaussian')
print(dets[:, 4])  # tensor([0.9000, 0.5963, 0.3528, 0.1865])
```

- `method='linear'`：IoU 不小于 `iou_threshold` 的框，分数乘以 `1 - IoU`。
- `method='gaussian'`：分数乘以 `exp(-IoU² / sigma)`，不使用 `iou_threshold`。
- `method='naive'`：等同于普通 NMS。

#### NMSMatch

返回一个列表，每个元素对应一个保留下来的框：第一个下标是保留的框，后面是被它压制的框。

```python
import torch
from mmcv.ops import nms_match

dets = torch.tensor([[6., 3., 8., 7., 0.6], [3., 6., 9., 11., 0.9],
                     [3., 7., 10., 12., 0.7], [1., 4., 13., 7., 0.2]])
print(nms_match(dets, iou_threshold=0.3))
# [tensor([1, 2]), tensor([0]), tensor([3])]
```

这里框 2 被框 1 压制，框 0 和框 3 没有压制任何框。

### RoI 特征提取

#### RoIAlign

把每个框划分成 `output_size` 个格子，在格子里做双线性采样再取平均，得到固定大小的特征。

```python
import torch
from mmcv.ops import RoIAlign

# 用坐标当作特征，方便看清采样位置：通道 0 是 x，通道 1 是 y
y, x = torch.meshgrid(torch.arange(32.), torch.arange(32.), indexing='ij')
feat = torch.stack([x, y])[None]  # 256×256 的图像，步长 8 的特征图

# 第 0 张图上左上角 64×64 的框，对应特征图上 8×8 的区域
rois = torch.tensor([[0., 0., 0., 64., 64.]])
roi_align = RoIAlign(output_size=(2, 2), spatial_scale=1 / 8, sampling_ratio=2)
out = roi_align(feat, rois)
print(out.shape)  # torch.Size([1, 2, 2, 2])
print(out[0, 0])  # 两列格子的中心在 x = 1.5 和 5.5
# tensor([[1.5000, 5.5000],
#         [1.5000, 5.5000]])
```

| 参数              | 含义                                                                                 |
| ----------------- | ------------------------------------------------------------------------------------ |
| `output_size`     | 输出的（高, 宽），也可以是一个整数                                                   |
| `spatial_scale`   | 特征图与输入图像的尺寸之比                                                           |
| `sampling_ratio`  | 每个格子在每个方向上的采样点数，默认 0 表示按框的大小自动决定                        |
| `pool_mode`       | `'avg'`（默认）或 `'max'`                                                            |
| `aligned`         | 默认 `True`，修正半个像素的偏移。复现用 `aligned=False` 训练的旧模型时才改成 `False` |
| `use_torchvision` | 改用 `torchvision.ops.roi_align`，平均池化的结果相同，不需要编译库                   |

- CPU 和 CUDA 均支持空 `rois`（形状 `(0, 5)`），会返回 `(0, C, H, W)` 空张量并在反向传播产生全零梯度（`RoIPool`、`DeformRoIPool` 同理）。
- 梯度只传给特征，不传给框的坐标。

#### RoIPool

需要 CUDA。把框划分成格子后取每格的最大值。框的坐标会取整，精度不如 RoIAlign，主要用于复现 Fast R-CNN 一类的旧模型。

```python
import torch
from mmcv.ops import RoIPool

x = torch.arange(32.).repeat(32, 1)
feat = x[None, None].cuda()  # 特征值就是 x 坐标
rois = torch.tensor([[0., 0., 0., 64., 64.]]).cuda()

out = RoIPool(output_size=(2, 2), spatial_scale=1 / 8)(feat, rois)
print(out[0, 0].cpu())
# tensor([[4., 8.],
#         [4., 8.]])
```

#### DeformRoIPool

需要 CUDA。在 RoIAlign 的基础上，每个格子可以整体平移，平移量由网络预测。一般直接用带预测分支的 `DeformRoIPoolPack`，或者再多预测一个权重的 `ModulatedDeformRoIPoolPack`：

```python
import torch
from mmcv.ops import DeformRoIPool, DeformRoIPoolPack, RoIAlign

feat = torch.rand(2, 16, 32, 32).cuda()
rois = torch.tensor([[0., 0., 0., 64., 64.], [1., 64., 32., 128., 96.]]).cuda()

# output_channels 必须等于输入特征的通道数
pool = DeformRoIPoolPack((7, 7), output_channels=16, spatial_scale=1 / 8).cuda()
print(pool(feat, rois).shape)  # torch.Size([2, 16, 7, 7])

# 自己提供偏移：形状 (框数, 2, 高, 宽)，通道 0 是 x，通道 1 是 y
offset = torch.zeros(2, 2, 7, 7).cuda()
out = DeformRoIPool((7, 7), spatial_scale=1 / 8, sampling_ratio=2)(feat, rois, offset)
ref = RoIAlign((7, 7), spatial_scale=1 / 8, sampling_ratio=2)(feat, rois)
print(torch.allclose(out, ref))  # True，偏移为 0 时等于 RoIAlign
```

实际平移的距离是 `offset * gamma * 框的宽或高`，`gamma` 默认 0.1。

#### PointSample、SimpleRoIAlign

`point_sample` 在任意位置采样特征，用于 PointRend、Mask2Former 一类只在部分点上计算的方法。点的坐标是 `(x, y)`，取值 0 到 1，表示在整张特征图上的相对位置。

```python
import torch
from mmcv.ops import SimpleRoIAlign, point_sample, rel_roi_point_to_rel_img_point

y, x = torch.meshgrid(torch.arange(32.), torch.arange(32.), indexing='ij')
feat = torch.stack([x, y])[None]  # 通道 0 是 x 坐标，通道 1 是 y 坐标

points = torch.tensor([[[0.5, 0.5], [0.25, 0.75]]])  # (batch, 点数, 2)
print(point_sample(feat, points))  # (batch, 通道, 点数)
# tensor([[[15.5000,  7.5000],
#          [15.5000, 23.5000]]])

# 点是相对于框给出时，先换算成相对于整张图的位置
rois = torch.tensor([[0., 64., 32., 128., 96.]])
rel_points = torch.tensor([[[0.5, 0.5], [0., 1.]]])  # 框中心、框左下角
print(rel_roi_point_to_rel_img_point(rois, rel_points, feat, spatial_scale=1 / 8))
# tensor([[[0.3750, 0.2500],
#          [0.2500, 0.3750]]])

# 用 point_sample 实现的 RoIAlign，每个格子只采样中心一个点
out = SimpleRoIAlign(output_size=(2, 2), spatial_scale=1 / 8)(feat, rois)
print(out[0, 0])
# tensor([[ 9.5000, 13.5000],
#         [ 9.5000, 13.5000]])
```

`SimpleRoIAlign` 内部按图像分组采样后会自动恢复原始 `rois` 顺序，因此不要求 `rois` 按图像序号排序；同时支持空 `rois`（形状 `(0, 5)`）和 float16 / bfloat16 特征图，图像序号越界时会抛出 `ValueError`。

### 卷积算子

#### DCNv1、DCNv2

可变形卷积给卷积核的每个采样点加上一个偏移量，DCNv2 还给每个采样点乘以一个 0 到 1 的权重。

名字带 `Pack` 的类自己预测偏移量（和权重），用法与 `nn.Conv2d` 相同，多数情况下用它就够了：

```python
import torch
from mmcv.cnn import ConvModule
from mmcv.ops import DeformConv2dPack, ModulatedDeformConv2dPack

x = torch.rand(2, 16, 32, 32)
dcn_v1 = DeformConv2dPack(16, 32, kernel_size=3, padding=1)
dcn_v2 = ModulatedDeformConv2dPack(16, 32, kernel_size=3, padding=1)
print(dcn_v1(x).shape)  # torch.Size([2, 32, 32, 32])
print(dcn_v2(x).shape)  # torch.Size([2, 32, 32, 32])

# 在 ConvModule 里使用
conv = ConvModule(
    16, 32, 3, padding=1, conv_cfg=dict(type='DCNv2'), norm_cfg=dict(type='BN'))
print(conv(x).shape)  # torch.Size([2, 32, 32, 32])
```

需要自己提供偏移量时，用不带 `Pack` 的类，或者函数 `deform_conv2d`、`modulated_deform_conv2d`：

```python
import torch
from mmcv.ops import DeformConv2d, ModulatedDeformConv2d, deform_conv2d

x = torch.rand(2, 16, 32, 32)
k, groups = 3, 1  # 卷积核大小、deform_groups
offset = torch.zeros(2, groups * 2 * k * k, 32, 32)
mask = torch.ones(2, groups * k * k, 32, 32)
print(DeformConv2d(16, 32, k, padding=1)(x, offset).shape)
# torch.Size([2, 32, 32, 32])
print(ModulatedDeformConv2d(16, 32, k, padding=1)(x, offset, mask).shape)
# torch.Size([2, 32, 32, 32])

# 偏移量的通道顺序是 y0, x0, y1, x1, ...。用 1×1 的卷积核看得最清楚
feat = torch.arange(8.).repeat(8, 1)[None, None]  # 特征值就是 x 坐标
offset = torch.zeros(1, 2, 8, 8)
offset[:, 1] = 2  # 向右偏移 2 个像素
print(deform_conv2d(feat, offset, weight=torch.ones(1, 1, 1, 1))[0, 0, 0])
# tensor([2., 3., 4., 5., 6., 7., 0., 0.])
```

- `offset` 和 `mask` 的高、宽要与**输出**一致。步长为 2 时，它们是输入的一半大小。DCNv1 与 DCNv2 均会在 C++ 层校验 `offset`、`mask`、`bias` 的形状，不符时会直接报 `RuntimeError`，且均支持空 batch（`N = 0`）。
- DCNv1 没有偏置，传 `bias=True` 会报错。在 `ConvModule` 里用 `DCN` 又不加归一化时，要写明 `bias=False`。
- DCNv1 的 batch 大于 32 时，必须能被 `im2col_step`（默认 32）整除，否则报 `batch size must be divisible by im2col_step`。DCNv2 没有这个限制。
- `Pack` 版初始时偏移量是 0：DCNv1 等同于普通卷积，DCNv2 的权重是 0.5，输出是普通卷积的一半（不算偏置）。预测偏移量的层是 `conv_offset`，可以给它单独设学习率。

#### SAConv2d

可切换空洞卷积（DetectoRS）。同一组权重分别按空洞率 `dilation` 和 `3 × dilation` 各做一次卷积，再由一个开关逐位置加权。用法与 `nn.Conv2d` 相同：

```python
import torch
from mmcv.ops import SAConv2d

x = torch.rand(2, 16, 32, 32)
conv = SAConv2d(16, 32, kernel_size=3, padding=1)
print(conv(x).shape)  # torch.Size([2, 32, 32, 32])
# 两次卷积都换成可变形卷积
conv = SAConv2d(16, 32, kernel_size=3, padding=1, use_deform=True)
print(conv(x).shape)  # torch.Size([2, 32, 32, 32])
```

`padding` 要等于 `dilation * (kernel_size - 1) / 2`，这样两次卷积的输出大小才一致。`use_deform=True` 只支持 3×3 的卷积核（传入其他尺寸会在初始化时直接报 `ValueError`）。

#### MaskedConv2d

需要 CUDA。只在 mask 为真的位置计算卷积，其余位置输出 0，用于 Guided Anchoring 一类推理时跳过大片区域的方法。它继承自 `nn.Conv2d`，不传 mask 时就是普通卷积，所以训练时不传 mask，推理时再传：

```python
import torch
from mmcv.ops import MaskedConv2d

conv = MaskedConv2d(16, 32, kernel_size=3, padding=1).cuda().eval()
x = torch.rand(1, 16, 32, 32).cuda()
mask = torch.zeros(1, 32, 32, dtype=torch.bool).cuda()
mask[:, 8:24, 8:24] = True  # 只计算中间一块

with torch.no_grad():
    out = conv(x, mask)
    full = conv(x)
print(out.shape)  # torch.Size([1, 32, 32, 32])
print(torch.allclose(out[..., 8:24, 8:24], full[..., 8:24, 8:24], atol=1e-5))  # True
print(out[..., :8, :].abs().max().item())  # 0.0
```

带 mask 时，每次只能处理一张图（batch 为 1，`mask` 的形状是 `(1, H_out, W_out)`，空间尺寸必须与卷积输出一致，否则报 `ValueError`），步长只能是 1，不支持反向传播。

### 注意力算子

#### MultiScaleDeformableAttention

Deformable DETR 系列使用的注意力。每个查询只在参考点附近采样少量的点，采样范围覆盖多个尺度的特征图。

```python
import torch
from mmcv.ops import MultiScaleDeformableAttention

attn = MultiScaleDeformableAttention(
    embed_dims=64, num_heads=4, num_levels=3, num_points=4, batch_first=True)

# 三个尺度的特征图，展平后沿长度方向拼起来
feats = [torch.rand(2, 64, s, s) for s in (16, 8, 4)]
value = torch.cat([f.flatten(2).transpose(1, 2) for f in feats], dim=1)
print(value.shape)  # torch.Size([2, 336, 64])

# 每个尺度的 (高, 宽)，以及它在 value 里的起始位置
spatial_shapes = torch.tensor([f.shape[-2:] for f in feats])
level_start_index = torch.cat([
    spatial_shapes.new_zeros(1),
    spatial_shapes.prod(1).cumsum(0)[:-1]])
print(level_start_index)  # tensor([  0, 256, 320])

query = torch.rand(2, 10, 64)  # 10 个查询
# 参考点 (batch, 查询数, 尺度数, 2)，是 0 到 1 的 (x, y)
reference_points = torch.rand(2, 10, 1, 2).repeat(1, 1, 3, 1)

out = attn(
    query,
    value=value,
    reference_points=reference_points,
    spatial_shapes=spatial_shapes,
    level_start_index=level_start_index)
print(out.shape)  # torch.Size([2, 10, 64])
```

- `batch_first` 默认是 `False`，这时 `query`、`value` 的形状是 `(长度, batch, 通道)`。`reference_points` 始终是 batch 在前。
- 参考点最后一维也可以是 4，表示 `(cx, cy, w, h)`，这时在框的范围内采样。
- 返回值已经加上了残差（默认加 `query`），外面不要再加一次。
- 注意力有默认 0.1 的 dropout，推理前记得 `eval()`。

#### CrissCrossAttention

CCNet 的注意力，每个位置只和同一行、同一列的位置计算，比完整的自注意力省显存。连续用两次，就能让每个位置接收到整张图的信息。

```python
import torch
from mmcv.ops import CrissCrossAttention

attn = CrissCrossAttention(in_channels=64)
x = torch.rand(2, 64, 16, 16)
out = attn(attn(x))
print(out.shape)  # torch.Size([2, 64, 16, 16])
```

输入输出形状相同，`in_channels` 至少是 8。残差系数 `gamma` 的初值为 0，所以刚初始化时输出等于输入。

#### PSAMask

PSANet 里的重排操作。网络为每个位置预测一个以自己为中心的 `mask_size` 窗口，`PSAMask` 把它放到整张 `H × W` 的特征图上。

```python
import torch
from mmcv.ops import PSAMask

x = torch.rand(2, 5 * 7, 6, 8)  # 每个位置有一个 5×7 的窗口，特征图是 6×8
collect = PSAMask('collect', mask_size=(5, 7))(x)
distribute = PSAMask('distribute', mask_size=(5, 7))(x)
print(collect.shape)  # torch.Size([2, 48, 6, 8])，通道数变成 6 × 8

# collect[0, :, h, w] 是位置 (h, w) 对整张特征图的权重，窗口之外是 0
print((collect[0, :, 0, 0].view(6, 8) > 0).int())
# tensor([[1, 1, 1, 1, 0, 0, 0, 0],
#         [1, 1, 1, 1, 0, 0, 0, 0],
#         [1, 1, 1, 1, 0, 0, 0, 0],
#         [0, 0, 0, 0, 0, 0, 0, 0],
#         [0, 0, 0, 0, 0, 0, 0, 0],
#         [0, 0, 0, 0, 0, 0, 0, 0]], dtype=torch.int32)

# distribute 是 collect 的转置
print(torch.equal(distribute.flatten(2), collect.flatten(2).transpose(1, 2)))  # True
```

`'collect'` 用来从其他位置收集信息，`'distribute'` 用来把信息分发给其他位置。`mask_size` 必须给出，一般取奇数，这样窗口才以当前位置为中心。

### 上采样与特征融合

#### CARAFE

需要 CUDA。为每个输出位置预测一个上采样核，再对输入特征加权求和，常用来替换 FPN 里的最近邻上采样。

```python
import torch
import mmcv.ops  # 注册 carafe
from mmcv.cnn import build_upsample_layer
from mmcv.ops import CARAFEPack, carafe

x = torch.rand(2, 64, 16, 16).cuda()

# CARAFEPack 自己预测上采样核
up = CARAFEPack(channels=64, scale_factor=2).cuda()
print(up(x).shape)  # torch.Size([2, 64, 32, 32])
# 用配置构建
up = build_upsample_layer(dict(type='carafe', channels=64, scale_factor=2)).cuda()
print(up(x).shape)  # torch.Size([2, 64, 32, 32])

# 自己提供上采样核：形状 (batch, group_size × kernel_size², 输出高, 输出宽)
kernel = torch.rand(2, 5 * 5, 32, 32).cuda().softmax(dim=1)
print(carafe(x, kernel, kernel_size=5, group_size=1, scale_factor=2).shape)
# torch.Size([2, 64, 32, 32])
```

使用函数 `carafe` 时，核要自己先归一化（如上面的 `softmax`），算子不会处理。`kernel_size` 必须是奇数，且受 CUDA 共享内存限制，`group_size × kernel_size²` 不能超过 `384`（超出时会报 `RuntimeError`）；支持空 batch（`N = 0`）。`CARAFENaive`、`carafe_naive` 的结果相同，显存占用较少但更慢，一般不用。

#### MergeCells

NAS-FPN 里融合两张特征图的模块：先把两个输入缩放到同样大小，融合之后再过一层卷积。它们没有放进 `mmcv.ops` 的顶层，要从 `mmcv.ops.merge_cells` 导入。

```python
import torch
from mmcv.ops.merge_cells import ConcatCell, GlobalPoolingCell, SumCell

high = torch.rand(2, 16, 8, 8)
low = torch.rand(2, 16, 16, 16)
for cell in (SumCell(16, 16), ConcatCell(16, 16), GlobalPoolingCell(16, 16)):
    print(cell(high, low, out_size=(16, 16)).shape)
# torch.Size([2, 16, 16, 16])
# torch.Size([2, 16, 16, 16])
# torch.Size([2, 16, 16, 16])
```

三种模块依次是相加、按通道拼接、用全局池化得到的注意力加权。不给 `out_size` 时，输出与较大的输入一样大。

#### CornerPool

CornerNet 的角点池化。从一侧开始逐个取累计最大值，`mode` 是 `'top'`、`'bottom'`、`'left'`、`'right'` 之一：

```python
import torch
from mmcv.ops import CornerPool

x = torch.zeros(1, 1, 3, 3)
x[0, 0, 1, 1] = 1  # 只有正中间是 1
print(CornerPool('top')(x)[0, 0])  # 从下往上取最大值
# tensor([[0., 1., 0.],
#         [0., 1., 0.],
#         [0., 0., 0.]])
print(CornerPool('left')(x)[0, 0])  # 从右往左取最大值
# tensor([[0., 0., 0.],
#         [1., 1., 0.],
#         [0., 0., 0.]])
```

### 损失函数

#### Focal loss

需要 CUDA。降低易分样本的权重，用于前景和背景数量悬殊的分类。

```python
import torch
from mmcv.ops import sigmoid_focal_loss, softmax_focal_loss

logits = torch.tensor([[2., -1., 0.5], [-1., 1.5, 0.], [0.3, -0.2, -2.]]).cuda()

# sigmoid 版：标签 0 ~ C-1 是前景，C 或负数是背景。这里 C = 3，第三个样本是背景
target = torch.tensor([0, 1, 3]).cuda()
loss = sigmoid_focal_loss(logits, target, gamma=2.0, alpha=0.25, reduction='none')
print(loss.cpu())  # 与 logits 形状相同
# tensor([[0.0005, 0.0170, 0.2831],
#         [0.0170, 0.0017, 0.1300],
#         [0.2114, 0.0909, 0.0014]])
loss = sigmoid_focal_loss(logits, target)  # 默认 reduction='mean'
print(round(loss.item(), 4))  # 0.2509，总和除以样本数

# softmax 版：标签 0 ~ C-1，负数表示忽略
target = torch.tensor([0, 1, -1]).cuda()
loss = softmax_focal_loss(logits, target, reduction='none')
print(loss.cpu())  # 每个样本一个值
# tensor([0.0028, 0.0036, 0.0000])
```

- `target` 是 int64 的类别下标，形状 `(N,)`，不接受 one-hot。`logits` 必须是 `(N, C)`，卷积输出要先展平成 `(N, C)`。
- 检测里通常除以正样本数，写成 `sigmoid_focal_loss(..., reduction='sum') / num_pos`。
- 可选参数 `weight` 是长度为 C 的张量，按样本的标签取权重，乘到该样本的损失上。sigmoid 版里背景样本的权重是 1。
- `reduction='mean'` 除以全部样本数，softmax 版里被忽略的样本也计算在内。
- 两种 focal loss 均支持 float16 与 bfloat16（含 `torch.autocast` 自动混合精度），并在内部以 float32 累加避免半精度下大 logit 溢出或 `0 × (-inf)` 产生 `NaN`。
- 标签超出范围时，只会报 `CUDA error: device-side assert triggered`，之后这个进程不能再用 GPU。设置环境变量 `MMCV_FOCAL_LOSS_CHECK=1` 再运行，会改为给出具体的标签值，但每次调用都要等待 GPU，只在排查问题时使用。
- 需要在 CPU 上计算时，`torchvision.ops.sigmoid_focal_loss` 与 sigmoid 版结果相同，它接收 one-hot 标签：`F.one_hot(target, C + 1)[:, :C].float()`。

### 归一化

#### SyncBatchNorm

训练需要 CUDA。多卡训练时跨卡统计均值和方差，适合每张卡只能放几张图的情况。使用前必须初始化进程组，通常由 `torchrun` 或 MMEngine 的训练器完成。下面用单进程演示：

```python
import torch
import torch.distributed as dist
from mmcv.ops import SyncBatchNorm

dist.init_process_group(
    'nccl', init_method='tcp://127.0.0.1:29533', rank=0, world_size=1)
bn = SyncBatchNorm(16).cuda()
print(bn(torch.rand(4, 16, 8, 8).cuda()).shape)  # torch.Size([4, 16, 8, 8])
dist.destroy_process_group()
```

- 配置里 `type='SyncBN'` 是 PyTorch 自带的 `torch.nn.SyncBatchNorm`，`type='MMSyncBN'` 才是这里的 `mmcv.ops.SyncBatchNorm`。没有特殊需要就用 `SyncBN`。
- 各卡的 batch 大小不同时，要设 `stats_mode='N'`，这样按全局总样本数统计均值、方差与反传梯度，结果与单卡全量 `nn.BatchNorm` / `torch.nn.SyncBatchNorm` 一致。默认的 `stats_mode='default'` 对各卡直接取平均，各卡 batch 不等时会有偏差。
- 支持 2D `(N, C)` 到高维张量输入，且已兼容下游 inplace 激活函数（如 `ConvModule(..., norm_cfg=dict(type='MMSyncBN'))` 默认的 `ReLU(inplace=True)`）。

### 把算子串起来

一个用到 DCNv2、RoIAlign 和 `batched_nms` 的小检测头：

```python
import torch
from torch import nn
from mmcv.cnn import ConvModule
from mmcv.ops import RoIAlign, batched_nms


class TinyRoIHead(nn.Module):

    def __init__(self, in_channels, num_classes):
        super().__init__()
        self.conv = ConvModule(
            in_channels,
            64,
            3,
            padding=1,
            conv_cfg=dict(type='DCNv2'),
            norm_cfg=dict(type='BN'))
        self.roi_align = RoIAlign((7, 7), spatial_scale=1 / 8, sampling_ratio=2)
        self.fc = nn.Linear(64 * 7 * 7, num_classes)

    def forward(self, feat, rois):
        roi_feat = self.roi_align(self.conv(feat), rois)
        return self.fc(roi_feat.flatten(1))


head = TinyRoIHead(in_channels=32, num_classes=3)
feat = torch.rand(2, 32, 32, 32)  # 两张 256×256 的图，步长为 8
rois = torch.tensor([[0., 10., 10., 80., 90.],
                     [0., 12., 12., 82., 92.],
                     [1., 40., 30., 200., 160.]])

# 训练
logits = head(feat, rois)
print(logits.shape)  # torch.Size([3, 3])
nn.functional.cross_entropy(logits, torch.tensor([0, 0, 2])).backward()

# 推理，对第 0 张图的框做 NMS
head.eval()
with torch.no_grad():
    scores, labels = head(feat, rois).softmax(dim=-1).max(dim=-1)
in_img = rois[:, 0] == 0
dets, keep = batched_nms(
    rois[in_img, 1:],
    scores[in_img],
    labels[in_img],
    dict(type='nms', iou_threshold=0.5),
    class_agnostic=True)
print(dets.shape)  # torch.Size([1, 5])，两个高度重叠的框只留下一个
```

### 导出 ONNX

PyTorch 有两套导出器：基于 TorchScript 的旧导出器（`dynamo=False`）和新的 dynamo 导出器（`dynamo=True`，从 torch 2.9 开始是默认值）。两者支持的算子不同，请显式写明 `dynamo`：

```python
import torch
from torch import nn
import onnxruntime as ort
from mmcv.cnn import ConvModule
from mmcv.ops import RoIAlign


class Head(nn.Module):

    def __init__(self):
        super().__init__()
        self.conv = ConvModule(16, 16, 3, padding=1, conv_cfg=dict(type='DCNv2'),
                               norm_cfg=dict(type='BN'))
        self.roi_align = RoIAlign((7, 7), spatial_scale=1 / 8, sampling_ratio=2)

    def forward(self, feat, rois):
        return self.roi_align(self.conv(feat), rois)


model = Head().eval()
feat = torch.rand(1, 16, 32, 32)
rois = torch.tensor([[0., 0., 0., 64., 64.]])
torch.onnx.export(
    model, (feat, rois),
    'head.onnx',
    input_names=['feat', 'rois'],
    output_names=['out'],
    dynamic_axes=dict(rois={0: 'num_rois'}, out={0: 'num_rois'}),
    opset_version=16,
    dynamo=False)

# 换一组框，与 PyTorch 的结果比较
rois = torch.tensor([[0., 8., 8., 72., 40.], [0., 0., 0., 128., 128.]])
session = ort.InferenceSession('head.onnx', providers=['CPUExecutionProvider'])
out = session.run(None, dict(feat=feat.numpy(), rois=rois.numpy()))[0]
with torch.no_grad():
    diff = (torch.from_numpy(out) - model(feat, rois)).abs().max()
print(out.shape, bool(diff < 1e-4))  # (2, 16, 7, 7) True
```

下表是导出后用 onnxruntime 与 PyTorch 对比的结果，“√”表示能导出且结果一致：

| 算子                                                                                | `dynamo=False`       | `dynamo=True`                      |
| ----------------------------------------------------------------------------------- | -------------------- | ---------------------------------- |
| RoIAlign                                                                            | √（opset 11 及以上） | 只有 `use_torchvision=True` 时可以 |
| DCNv1、DCNv2                                                                        | √（opset 16 及以上） | √                                  |
| SAConv2d、PSAMask、CrissCrossAttention、MultiScaleDeformableAttention、point_sample | √                    | √                                  |
| SimpleRoIAlign                                                                      | √                    | 不支持                             |
| nms、batched_nms、bbox_overlaps、CornerPool                                         | 不支持               | 不支持                             |

- 模型里需要 NMS 时，用 `torchvision.ops.nms` 代替，两套导出器都支持。
- 旧导出器会把 CARAFE、MaskedConv2d、DeformRoIPool、`soft_nms` 导出成 `mmcv` 域的自定义节点，标准的 onnxruntime 不能运行。
- 旧导出器会把 RoIPool 导出成标准的 `MaxRoiPool` 节点，但 onnxruntime 算出的结果与 PyTorch 不一致，需要导出时请改用 RoIAlign。
- DCN 默认导出成一组 `GridSample` 等标准节点。设置 `mmcv.ops.deform_conv.ONNX_EXPORT_MODE = 'deform_conv'` 后，会导出成一个标准的 `DeformConv` 节点，需要 `dynamo=False`、opset 19 及以上，以及支持该节点的推理引擎（onnxruntime 1.23.2 不支持，1.27.0 支持）。

### torch.compile

所有算子都可以用在 `torch.compile` 编译的模型里：

```python
import torch
from mmcv.cnn import ConvModule
import mmcv.ops  # 注册 DCNv2

model = ConvModule(
    16, 16, 3, padding=1, conv_cfg=dict(type='DCNv2'), norm_cfg=dict(type='BN')).eval()
compiled = torch.compile(model, fullgraph=True, backend='aot_eager')
x = torch.rand(1, 16, 32, 32)
with torch.no_grad():
    print(torch.allclose(compiled(x), model(x), atol=1e-5))  # True
```

示例用 `aot_eager` 后端是为了不依赖 C++ 编译器，实际使用时去掉 `backend` 参数即可。

`fullgraph=True` 要求整个模型编译成一张图，有些算子做不到，去掉这个参数就能运行：

| `fullgraph=True`            | 算子                                                                                                                                                           |
| --------------------------- | -------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| 支持                        | DCNv1、DCNv2、SAConv2d、CornerPool、RoIAlign、RoIPool、DeformRoIPool、CARAFE、PSAMask、focal loss、SyncBatchNorm、bbox_overlaps、CrissCrossAttention、MergeCells |
| torch 2.13 支持，2.6 不支持 | nms、batched_nms、soft_nms                                                                                                                                     |
| 不支持                      | MultiScaleDeformableAttention、SimpleRoIAlign、nms_match、带 mask 的 MaskedConv2d                                                                              |

### 报错速查

涉及设备、RoI 格式和半精度的报错，完整说明见[设备与编译库](#设备与编译库)、[框与 RoI 的约定](#框与-roi-的约定)和[数据类型与混合精度](#数据类型与混合精度)。

| 报错信息                                                                 | 原因                                                                 | 处理                                                                     |
| ------------------------------------------------------------------------ | -------------------------------------------------------------------- | ------------------------------------------------------------------------ |
| `mmcv._ext is not available, so the compiled ops cannot run`             | 装的是 `mmcv-lite`；或者在仓库根目录下运行，导入了没有编译的源码目录 | 重新安装带算子的 mmcv；换一个目录运行                                    |
| `Cannot find None in registry under scope name mmengine`                 | `type` 对应的算子没有注册，或者名字写错                              | 先 `import mmcv.ops`，再检查 `type`                                      |
| `only has a CUDA kernel, but it got CPU tensors`                         | 这个算子只有 CUDA 实现                                               | 把模型和输入都移到 GPU                                                   |
| `this mmcv was built without CUDA`                                       | 安装的 mmcv 没有编译 CUDA 算子                                       | 安装 CUDA 版 wheel，或在有 `nvcc` 的环境里用 `FORCE_CUDA=1` 重新编译     |
| `must be on the same device`                                             | 同一次算子调用的输入张量不在同一设备上（如特征在 GPU、RoI 在 CPU）   | 检查每个输入和权重的 `.device`，统一移到同一张卡                         |
| `expected scalar type Half but found Float`                              | 混合精度下特征是 float16，而 RoI 是 float32                          | 传入 `feat.float()`（或对 `DeformRoIPoolPack` 关掉 autocast）            |
| `not implemented for 'BFloat16'`、`not implemented for 'Half'`           | 算子内核不支持这种半精度类型                                         | 在这一层关掉 autocast，并把输入转成 float32                              |
| `rois must be (idx, x1, y1, x2, y2)`                                     | 传入了 `(K, 4)` 的框                                                 | 在第一列加上图像序号                                                     |
| `modulated_deform_conv: invalid offset/mask/bias shape`                  | DCNv2 的 `offset`、`mask` 或 `bias` 形状与输入/输出不匹配            | 按输出空间尺寸与 `deform_groups` 核对通道数与高宽                        |
| `masked_conv2d: mask spatial size ... must match output size`            | `MaskedConv2d` 的 `mask` 高宽与卷积输出高宽不一致                    | 把 `mask` 调整为卷积输出的高宽（例如 `padding=0, k=3` 时为 `(H-2, W-2)`） |
| `carafe: group_size * kernel_size^2 must be at most 384`                 | CARAFE 核通道数超过 CUDA 共享内存缓冲区上限                          | 减小 `group_size` 或 `kernel_size`，或改用 `CARAFENaive`                 |
| `CUDA error: device-side assert triggered`（focal loss 之后）            | 标签超出类别范围                                                     | 设置 `MMCV_FOCAL_LOSS_CHECK=1` 查看具体的标签值                          |
| `Default process group has not been initialized`                         | 没有初始化进程组就创建了 `SyncBatchNorm`                             | 用 `torchrun` 或 MMEngine 启动；单卡训练改用 `BN`                        |
| `batch size must be divisible by im2col_step`                            | DCNv1 的 batch 大于 32 且不能被 32 整除                              | 调整 batch 大小，或设置合适的 `im2col_step`                              |
| `second derivatives (create_graph=True) are not implemented for this op` | 对不支持二阶导数的编译算子求高阶梯度                                 | 去掉 `create_graph=True`                                                 |
| `'gbk' codec can't decode byte`（调用 `torch.compile` 时）               | 中文版 Windows 上，部分版本的 torch 用系统编码读取自己的文件         | 设置环境变量 `PYTHONUTF8=1` 后重新启动 Python                            |

安装和编译阶段的问题见[常见问题](../faq.md)。

### 算子测试与 Bug 修复清单

本分支对 `mmcv.ops`、`mmcv.cnn` 与 `mmcv.transforms` 进行了逐算子源码审计、边界用例探测与回归测试，验证环境如下：

- **CPU 环境**：Windows x64，Python 3.13，PyTorch 2.13.0+cpu（本地全量单测 331 passed, 0 failed）。
- **GPU 环境**：Linux x64，NVIDIA GeForce RTX 2080 Ti（多卡），CUDA 12.1 / PyTorch 2.6.0+cu124（全量单测 510 passed，含双卡 NCCL `SyncBatchNorm` 测试与 45 项隔离进程边界/越界/精度复测，全部通过）。

#### 一、跨设备与内存安全

| 编号 | 涉及模块 / 算子 | 发现的问题与根因 | 修复方式 | 验证环境 |
| ---- | --- | --- | --- | --- |
| 1 | 全部编译算子（`bbox_overlaps`、`nms`、`roi_align`、`roi_pool`、`deform_roi_pool`、`carafe`、`focal_loss`、`masked_conv2d`、`deform_conv`、`modulated_deform_conv`、`ms_deform_attn`、`sync_bn`） | C++ 入口未校验多输入张量是否在同一设备；CPU/GPU 或跨卡混用会触发 `CUDA illegal memory access` 甚至直接段错误（SIGSEGV） | 在 `pytorch_cpp_helper.hpp` 新增 `CHECK_SAME_DEVICE` / `CHECK_SAME_DEVICE_OPT`，并在所有 C++ 入口与 `masked_conv.py` 统一校验，抛出清晰 `RuntimeError` | CPU + CUDA（单卡 / 双卡） |
| 2 | `bbox_overlaps`（CUDA） | `load_bbox<float>` 强制按 `float4` 加载，传入非 16 字节对齐的连续切片（如 `buf[1:17].view(4, 4)`）时触发 `CUDA error: misaligned address` | 检查指针 16 字节对齐，未对齐时自动回退标量读取（`bbox_overlaps_cuda_kernel.cuh`） | CUDA |
| 3 | `nms`（CUDA） | `nms_cuda_kernel.cuh` 中写入掩码步长误用 `gridDim.y` 而非总块数 `blocks`；当框数超过 `4096 × 64` 时跨块索引错乱并越界写显存 | 修正为 `dev_mask[cur_box_idx * blocks + col_start] = t` | CUDA |
| 4 | `modulated_deform_conv2d` | C++ 入口缺少形状校验，传入错误的 `offset` / `mask` / `bias` 形状或非法分组参数时不报错而越界读写内存 | 新增完整的 `modulated_deform_conv_shape_check` 与分组/步长校验，并去掉 Python 侧会隐式跨设备搬运的 `.type_as()` | CPU + CUDA |
| 5 | `MaskedConv2d` / `CARAFE`（CUDA） | ① `MaskedConv2d` 未检查 `mask` 与卷积输出高宽一致（如 `padding=0, k=3`），导致 GPU 越界写；② `CARAFE` 共享内存固定 384 通道但未校验 `group_size × kernel_size²`；③ `CARAFE` 在 `__syncthreads()` 之前提前 `return`，空间像素非 16 倍数时构成 CUDA 未定义行为 | ① 校验 `mask` 空间尺寸匹配 `(out_h, out_w)`；② `carafe_cuda.cu` 校验 `mask_channels <= 384`；③ 将越界 `return` 移至 `__syncthreads()` 之后 | CUDA |

#### 二、空输入与极端尺寸

| 编号 | 涉及模块 / 算子 | 发现的问题与根因 | 修复方式 | 验证环境 |
| ---- | --- | --- | --- | --- |
| 6 | `RoIAlign`、`RoIPool`、`DeformRoIPool`（CUDA） | `rois` 为空 `(0, 5)` 时向 CUDA 启动了 0 块网格，前向/反向报 `CUDA error: invalid configuration argument` | 在前向与反向入口增加 `numel() == 0` 早退，返回空输出或零梯度；`DeformRoIPool` 同步保护空 `offset` 指针 | CPU + CUDA |
| 7 | `CARAFE`、`CARAFENaive`、`PSAMask`（CUDA） | 空 batch（`N = 0`）触发 0 块 CUDA 网格错误；`PSAMask` 同时误将总线程数 `nthreads` 当作 grid 维度启动且缺少 `CUDAGuard` 与错误检查 | 增加空张量早退；修正 `PSAMask` 为标准 `<<<GET_BLOCKS(nthreads), THREADS_PER_BLOCK>>>` 启动并补齐 `CUDAGuard` 与 `AT_CUDA_CHECK` | CPU + CUDA |
| 8 | `MultiScaleDeformableAttention`（CUDA） | 空 batch（`N = 0`）导致 `batch % 0` 整数除零（SIGFPE 崩溃），空查询（`Lq = 0`）导致无效 CUDA 网格；内部 CUDA 错误仅 `printf` 吞掉未抛异常 | 在 `ms_deform_attn.cpp` 增加空 batch/查询早退，修正 `TORCH_CHECK` 格式化字符串，并将 `printf` 替换为 `AT_CUDA_CHECK` | CUDA |
| 9 | `DeformConv2d` / `ModulatedDeformConv2d` | 空 batch（`N = 0`）在 Python `_prepare` 中触发 `ZeroDivisionError`，C++ 中出现 `step == 0` | 保护 `N == 0` 路径直接跳过 `im2col_step` 除法并返回正确形状的零张量 | CPU + CUDA |
| 10 | `masked_im2col_forward` / `masked_col2im_forward` | 直接调用注册算子且 `mask_h_idx` 为空时启动 0 块 CUDA 网格报错 | 在 `masked_conv2d.cpp` 增加 `mask_h_idx.numel() == 0` 早退 | CUDA |
| 11 | `SimpleRoIAlign` | `rois` 为空 `(0, 5)` 时 `torch.cat([])` 报错；`rois` 图像序号越界时静默漏框或报错不明 | 增加空 `rois` 路径（保留梯度图）、校验图像序号范围并修正 `__repr__` 缺失的右括号 | CPU + CUDA |
| 12 | `MergeCells`（`BaseMergeCell._resize`） | 用元组比较 `x.shape[-2:] < size` 判断上/下采样，当高宽一个放大一个缩小时（如 `(16, 8) → (8, 16)`）误走下采样并填充 50% 零值 | 改为按维度判断 `x.shape[-2] <= size[-2] or x.shape[-1] <= size[-1]` | CPU + CUDA |

#### 三、数值精度、NaN 与自动求导

| 编号 | 涉及模块 / 算子 | 发现的问题与根因 | 修复方式 | 验证环境 |
| ---- | --- | --- | --- | --- |
| 13 | `bbox_overlaps`（CUDA） | ① 零面积框出现 `0 / 0 = NaN`（CPU 返回 `0`）；② `float` / `double` 核误用单精度 `fmaxf`/`fminf`，截断 `float64` 精度并吞掉 `NaN`；③ `__half` 核同样缺少零面积保护与 NaN 传播 | 实现模板化 `nan_max`/`nan_min` 与 `__half_max`/`__half_min`，并在 `baseS == 0` 时返回 `0`（与 CPU 完全一致） | CPU + CUDA |
| 14 | `nms` / `soft_nms` / `nms_match`（CPU） | 零面积框计算 `inter / (area1 + area2 - inter)` 产生 `0 / 0 = NaN`，导致高斯 SoftNMS 分数变成 `NaN` | 在 `cpu/nms.cpp` 保护分母 `ovr = (union_area > 0) ? inter / union_area : 0` | CPU + CUDA |
| 15 | `RoIAlign`（CPU / CUDA） | `pool_mode='max'` 初始化最大值为 `-10000`（CPU）或 `-FLT_MAX`（CUDA），导致小于 `-10000` 的特征值被截断，且零面积框在 `sampling_ratio=0` 时输出 `-10000` / `-3.4e38` | 改用 `max_flag` 标记首采样点，无采样点时输出 `0`，并在反向传播保护 `count = max(..., 1)` | CPU + CUDA |
| 16 | `RoIPool`（CUDA） | 畸形框（`x2 < x1` 或 `y2 < y1`）的 `argmax` 缓冲区默认初始化为 `0`，导致反向传播把梯度错误泄漏到特征图 `(0, 0)` 像素 | `argmax` 改为初始化为 `-1`，空 bin 显式写 `output = 0, argmax = -1` | CUDA |
| 17 | `softmax_focal_loss`（CUDA / AMP） | 在 `torch.autocast('cuda', dtype=torch.float16)` 下 `exp()` 被提升为 float32 而 `input` 为 float16，C++ 内核 `data_ptr<scalar_t>()` 报错 | 在 Python 侧对 `half` / `bfloat16` 统一走 float32 计算并在 C++ 侧将 `softmax` 转回 `input.scalar_type()` | CUDA |
| 18 | `sigmoid_focal_loss` / `softmax_focal_loss`（CUDA） | ① fp16 下大 logit（如 `±20`）在无分支乘法中出现 `0 × (-inf) = NaN`；② `softmax_focal_loss` 在 `gamma=0` 且 `pred=1` 时反向出现 `0 × inf = NaN` | 内核改为以 `acc_t`（`double`/`float`）高精度累加，按 `t == c` 分支消除 `0 × (-inf)`，并保护 `g == 0 \|\| pred >= 1` | CUDA |
| 19 | `softmax_focal_loss` 二阶导数 | `create_graph=True` 时二阶反向未抛异常，而是静默算出错误的 Hessian | 反向挂载不可微锚点 `_NotDifferentiableSoftmaxBackward`，二次求导时统一抛出 `NotImplementedError` | CUDA |
| 20 | `DeformConv2d` / `ModulatedDeformConv2d`（CPU） | CPU 内核混用 C 风格 `abs()` / `floorf()`，对 `double` 类型存在截断风险 | 统一改用 `std::abs` 与 `std::floor` | CPU |

#### 四、多卡分布式、功能语义与框架兼容

| 编号 | 涉及模块 / 算子 | 发现的问题与根因 | 修复方式 | 验证环境 |
| ---- | --- | --- | --- | --- |
| 21 | `SyncBatchNorm`（`MMSyncBN`） | ① 多卡 `stats_mode='N'` 且各卡 batch 不等时，反传仍按单卡 `batch_size` 归一化且 `running_var` 用本地估算值，导致输入梯度误差高达 `0.156`、各卡 `running_var` 不一致；② `Function.forward` 返回内部视图，接 `ReLU(inplace=True)` 报错；③ 2D `(N, C)` 输入在 `flatten(start_dim=2)` 报错 | ① 按全局总样本数 `total_batch * L` 更新 `running_var`，并在反传以 `batch_size / total_batch` 缩放 `gw_data`/`gb_data`（双卡 NCCL 与全量 `nn.BatchNorm2d` 误差 `< 1e-6`）；② 使用 `_to_3d` 在 `Function.apply` 外视图还原，零拷贝兼容 inplace 激活与 2D/空 batch 输入 | CPU + 双卡 CUDA NCCL |
| 22 | `batched_nms` | ① 负坐标框会导致不同类别加偏移后重叠误删；② 当框数 `>= split_thr` 时进入逐类循环，忽略了 `class_agnostic=True` | ① 按 `max_coordinate - min_coordinate + 1 + offset` 计算偏移量；② `class_agnostic=True` 时跳过逐类分支 | CPU + CUDA |
| 23 | `SimpleRoIAlign` | 未按图像序号排序的 `rois` 输出顺序错乱；fp16 特征配合 fp32 `rois` 报类型不匹配 | 记录每组 `inds` 并通过 `torch.argsort` 还原原始顺序；采样坐标自动转至 `feat.dtype` | CPU + CUDA + ONNX |
| 24 | `PSAMask`（CUDA） | CUDA 分发宏仅支持 `float32`/`float64`，不支持 `float16`/`bfloat16` | 改用 `AT_DISPATCH_FLOATING_TYPES_AND2(at::kHalf, at::kBFloat16, ...)` 原生支持半精度前向与反向 | CUDA |
| 25 | `SAConv2d` / `CornerPool` | ① `SAConv2d.forward` 原地修改 `self.padding`/`self.dilation`，若前向抛异常会破坏模块状态，且与 `CornerPool` 均在 `forward` 内调用 `digit_version()` 导致 PyTorch 2.6 `torch.compile(fullgraph=True)` 断图；② `SAConv2d(use_deform=True)` 未校验 `kernel_size == (3, 3)` | ① 移除 `forward` 内属性修改与版本判断，移至模块初始化/加载阶段（现已通过 PyTorch 2.6 CUDA `fullgraph=True`）；② 构造时校验 `kernel_size == (3, 3)` | CPU + CUDA |
| 26 | `fuse_conv_bn` / `ResNet` / `VGG` | ① `ResNet` Bottleneck 子模块注册顺序与 `forward` 不一致，导致 50/101/152 层融合错位；② `fuse_conv_bn` 误融合 `ConvWS`/`ConvAWS`/`SAC`、无视 `ConvModule.order`、未处理 `affine=False` / `track_running_stats=False` 及中间层；③ `ResNet.train()` / `VGG.train()` 漏掉 `return self` 导致 `.eval()` 返回 `None` | 修正 Bottleneck 子模块注册顺序；重写 `fuse_conv_bn` 跳过不可融合卷积并精确处理 `ConvModule.order`、无仿射/无统计 BN 与中间层；补齐 `return self` | CPU + CUDA |
| 27 | `to_tensor` / `ImageToTensor` | 紧接 `RandomFlip` 后数组含负步长，`torch.from_numpy` 报 `At least one stride in the given numpy array is negative` | 在 `mmcv/transforms/formatting.py` 中检测 `any(s < 0 for s in data.strides)` 并调用 `np.ascontiguousarray` | CPU + CUDA |
