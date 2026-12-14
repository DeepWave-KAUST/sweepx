---
title: 中文简介
seo_title: "sweepx 中文简介：可微分地震波动方程正演与全波形反演工具包"
description: sweepx 是开源的可微分正演与反演工具包，用于地震波动方程正演、偏移和全波形反演，支持 PyTorch、JAX 和原生 CUDA 后端，模型梯度由自动微分得到。
template: zh.html
hide:
  - navigation
  - toc
---

<!-- The Chinese landing page: one page, not a translation of the docs, which
     stay English. The WeChat articles link here. Keep the two code blocks
     running on the latest sweep-solver release. -->

## 安装 {#install}

```bash
pip install sweepx -i https://pypi.tuna.tsinghua.edu.cn/simple
```

- 一条命令装好求解器 sweep-solver（导入名 `sweep`）和工具模块 `sweepx`。
- Python 3.10 及以上。wheel 自带预编译的 CUDA 核心，装完即可使用 `impl='c'`，不用编译。
- 没有 NVIDIA GPU 也能运行：CPU，或 Mac 的 Apple GPU（MPS）。
- 也可以用阿里云镜像：`-i https://mirrors.aliyun.com/pypi/simple/`。

## 正演和梯度 {#gradient}

两层速度模型，一炮正演，再对速度求梯度：

```python
import numpy as np, torch
from sweep.equations import Acoustic
from sweep.propagator.torch import PropTorch
from sweep.signal import ricker

dev = "cuda" if torch.cuda.is_available() else "cpu"

# 两层模型，网格间距 10 m
vp = torch.full((100, 100), 1500.0, device=dev)
vp[50:] = 2000.0

prop = PropTorch(Acoustic(spatial_order=8, device=dev),
                 shape=(100, 100), device=dev,
                 dh=10.0, dt=2e-3)

# 子波、震源和检波器（网格坐标 x, z）
wave = ricker(np.arange(0, 1.5, 2e-3) - 0.1, f=8)
src = np.array([[50, 2]])
rec = np.array([[[ix, 2] for ix in range(10, 90)]])

vp.requires_grad_(True)
# 正演，得到炮集
d = prop(wave, src, rec, models=[vp])
# 求梯度，结果在 vp.grad
d.pow(2).sum().backward()
```

`PropTorch` 的每次调用都是 PyTorch 自动微分图里的一个节点，反演就是普通的 PyTorch 优化循环。

## 写出方程，就能求梯度 {#symbolic}

`sweep.symbolic` 把用符号写出的偏微分方程变成求解器，梯度由自动微分得到，不用写伴随代码。用它写同一个声波方程（接上一段）：

```python
from sweep.symbolic import PDE, Eq, Field, Model, laplace

c = Model("vp")
p = Field("p", source=True, receiver=True)
eq = Eq(p.dt2, c**2 * laplace(p))
Wave = PDE([eq], name="Wave").build(ndim=2)

# 用法和内置方程相同
prop = PropTorch(Wave(), shape=(100, 100), device=dev,
                 dh=10.0, dt=2e-3)
d = prop(wave, src, rec, models=[vp])
```

求梯度的写法和上一段相同。[示例](../solver/examples/symbolic/index.md)里有 17 个 notebook，从声波一直写到雷达（Maxwell 方程）、浅水波和磁流体。

## 让 AI 编程助手来写 {#ai}

```bash
sweepx skill install
```

把 sweepx 和 sweep-solver 的 Agent Skills 装进 Claude Code 或 Codex（自动识别已安装的助手）。助手按文档中的接口和任务格式写代码和 YAML 配置。

## 包含什么 {#modules}

<section class="sweep-features-3">
  <a class="sweep-features-3__card" href="../solver/">
    <div class="sweep-features-3__tag">import sweep</div>
    <h3 class="sweep-features-3__title">sweep-solver</h3>
    <p class="sweep-features-3__desc">
      20 多种方程：声波、弹性、黏弹性、VTI/TTI 各向异性、DAS，另有谱元法。
      后端：PyTorch、JAX、原生 CUDA。
    </p>
    <span class="sweep-features-3__link">求解器文档 <span aria-hidden="true">→</span></span>
  </a>
  <a class="sweep-features-3__card" href="../sweepx/">
    <div class="sweep-features-3__tag">import sweepx</div>
    <h3 class="sweep-features-3__title">sweepx</h3>
    <p class="sweep-features-3__desc">
      用 YAML 运行 FWI、LSRTM、RTM，支持多卡和实际数据。另有目标函数、
      优化器、神经网络参数化和 SEG-Y 读写等模块。
    </p>
    <span class="sweep-features-3__link">工具模块文档 <span aria-hidden="true">→</span></span>
  </a>
  <a class="sweep-features-3__card" href="../agent/">
    <div class="sweep-features-3__tag">import sweepx.agent</div>
    <h3 class="sweep-features-3__title">sweepx.agent</h3>
    <p class="sweep-features-3__desc">
      用自然语言驱动正演和反演，大模型在本地运行（Ollama、vLLM）。
    </p>
    <span class="sweep-features-3__link">智能体文档 <span aria-hidden="true">→</span></span>
  </a>
</section>

## 文档和示例 {#docs}

文档为英文。

- [快速上手](../solver/getting-started/quickstart.md)：五步完成第一次 FWI
- [安装](../solver/getting-started/installation.md)：Mac、多卡、从源码编译
- [示例 notebook](../solver/examples/index.md)：FWI、成像、各类方程、多卡
- [sweep.symbolic 指南](../solver/user-guide/symbolic.md)：自定义偏微分方程
- [AI 编程助手](../sweepx/agent-skills.md)：Agent Skills 的安装和用法
- 源码：[sweep](https://github.com/DeepWave-KAUST/sweep)、[sweepx](https://github.com/DeepWave-KAUST/sweepx)

## 中文资讯和反馈 {#contact}

- 微信公众号 **GeophyAI**：中文教程、案例和版本更新。
- 问题和需求：[匿名提交](https://wj.qq.com/s2/29019665/swgw/)（不用注册），或在 GitHub 提 issue。
