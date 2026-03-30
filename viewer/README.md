# WCSPH Viewer (Polyscope)

用于可视化 `data/wcsph`、`data/wcsph1`、`data/wcsph2` 中按帧存储的 `particles_XXXXX.ply` 粒子位置数据。

## 运行环境

你已有 conda 环境 `pinn` 且已安装 polyscope。

脚本还需要 `numpy`：

```powershell
conda activate pinn
conda install numpy
```

## 启动

在项目根目录执行：

```powershell
conda activate pinn
python viewer/render_wcsph.py --dataset wcsph
```

可选参数：

- `--dataset`: `wcsph` / `wcsph1` / `wcsph2`
- `--data-root`: 数据根目录（默认 `data`）
- `--start-frame`: 初始帧索引（默认 `0`）
- `--point-radius`: 点半径（默认 `0.002`）
- `--fps`: 播放初始 FPS（默认 `30`）
- `--cache-size`: 内存中最多缓存帧数（默认 `120`）
- `--prefetch-ahead`: 后台异步预取未来帧数（默认 `24`）

## 交互

- Dataset 下拉框：切换三组数据
- Frame 滑条：跳转到任意帧
- Prev / Next：逐帧前后
- Play：播放/暂停
- FPS 滑条：控制播放速度

## 说明

- 脚本内置了 PLY 解析，支持 ASCII / binary little endian / binary big endian。
- 若数据集目录不存在、为空或字段缺少 `x/y/z`，会给出明确错误信息。
- 渲染时优先从内存缓存取当前帧，后台线程会异步预取并在超出容量时按 LRU 淘汰旧帧。
