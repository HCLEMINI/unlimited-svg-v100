# 在 Windows 11 + Tesla V100 16GB 上运行 Unlimited-SVG

[English](README_en.md)

在 **Windows 11** 上用 **Tesla V100 16GB** 运行 [baidu/Unlimited-SVG](https://github.com/baidu/Unlimited-SVG)，
这是一个把图片重绘成可编辑 SVG 矢量图的多模态模型，基于 DeepSeek-OCR 构建。官方只支持 x86-64 Linux 加支持 BF16 的 NVIDIA 显卡，Windows 和 V100 都不在支持范围内。本仓库提供一整套修正和加速补丁，让它在这套硬件上跑起来，并且解码速度比官方 Transformers 路径快 **2.1 倍**。

![左为原图，右为生成的 SVG](docs/maid_compare.png)

*两张插画，左边是原图，右边是用 `--graph` 生成的 SVG。两边都是 2048×2048 正方形：非正方形的原图先按推理时的同样方式补灰边，这样比例一致，没有任何一边被拉伸。上排：17,411 个词元，312 秒，每秒 56 词元，SVG 共 42,700 字符。下排：12,515 个词元，195 秒，每秒 64 词元，SVG 共 29,500 字符。均为贪婪解码，不加温度。线条、头发高光、蕾丝褶边和围裙上的鲸鱼都被重绘出来；裙摆的金色刺绣和上图围裙上的图案被简化掉了。*

## 文件说明

| 文件 | 用途 |
|---|---|
| `convert_fp16_shards.py` | 把 BF16 权重转成带 safetensors 元数据的 FP16 分片 |
| `patch_model.py` | 把模型远程代码里硬编码的 `bfloat16` 改成 `float16` |
| `infer_svg.py` | 推理入口，命令行运行，带浏览器实时对比预览 |
| `runtime_accel.py` | `--fast`：SDPA 注意力、原地写入的 KV 缓存、无 CPU 同步的专家层 |
| `graph_decode.py` | `--graph`：把解码步录成 CUDA 图回放，缓存按 256 词元分桶；采样时坐标和分组名保持贪婪 |
| `preview_server.py` | 本地网页：原图与 SVG 并排或滑动对比 |
| `probe_gpu.py` | 在信任显卡之前先检查 SDPA 后端行为 |
| `download_wheel.ps1` | 分块并行下载 2.4 GB 的 CUDA 版 torch 轮子 |
| `show_result.py` | 为已跑完的结果重新打开对比页面 |

`examples/` 有一张合成测试图和两张卡通插画（`maid_chibi_v.jpg`、`maid_chibi.jpg`），各自附带 SVG 输出和渲染图。`docs/` 有对比图和预览页截图。

## 官方路径在 V100 上为什么跑不通

1. **V100 没有原生 BF16。** V100 是 Volta 架构，计算能力 7.0；BF16 计算要从计算能力 8.0 开始才有。官方权重是 BF16，远程代码在推理路径上有五处用 `torch.bfloat16` 转换输入。本仓库全部转成 FP16。
2. **权重文件没有 safetensors 元数据。** 整个 6.7 GB 是单个文件，缺少 `__metadata__` 块，`transformers==4.46.3` 拒绝按分片直接加载。官方脚本的退路是把整个 state_dict 读进主机内存，峰值约 13 GB。`convert_fp16_shards.py` 逐张量流式处理，写成四个约 1.6 GB 的分片，每片带 `{"format": "pt"}` 并生成索引文件，低内存加载路径就能用了。
3. **FlashAttention 不是障碍。** 官方 Transformers 示例本来就用 eager 注意力，`flash-attn` 是可选导入。这里什么都不用做，但值得说明，因为网上流传的说法是反的。
4. **torch 2.11 起不再支持 Volta。** 请停留在 `torch==2.6.0` 的 `cu124` 构建。`torch.cuda.is_bf16_supported()` 在 V100 上返回 `True`，那是 PyTorch 的模拟标记，不是真的 BF16 硬件，不要据此改回 bf16。

## 安装

```powershell
# 1. Python 3.12 环境
uv venv .venv --python 3.12

# 2. torch 2.6.0 + cu124。cu124 轮子有 2.4 GB，国内单连接下载 download.pytorch.org
#    只有约 1.8 MB/s，用分块下载脚本能到 4 到 8 MB/s
pwsh -File download_wheel.ps1 -OutFile torch-2.6.0+cu124-cp312-cp312-win_amd64.whl
curl.exe -L -o torchvision-0.21.0+cu124-cp312-cp312-win_amd64.whl `
  https://download.pytorch.org/whl/cu124/torchvision-0.21.0%2Bcu124-cp312-cp312-win_amd64.whl
uv pip install --python .venv\Scripts\python.exe torch-2.6.0+cu124-cp312-cp312-win_amd64.whl torchvision-0.21.0+cu124-cp312-cp312-win_amd64.whl

# 3. 其余依赖，版本与官方 README 一致
uv pip install --python .venv\Scripts\python.exe transformers==4.46.3 tokenizers==0.20.3 `
  safetensors==0.8.0 pillow==13.0.0 einops==0.8.2 addict==2.4.0 easydict==1.14 `
  accelerate==1.16.0 requests==2.34.2 huggingface_hub==0.36.0

# 4. 从 Hugging Face 或 ModelScope 下载权重：
#    model-00001-of-000001.safetensors（6,672,547,088 字节，
#    sha256 50b172bc0f6537cb5c941f3fd0e449e0a96758f2dafde79d42799c648f818cdc）
#    以及 config.json、configuration*.py、conversation.py、deepencoder.py、
#    modeling_*.py、processor_config.json、special_tokens_map.json、
#    tokenizer.json、tokenizer_config.json

# 5. 转换并修补到同一个模型目录
python convert_fp16_shards.py --raw <raw>/model-00001-of-000001.safetensors --out models/Unlimited-SVG-fp16
python patch_model.py --raw <raw> --out models/Unlimited-SVG-fp16

# 6. 检查显卡
python probe_gpu.py
```

设置环境变量 `UNLIMITED_SVG_MODEL_DIR` 指向模型目录，或者每次运行时传 `--model-dir`。在 PowerShell 里这样设成永久的用户级变量，之后新开的终端都能直接用 `.\run_svg.bat`：

```powershell
[Environment]::SetEnvironmentVariable('UNLIMITED_SVG_MODEL_DIR', 'D:\models\Unlimited-SVG-fp16', 'User')
```

## 运行

```powershell
.\run_svg.bat image.png --graph                      # 图表、CAD、线稿：贪婪解码，推荐
.\run_svg.bat image.png --graph --temperature 0.6    # 插画、照片：采样，细节更多，多跑几个种子挑最好的
.\run_svg.bat image.png --graph --temperature 0.6 --seed 3    # 复现某一次的结果
.\run_svg.bat image.png --fast                       # 不用 CUDA 图
.\run_svg.bat image.png                              # 官方原路径，用于对比
```

浏览器会自动打开 `http://127.0.0.1:8765/`，左边是原图，右边是正在逐步绘制的 SVG。右上角按钮切换到滑动模式，可以拖动分界线逐像素对照。终端每 50 个词元打印一行进度。

温度的使用沿用官方 README 的建议：图表和 CAD 图纸保持 0，照片用 0.5 到 0.8。对杂物多的照片用贪婪解码容易陷入重复循环，把 30,000 词元的额度耗光。采样的结果取决于随机种子，每次运行随机取一个并打印在终端，同一张图跑几次会得到不同结果；要复现某一次，把打印的 `--seed` 值原样传回去。温度高了细节更好却容易画不完整的原因，以及 `--graph` 路径的处理办法，见下文「采样」一节。

## 速度

在 Tesla V100-SXM2-16GB、Windows 11、torch 2.6.0+cu124、FP16 下实测。

| 模式 | 351 词元的合成图 | 1.2 万到 1.8 万词元的插画或照片 |
|---|---|---|
| 官方 `infer_hf.py` 路径 | 31.9 词元/秒 | 约 28 词元/秒 |
| `--fast` | 52.1 词元/秒 | 未测 |
| `--graph` | 67.7 词元/秒 | 54 到 64 词元/秒 |

预填充阶段（视觉编码加提示词）固定约 22 秒，这部分没有加速。

上下文越长速度越慢：5000 词元时每秒 78，15000 词元时每秒 58。原因是每一步解码要读更长的 KV 缓存，属于正常现象。

### `--fast` 做了什么

对单个解码步做计时剖析，发现每个算子都很快：注意力 0.7 到 1.7 毫秒，专家层 0.6 到 0.7 毫秒，输出层 0.45 毫秒，但整步要 18 到 34 毫秒。时间花在 Python 调度和内核启动上，不是花在计算上。`--fast` 去掉其中最重的几项：

- **SDPA 注意力。** 把手写的 LlamaAttention 前向换成 `scaled_dot_product_attention`。V100 上这会用显存高效后端，实测 16384×16384 的加性掩码只增加约 30 MB 峰值显存。
- **原地写入的 KV 缓存。** `AppendCache` 预分配一次 K/V，原地写入，不再每步用 `torch.cat` 拼接整个 `DynamicCache`。
- **无 CPU 同步的专家层。** 批大小为 1 时，原始循环每层遍历全部 64 个专家，还把分配情况拷回 CPU。`--fast` 只算被选中的 6 个专家，合并成一次批量矩阵乘，分配全程留在显卡上。

### `--graph` 多做了什么

把整个解码步录成 CUDA 图，之后每步只回放一次。回放本身每步 8.75 毫秒，主机侧开销约 0.25 毫秒，其余是真实的内存读取。实现处理的几个约束：

- 图会固化 KV 缓存的长度，所以缓存按 256 个词元分桶，到桶边界重新捕获，每次约 145 毫秒。
- 捕获区域内不能有 CPU 同步：专家选择按编号 gather 预先堆叠好的权重，下一个词元在显卡上采样。
- K/V 写入用 `index_copy_` 配合张量位置，这样回放时写入槽位可以变。
- 最后一层之后还有一个 RMSNorm，必须在图内。漏掉它时前 12 个词元仍然正确，第 13 个才翻转。

### 上限在哪里

图内专家层每层 0.29 毫秒，输出层每步 0.47 毫秒。每步读取约 1 GB 权重，V100 显存带宽约 900 GB/s，理论下限约 1.1 毫秒，实际 8.75 毫秒。差距来自每个专家的矩阵乘形状都是 `[1×1280] @ [1280×896]`，这种形状在 Volta 上跑不满显存带宽。试过融合 q/k/v 投影和融合 gate/up 投影，在图里反而略慢。再往上需要配草稿模型做推测解码，超出本仓库范围。

## 采样：温度高了细节好，为什么画不完整

对插画和照片，贪婪解码的结果往往偏平：脸没有表情，蕾丝和刺绣被省略。加温度采样后细节明显变多，但经常画不完整。用同一张插画做了一组实验，两种现象都找到了原因，也找到了改法。

![上排从左到右：原图、贪婪解码、普通采样；下排从左到右：跑偏的普通采样、几何保持贪婪的采样两个种子](docs/sampling_compare.png)

*上排从左到右：原图；贪婪解码，完整但细节平；普通采样，温度 0.3，细节变多，但人物被放大，脚被挤出画面下沿。下排从左到右：普通采样，温度 0.6，抽中了“漫画分格”结构，在头发上画出一堆格线；几何保持贪婪的采样，温度 0.6，种子 2；同样设置，种子 3。后两张用的参数是 `--temperature 0.6 --geo-temp 0 --min-p 0.1`，生成时还没有把分组名纳入贪婪处理。*

### 原因一：坐标噪声一路累积

一份正常的 SVG 里 40% 的词元是数字，其中 85% 是路径坐标。普通温度采样对所有词元一视同仁，每个坐标都带着噪声被抽出来。模型又是从上往下逐笔画的，脸的位置取决于已经画出来的头发，裙子的位置取决于脸，所以头顶轮廓一开始偏大一点，越往下偏得越多。实验里贪婪版的人物纵向占 63 到 937，上下都留边；采样版占 0 到 999，顶满画面。`legs`、`feet` 这些分组其实都画了，只是落在画面之外。

### 原因二：结构跑偏

温度到 0.5 以上，输出里开始出现 `page-background`、`panel-1-frame`、`speech-bubbles-and-captions` 这类分组名，而原图是一张单独的插画，没有分格也没有对话气泡。这是训练数据里的漫画页模式在高温下成了有竞争力的备选。模型一旦写出 `panel-1-characters`，后面就会真的去画格线，结尾再补一个空的气泡分组。这一类靠采样参数挡不住，只能换种子。

### 这不是加速补丁造成的

用官方原始路径，不加 `--fast` 和 `--graph`，同样的温度 0.6 跑同一张图，输出里同样出现 `panel-1` 和空分组。两条路径在第 93 个字符因为一个势均力敌的采样点分开，之后各走各的，失败方式相同。贪婪解码下 `--graph` 与 `generate()` 逐词元一致。算子只决定快慢，不决定这个问题。

### 改法：几何保持贪婪

把词元分两类处理：`d`、`x`、`y`、`cx`、`cy`、`r` 这些几何属性里的数字，以及 `id` 里的分组名，用贪婪解码；其余词元照常采样。这样“要不要再加一笔高光”仍然是采样的选择，细节保留；坐标不再有噪声，画面不再跑。要画几个数字仍然由采样决定，只是每个数字取概率最高的那个。实现靠一个逐词元跟踪当前属性的跟踪器，在一份 17,410 个词元的真实输出上逐个核对，6,888 个数字词元无一错判。`--graph` 配合 `--temperature` 时默认开启，`--geo-temp` 可以改成别的温度，设成与 `--temperature` 相同就退回普通采样。`--min-p` 可以截掉概率低于最高值某个比例的词元，实验里它挡不住结构跑偏，默认不开。

同一张图、温度 0.6 的统计：

| 版本 | 次数 | 人物完整在画面内 | 效果可接受 |
|---|---|---|---|
| 普通采样，各自独立的随机序列 | 3 | 2 | 2 |
| 普通采样，同一条随机序列，温度 0.3 到 0.8 | 5 | 0 | 0 |
| 几何保持贪婪 | 7 | 7 | 5 |

最后一种的两次失败是一次脸没画出来、一次整体结构错乱，都属于种子问题。所以同一张图值得跑两三个种子挑最好的，一次约 4 分钟。

### 随机种子

`--temperature` 大于 0 时每次运行随机取一个种子并打印。早期版本没有设种子，每次运行都是同一条随机序列，同一温度的结果完全相同，不同温度之间也高度相关，上表第二行就是这种情况，现已修正。

## 正确性说明

- `--fast` 配 `--moe-variant loop` 与官方路径逐字节一致。
- `--fast`（bmm）和 `--graph` 与官方路径有 FP16 舍入差异，来自 SDPA 和 bmm 内核：合成图上有一个坐标偏 1 像素；长文本生成中偶尔会翻转一个贪心词元，之后内容分叉，但输出仍是合法 SVG。
- `--graph` 在合成图上与 `generate()` 逐词元比对一致，并跑过两次 1.5 万到 1.8 万词元的照片生成，跨约 60 个桶边界无错。
- 几何保持贪婪的采样在合成图上圆的坐标与贪婪版完全一致，说明几何部分确实回到了贪婪，结构词元仍然采样。
- 采样结果取决于随机种子，同一张图不同种子的质量有差别，个别种子会出现脸没画出来或结构错乱，换种子即可。
- 如果 `torch.cuda.is_available()` 返回 `False`，显卡可能处于 TCC 模式。有报告称在 Windows 上把 Tesla 卡切到 WDDM 会导致某些机器启动循环，改之前先确认自己的驱动配置。

## 已知限制

- 模型加载后占 6.3 GB 显存，长文本生成峰值约 14 GB。16 GB 够用，12 GB 不够。
- 非正方形图片会先补灰边成 2048 正方形再送入模型，SVG 覆盖的也是这个正方形。预览页对原图做同样的补边，两边才能对齐。
- 仅支持 Windows。Linux 配新显卡请用官方脚本。
- `--geo-temp` 只在 `--graph` 路径有效。官方原路径和单独的 `--fast` 没有这个处理，采样时仍会出现人物放大出界。
- 模型只学过 `<image> SVG:` 这一种提示词，输入一张图、输出一份完整的 SVG，不支持用文字指令修改已生成的 SVG。实测在提示词后面加修改指令，三种写法都失败：英文指令让输出从第一个词元起变成重复的废字符，直到耗光词元额度；中文指令，以及把现有 SVG 原文连同指令一起喂回去，输出都变成 DeepSeek-OCR 式的方框坐标而不是 SVG。`--prompt` 参数只供实验，正常使用不要改。

## 许可

模型及权重由百度以 MIT 许可发布。本仓库代码按同一许可提供，不附带任何担保。
