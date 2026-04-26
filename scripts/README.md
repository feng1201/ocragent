# DeepSeek-OCR 脚本使用说明（中文）

本说明文档总结了位于 `scripts/` 目录下的两个辅助脚本——`extract_visual_tokens.py` 与 `run_visual_tokens.py`——的设计思路、使用方法以及全部超参数含义，帮助你在不重复运行视觉编码器（SAM + CLIP）的情况下，复用同一张图片的视觉 token 进行多次推理。

---

## 1. 设计背景与工作原理

1. **官方推理逻辑**  
   DeepSeek-OCR 在推理时，会先通过 SAM、CLIP 与 MLP Projector 将图像转换为 1280 维的视觉 token，然后再与文本 token 拼接后交给 LLM。  
2. **问题**  
   同一张图片如果需要多次推理，每次都要跑一遍视觉编码器，耗时且消耗 GPU。  
3. **解决方案**  
   - `extract_visual_tokens.py`：复用官方的切图、归一化与视觉前向步骤，直接导出“视觉 token + 对应 mask + prompt token”等信息到 `.pt` 文件。  
   - `run_visual_tokens.py`：跳过图像加载/切图，只读取 `.pt` 文件中的视觉 token，将其缓存到模型内部，然后调用原始 `generate` 流程还原文本。
4. **实现细节**  
   - 在 `DeepseekOCRModel` 内部新增 `_cached_visual_tokens`。脚本在下一次 `forward` 前把预先计算好的视觉 token 填入该缓存，模型就会跳过 SAM/CLIP，直接用缓存替换 `<image>` 位置的嵌入。  
   - 整个流程保持与官方 LLM 推理步骤一致，因此输出文本与 `DeepSeek-OCR-hf/run_dpsk_ocr.py` 完全对齐。

---

## 2. 脚本清单与用途

| 脚本 | 作用 | 典型场景 |
| --- | --- | --- |
| `extract_visual_tokens.py` | 输入图片 + 提示词，产出 `.pt` 文件，包含视觉 token / 输入 token / mask / 视角信息等 | 首次处理某张图片 |
| `run_visual_tokens.py` | 读取 `.pt` 文件，直接生成文本，不再运行视觉编码器 | 多次复用同一视觉 token；批量回放 |

---

## 3. 环境准备

1. **虚拟环境**（示例）  
   ```bash
   cd /root/DeepSeek-OCR
   source .venv/bin/activate
   ```
2. **必要依赖**  
   - `torch` 2.6.0（CUDA 11.8）
   - `transformers`（支持 `trust_remote_code`）
   - `vllm`（可选，仅用于官方示例）
   - PIL、torchvision 等，已记录在 `requirements.txt`
3. **模型文件**  
   确保 `DeepSeek-OCR/` 目录下存在 `model-00001-of-000001.safetensors`、`tokenizer.json` 等原始文件，脚本会直接引用本地 repo。

---

## 4. `extract_visual_tokens.py` 使用指南

### 4.1 命令示例

```bash
python scripts/extract_visual_tokens.py \
  --model-path /root/DeepSeek-OCR/DeepSeek-OCR \
  --image /root/DeepSeek-OCR/testpicture.jpg \
  --output output/test_tokens.pt \
  --prompt "<image>\nFree OCR." \
  --save-metadata
```

### 4.2 参数说明

| 参数 | 默认值 | 说明 |
| --- | --- | --- |
| `--model-path` | （必填） | DeepSeek-OCR 模型所在目录或 Hugging Face ID。支持本地 repo。 |
| `--image` | （必填） | 输入图片路径。支持任何 PIL 可读取格式。 |
| `--prompt` | `<image>\nFree OCR.` | **必须**包含 `<image>` 占位符，当前版本仅支持单张图片。可换成 `<|grounding|>` 等自定义提示。 |
| `--output` | （必填） | `.pt` 输出路径，内容包含视觉 token、输入 ids、mask 等。 |
| `--base-size` | 1024 | 全局视角尺寸，对应 256 个视觉 token。若显存吃紧可降到 640。 |
| `--image-size` | 640 | 局部裁剪尺寸，与 `crop_mode` 配合使用。 |
| `--no-crop` | （默认裁剪） | 传入 `--no-crop` 可禁用动态裁剪，仅保留单视角。 |
| `--device` | 自动 | 默认为 `cuda` (可用时)，否则 `cpu`。 |
| `--dtype` | auto | 自动选择 `bfloat16`（GPU）或 `float32`（CPU）。也可固定为 `float16/float32`。 |
| `--save-metadata` | false | 若开启，会额外写出同名 `.json`，包含 token 数、prompt、图片路径等。 |

### 4.3 输出内容

`.pt` 文件为字典，核心键值：

- `visual_tokens`：形状 `[N, 1280]` 的视觉 token（`bfloat16`），此处示例 N = 783。  
- `input_ids`：包含 `<image>` 占位符的文本 token（`LongTensor`）。  
- `images_seq_mask`：与 `input_ids` 等长的布尔 mask，标记哪些位置属于视觉 token。  
- `images_spatial_crop`：记录裁剪网格（例如 `[5, 1]` 表示宽方向 5 块，高方向 1 块）。  
- `prompt`、`image_path`、`base_size`、`image_size` 等元信息。

---

## 5. `run_visual_tokens.py` 使用指南

### 5.1 命令示例

```bash
python scripts/run_visual_tokens.py \
  --model-path /root/DeepSeek-OCR/DeepSeek-OCR \
  --visual-token-file output/test_tokens.pt \
  --max-new-tokens 2048 \
  --temperature 0.0 \
  --print-output \
  --output-text output/test_tokens.txt
```

### 5.2 参数说明

| 参数 | 默认值 | 说明 |
| --- | --- | --- |
| `--model-path` | （必填） | 与提取阶段保持一致。 |
| `--visual-token-file` | （必填） | `extract_visual_tokens.py` 生成的 `.pt` 文件。 |
| `--max-new-tokens` | 2048 | 生成文本的最大长度。 |
| `--temperature` | 0.0 | 生成温度；与 `--do_sample=False` 组合时固定输出。需要采样时配合 `--top-p`。 |
| `--top-p` | 1.0 | Top-p nucleus sampling。 |
| `--stop-str` | `<｜end▁of▁sentence｜>` | 结尾截断字符串，保持与官方一致；如需原始输出可设为空字符串。 |
| `--output-text` | 空 | 若提供路径，则将文本结果写入文件。 |
| `--print-output` | false | 显示控制台输出。若未指定 `--output-text`，默认打印。 |
| `--device` | 自动 | 同上。 |
| `--dtype` | auto | 同上。 |
| `--save-metadata` | 空 | 指定 `.json` 路径可保存生成长度、视觉 token 数等信息。 |

### 5.3 运行流程

1. 读取 `.pt` 并校验 `visual_tokens` 与 `images_seq_mask` 的长度一致。  
2. 将视觉 token 缓存在模型的 `_cached_visual_tokens` 属性中。  
3. 调用 `generate`（仍然传入 `input_ids` 与 `images_seq_mask`，保证位置对应）。  
4. 模型内部检测到缓存后，自动跳过视觉编码器，直接把 token 填回 `<image>` 占位位置。  
5. 输出文本与官方脚本一致，可多次复用而不重新处理图片。

### 5.4 语义通信统计打印

每次生成后控制台会新增一行统计信息，例如：

```
[semantic stats] 视觉 token: 783, 文本 token: 144, 视觉 token 多 639 个，压缩比(visual/text): 5.43
```

- **视觉 token / 文本 token**：分别对应 `visual_tokens` 长度与生成文本 token 数。  
- **视觉 token 少/多 X 个**：表示选择传输视觉 token 相比传输文本 token 节省或增加的 token 数目。  
- **压缩比(visual/text)**：视觉 token 数 ÷ 文本 token 数。<1 代表视觉 token 更省带宽，>1 代表文本 token 更短，可据此评估语义通信收益。

---

## 6. A4 文档生成与语义通信评测

为了复现官方在 arXiv 文档上的设定，新增了两个辅助脚本：

- `text_to_image.py`：支持 A4 / Letter 纸张尺寸、自动分页，并可同时输出 PDF 与分页 PNG。命令示例：
  ```bash
  python scripts/text_to_image.py \
    --text-file /root/DeepSeek-OCR/test_demo.txt \
    --output output/test_demo_page.png \
    --pdf-output output/test_demo.pdf \
    --paper-size a4_portrait \
    --margin 120 \
    --font-size 40 \
    --line-spacing 18
  ```
  当文本太长时会生成 `test_demo_page_page2.png` 等多页图片。

- `story_semantic_eval.py`：端到端脚本，自动执行 `txt -> PDF/PNG -> 提取视觉 token -> 生成文本 -> 统计`。示例：
  ```bash
  python scripts/story_semantic_eval.py \
    --document-file /root/DeepSeek-OCR/test_demo.txt \
    --model-path /root/DeepSeek-OCR/DeepSeek-OCR \
    --paper-size a4_portrait \
    --image-output output/test_demo_page.png \
    --pdf-output output/test_demo.pdf \
    --prompt "<image>\nFree OCR." \
    --base-size 1024 \
    --image-size 1024 \
    --max-new-tokens 1500
  ```
  - 若传 `--prompt "<image>\n<|grounding|>Convert the document to markdown."` 会输出 `<|ref|>` 检测块，脚本会自动解析与清洗。
  - 默认会在 `output/document_page*.png` 下生成多张图片，并额外保存一个 PDF；视觉 token `.pt` 文件保存为包含 `pages` 列表的字典，识别文本会拼接所有分页结果。
  - 控制台会打印“视觉 token 数 / 文本 token 数 / 压缩比 / 归一化字符匹配度”，并自动裁剪复读段落、阻断 6-gram 循环。你可以通过调整 `--base-size` 与 `--max-new-tokens`，把文本/视觉 token 比控制在 5~10 倍区间。

---

## 7. 推荐工作流

1. **首次处理图片**
   - `extract_visual_tokens.py` 得到 `.pt` 与 `.json`（可选）。  
2. **多次复用**
   - `run_visual_tokens.py` 加载 `.pt` 重现文本。  
3. **调参建议**
   - 希望精确还原官方行为：`--base-size 1024`、`--image-size 640`、开启裁剪。  
   - 显存不足：适当降低 `--base-size` 或关闭裁剪。  
   - 需要采样：调整 `--temperature`、`--top-p` 并设置 `--stop-str ""` 获取完整输出。

---

## 8. 常见问题与排错

1. **报错 `Mismatch between visual token count`**  
   - `.pt` 文件可能与当前 prompt 不匹配（例如修改了 `<image>` 位置）。请确保 `run_visual_tokens.py` 不额外改 prompt。  
2. **输出全是 “Background by...”**  
   - 说明视觉 token 未正确写回。请确认 `.pt` 是用最新 `extract_visual_tokens.py` 生成，并使用新版脚本（包含 `_cached_visual_tokens` 逻辑）。  
3. **加载模型时报 `Unrecognized configuration class`**  
   - 本地加载需使用脚本自带的 `load_deepseek_model`，已内置在两个脚本中。若自行调用 `AutoModelForCausalLM`，记得传 `trust_remote_code=True` 或使用脚本。  
4. **需要多图片支持？**  
   - 当前脚本只处理单个 `<image>` 占位符。如果后续需要多图，可扩展 `prepare_inputs` 与缓存逻辑，使 `images_seq_mask` 与 `visual_tokens` 支持批量。

---

## 9. 附录：输出示例

- 输入：`testpicture.jpg`，提示词 `<image>\nFree OCR.`  
- `extract` 输出：`visual_tokens` 形状 `[783, 1280]`，`images_spatial_crop = [[5, 1]]`。  
- `run` 输出：
  > For a minute or two she stood looking at the house, and wondering what to do next, ...

---

如需进一步扩展（例如批量处理多个 `.pt`，或与 vLLM 集成），可在此 README 基础上自行补充脚本。欢迎根据项目需求调整。祝使用顺利！***

