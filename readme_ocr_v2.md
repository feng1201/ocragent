# DeepSeek-OCR V2 使用说明

这份文档对应当前仓库里已经跑通的新版 OCR / 语义通信流程，核心变化是：

1. 不再直接把 `txt` 粗糙地画成 `jpg`。
2. 改成 `txt / markdown -> 排版良好的 PDF -> 分页 PNG -> DeepSeek-OCR`。
3. 默认优先使用本地模型目录 `DeepSeek-OCR/`。
4. 已兼容一类常见的 RTX 消费级显卡运行问题，例如 `cuDNN Frontend error`。

如果你之前遇到过：

- JPG 排版很奇怪，导致识别率低
- `Downloading shards: 0%` 卡住不动
- `cuDNN Frontend error: No execution plans support the graph`

这份 V2 文档就是为这些问题整理的。

---

## 1. 当前推荐流程

新版推荐链路如下：

```text
TXT / Markdown 文档
    -> text_to_image.py
    -> 生成 PDF + 分页 PNG
    -> story_semantic_eval.py
    -> 提取视觉 token + OCR 解码 + 语义通信统计
```

其中：

- `PDF` 用来保证排版稳定
- `PNG` 用来作为 DeepSeek-OCR 的输入图像
- `story_semantic_eval.py` 会自动完成渲染、提取 token、生成文本、计算压缩比和匹配度

---

## 2. 关键脚本

### `scripts/text_to_image.py`

作用：

- 读取 `txt` 或 `md`
- 按真实像素宽度换行
- 自动分页
- 同时输出 `PDF` 和分页 `PNG`

相比旧版只按字符数折行的 `jpg` 方案，这个版本更适合论文、长文档、A4 页面。

### `scripts/story_semantic_eval.py`

作用：

- 读取原始文档
- 自动调用 `text_to_image.py`
- 对每页图片提取视觉 token
- 调用 DeepSeek-OCR 生成文本
- 输出语义通信统计

输出包括：

- `视觉 token 数`
- `文本 token 数`
- `压缩比 visual/text`
- `文本/视觉 倍数`
- `归一化字符匹配度`

### `scripts/extract_visual_tokens.py`

作用：

- 对单页图片提取视觉 token
- 保存为 `.pt`

适合单独调试某一页，或者重复复用视觉 token。

### `scripts/run_visual_tokens.py`

作用：

- 直接加载 `.pt`
- 跳过视觉编码
- 只做文本生成

### `scripts/runtime_utils.py`

作用：

- 在 GPU 环境下关闭不稳定的 `cuDNN SDPA` 路径
- 避免部分 RTX 40 系列机器上出现 attention 执行计划报错

### `scripts/watch_file_and_run.py`

作用：

- 监控大模型权重下载进度
- 记录百分比、速度、ETA
- 下载完成后自动运行指定命令

适合首次下载模型时使用。

---

## 3. 环境准备

建议先确认：

- Python 3.12
- CUDA 可用
- `torch` / `torchvision` 已安装
- 本仓库依赖已安装

安装依赖：

```bash
cd /root/DeepSeek-OCR
python -m pip install -r requirements.txt
python -m pip install PyMuPDF
```

如果你想检查 GPU：

```bash
python - <<'PY'
import torch
print(torch.__version__)
print("cuda_available =", torch.cuda.is_available())
if torch.cuda.is_available():
    print(torch.cuda.get_device_name(0))
PY
```

---

## 4. 模型目录要求

本地模型目录建议是：

`/root/DeepSeek-OCR/DeepSeek-OCR`

至少应包含这些文件：

```text
config.json
model.safetensors.index.json
model-00001-of-000001.safetensors
tokenizer.json
tokenizer_config.json
special_tokens_map.json
modeling_deepseekocr.py
modeling_deepseekv2.py
deepencoder.py
conversation.py
```

如果缺少真正的权重文件：

`model-00001-of-000001.safetensors`

脚本会无法正常推理。

---

## 5. 如果 Hugging Face 下载卡住

有些机器会卡在：

```text
Downloading shards:   0%|          | 0/1 [00:00<?, ?it/s]
```

这时不要误以为是 OCR 卡死。通常只是 Hugging Face 默认的大文件下载器不稳定。

更稳妥的做法是直接下载到本地模型目录：

```bash
cd /root/DeepSeek-OCR
wget -c --progress=dot:giga \
  "https://huggingface.co/deepseek-ai/DeepSeek-OCR/resolve/main/model-00001-of-000001.safetensors" \
  -O /root/DeepSeek-OCR/DeepSeek-OCR/model-00001-of-000001.safetensors
```

如果你想边下载边看进度，并在下载完成后自动运行评测，可以使用：

```bash
python scripts/watch_file_and_run.py \
  --download-file /root/DeepSeek-OCR/DeepSeek-OCR/model-00001-of-000001.safetensors \
  --expected-size 6672547120 \
  --progress-log output/model_download_progress.log \
  --status-json output/model_download_progress.json \
  --poll-interval 15 \
  --command-log output/auto_eval.log \
  -- python scripts/story_semantic_eval.py \
    --document-file /root/DeepSeek-OCR/test_demo.txt \
    --model-path /root/DeepSeek-OCR/DeepSeek-OCR \
    --image-output /root/DeepSeek-OCR/output/test_demo_eval_page.png \
    --pdf-output /root/DeepSeek-OCR/output/test_demo_eval.pdf \
    --token-output /root/DeepSeek-OCR/output/test_demo_eval_tokens.pt \
    --decoded-output /root/DeepSeek-OCR/output/test_demo_eval_decoded.txt \
    --paper-size a4_portrait \
    --columns 1 \
    --align justify \
    --font-size 30 \
    --line-spacing 10 \
    --margin 70 \
    --page-dpi 200 \
    --prompt $'<image>\n<|grounding|>Convert the document to markdown.' \
    --base-size 640 \
    --image-size 640 \
    --crop-mode \
    --max-new-tokens 1024 \
    --temperature 0.0
```

---

## 6. 推荐的一键运行命令

如果模型已经下载好，最推荐直接跑：

```bash
cd /root/DeepSeek-OCR
python scripts/story_semantic_eval.py \
  --document-file /root/DeepSeek-OCR/test_demo.txt \
  --model-path /root/DeepSeek-OCR/DeepSeek-OCR \
  --image-output /root/DeepSeek-OCR/output/test_demo_eval_page.png \
  --pdf-output /root/DeepSeek-OCR/output/test_demo_eval.pdf \
  --token-output /root/DeepSeek-OCR/output/test_demo_eval_tokens.pt \
  --decoded-output /root/DeepSeek-OCR/output/test_demo_eval_decoded.txt \
  --paper-size a4_portrait \
  --columns 1 \
  --align justify \
  --font-size 30 \
  --line-spacing 10 \
  --margin 70 \
  --page-dpi 200 \
  --prompt $'<image>\n<|grounding|>Convert the document to markdown.' \
  --base-size 640 \
  --image-size 640 \
  --crop-mode \
  --max-new-tokens 2048 \
  --temperature 0.0
```

cd /root/DeepSeek-OCR
python scripts/story_semantic_eval.py \
  --document-file /root/DeepSeek-OCR/test_demo.txt \
  --model-path /root/DeepSeek-OCR/DeepSeek-OCR \
  --image-output /root/DeepSeek-OCR/output/test_demo_eval_page.png \
  --pdf-output /root/DeepSeek-OCR/output/test_demo_eval.pdf \
  --token-output /root/DeepSeek-OCR/output/test_demo_eval_tokens.pt \
  --decoded-output /root/DeepSeek-OCR/output/test_demo_eval_decoded.txt \
  --paper-size a4_portrait \
  --columns 2 \
  --align justify \
  --font-size 30 \
  --line-spacing 10 \
  --margin 70 \
  --page-dpi 200 \
  --prompt $'<image>\n<|grounding|>Convert the document to markdown.' \
  --base-size 640 \
  --image-size 640 \
  --crop-mode \
  --max-new-tokens 2048 \
  --temperature 0.0


说明：

- `--document-file`：输入文档
- `--model-path`：本地模型目录
- `--pdf-output`：排版后的 PDF
- `--image-output`：分页 PNG
- `--token-output`：视觉 token 保存位置
- `--decoded-output`：识别文本输出位置

---

## 7. 只做排版，不跑 OCR

如果你只想先检查排版是否正常：

```bash
cd /root/DeepSeek-OCR
python scripts/text_to_image.py \
  --text-file /root/DeepSeek-OCR/test_demo.txt \
  --output /root/DeepSeek-OCR/output/test_demo_page.png \
  --pdf-output /root/DeepSeek-OCR/output/test_demo.pdf \
  --paper-size a4_portrait \
  --columns 1 \
  --align justify \
  --font-size 30 \
  --line-spacing 10 \
  --margin 70 \
  --dpi 200
```

运行后会生成：

- `output/test_demo.pdf`
- `output/test_demo_page.png`

如果有多页，则会继续生成：

- `output/test_demo_page_page2.png`
- `output/test_demo_page_page3.png`

---

## 8. 分步调试方法

如果你不想一键跑完整链路，也可以拆成两步。

### 第一步：提取视觉 token

```bash
cd /root/DeepSeek-OCR
python scripts/extract_visual_tokens.py \
  --model-path /root/DeepSeek-OCR/DeepSeek-OCR \
  --image /root/DeepSeek-OCR/output/test_demo_page.png \
  --output /root/DeepSeek-OCR/output/test_demo_tokens.pt \
  --prompt $'<image>\n<|grounding|>Convert the document to markdown.' \
  --base-size 640 \
  --image-size 640 \
  --save-metadata
```

### 第二步：复用视觉 token 生成文本

```bash
cd /root/DeepSeek-OCR
python scripts/run_visual_tokens.py \
  --model-path /root/DeepSeek-OCR/DeepSeek-OCR \
  --visual-token-file /root/DeepSeek-OCR/output/test_demo_tokens.pt \
  --max-new-tokens 1024 \
  --temperature 0.0 \
  --output-text /root/DeepSeek-OCR/output/test_demo_from_tokens.txt \
  --print-output
```

---

## 9. 输出文件说明

执行 `story_semantic_eval.py` 后，通常会得到：

- `output/*.pdf`
  - 排版好的 PDF
- `output/*page*.png`
  - OCR 输入图片
- `output/*.pt`
  - 视觉 token
- `output/*decoded*.txt`
  - 模型识别出的文本

其中最重要的是：

- `output/test_demo_eval_decoded.txt`
- `output/test_demo_eval_tokens.pt`

---

## 10. 已验证示例

已经实际验证过：

输入：

- `test_demo.txt`

输出统计：

```text
视觉 token 数: 741
文本 token 数: 981
压缩比 visual/text: 0.76
文本/视觉 倍数: 1.32
归一化字符匹配度: 89.16%
```

说明：

- 这个结果已经明显好于旧版“直接生成 JPG”时的异常排版情况
- 主体内容已能较完整识别
- 但仍会有少量重复、断词、`<|ref|>` 或公式样式残留

---

## 11. 常见问题

### 11.1 `Downloading shards: 0%` 一直不动

原因：

- 通常是 Hugging Face 大文件下载器卡住

解决：

- 不要继续等
- 改用 `wget -c`
- 下载完成后用本地目录跑

### 11.2 `FileNotFoundError` 或提示缺少 `model-00001-of-000001.safetensors`

原因：

- 本地模型目录只有配置，没有权重

解决：

- 把权重文件下载到 `DeepSeek-OCR/`

### 11.3 `cuDNN Frontend error: No execution plans support the graph`

原因：

- 某些 GPU / PyTorch / cuDNN 组合下，`scaled_dot_product_attention` 默认 backend 不稳定

解决：

- 当前脚本已经内置 runtime fallback
- 如果你自己另写脚本，请调用 `scripts/runtime_utils.py` 里的 `configure_torch_runtime()`

### 11.4 输出里有重复句子或噪声

建议：

- 限制 `--max-new-tokens`
- 用 `<|grounding|>` prompt
- 适当增大 `--base-size` 到 `896` 或 `1024`
- 检查 PDF 排版是否过密

### 11.5 匹配度还不够高怎么办

可以尝试：

1. 把 `--base-size 640 --image-size 640` 提升到 `896` 或 `1024`
2. 保持 `--align justify`
3. 适当调大 `--margin`
4. 减小字体密度，避免一页内容太挤
5. 使用更稳定的文档型 prompt：

```bash
--prompt $'<image>\n<|grounding|>Convert the document to markdown.'
```

---

## 12. 推荐后续用法

如果你已经确认 `test_demo.txt` 跑通，下一步可以直接把同样的命令换到你自己的文档，例如：

```bash
cd /root/DeepSeek-OCR
python scripts/story_semantic_eval.py \
  --document-file /root/DeepSeek-OCR/stories/azure_archives.txt \
  --model-path /root/DeepSeek-OCR/DeepSeek-OCR \
  --image-output /root/DeepSeek-OCR/output/azure_page.png \
  --pdf-output /root/DeepSeek-OCR/output/azure.pdf \
  --token-output /root/DeepSeek-OCR/output/azure_tokens.pt \
  --decoded-output /root/DeepSeek-OCR/output/azure_decoded.txt \
  --paper-size a4_portrait \
  --columns 1 \
  --align justify \
  --font-size 30 \
  --line-spacing 10 \
  --margin 70 \
  --page-dpi 200 \
  --prompt $'<image>\n<|grounding|>Convert the document to markdown.' \
  --base-size 640 \
  --image-size 640 \
  --crop-mode \
  --max-new-tokens 1500 \
  --temperature 0.0
```

---

## 13. 一句话总结

当前 V2 方案的核心就是：

`不要再直接生成奇怪的 JPG，而是先把 txt 排版成稳定的 PDF，再导出分页 PNG 给 DeepSeek-OCR。`

这样做的直接收益是：

- 页面结构更稳定
- 识别率更高
- 更适合做语义通信统计
- 更容易复现实验

