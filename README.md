# 科研图片查重 v6

检查论文组图中可能重复使用的 panel、局部复制及跨文件重复。所有图像分析均在本机运行。工具只读取原图，报告中的匹配需要结合原始数据与实验设计复核。

## Windows 快速开始

1. 安装 64 位 Python 3.10 或更新版本，建议 3.12，安装时勾选添加至 PATH。
2. 解压整个目录。把待检查的**图片文件夹**拖到 `图片查重工具.bat` 上。直接双击会扫描脚本所在目录。首次运行如缺少依赖，会联网安装。
3. 在图片目录查看 `report.html` 和 `report.json`。同名报告会被替换，需要保留历史结果时请另存。若检查不完整，窗口会提示警告，请核对报告时间。

## 命令行

在解压后的项目根目录运行。三个旧文件名均可启动新版，旧版独立实现保留在 legacy 目录，旧版专用参数请使用旧版脚本。

```powershell
python -m pip install -r requirements.txt
python image_dedup.py "D:\论文图片" --report review.html --json review.json --strict
python -m dedup "D:\论文图片" --mode intra
python -m dedup "D:\论文图片" --mode cross --workers 4 --no-thumbnails
python -m dedup --help
```

| 选项 | 用途 |
|---|---|
| --mode both / intra / cross | 默认同时分析，另两项为仅图内、仅跨文件 |
| --report PATH | 默认写入扫描目录的 image_dedup_v6_report.html |
| --json PATH | 另存结构化结果、运行参数、分阶段计数和警告 |
| --no-thumbnails | 生成无图片的 HTML，仍含文件路径和匹配信息 |
| --no-report --json PATH | 仅输出 JSON |
| --strict | 存在扫描警告时退出码为 2。正常完成为 0，是否命中另看报告。参数错误也可能返回 2 |
| --no-features / --no-bow | 关闭跨文件特征验证或仅关闭 ORB 候选，可能漏掉组合变换 |
| --no-subimage / --no-edge | 关闭裁剪或边缘验证 |
| --min-inliers / --ncc-threshold | 图内 SIFT 最少内点数与 NCC 下限，默认 14 与 0.55。整块 panel 独立验证至少要求 0.95 |
| --hash-threshold / --min-votes | 结构验证距离和最低票数，默认 12 与 2 |

## 如何复核

- 先看警告。打不开的文件、超过验证上限的候选、生成失败的预览都会影响结果。未检出无法排除复用。
- 查看图内蓝框和橙框，使用缩放、隐藏区域、闪烁对比核对纹理。闪烁图按预览框缩放，未反向配准旋转或镜像。panel 编号从 0 开始。
- 跨文件特征和裁剪命中以橙框提示位置。JSON 中 a_bbox、b_bbox 为 EXIF 方向校正后各图的 [左, 上, 宽, 高] 像素坐标，非定位型结果为空。
- 证据分、复核优先级均为启发式。panel_ncc 以分块相关性评估，内点数 0 表示未使用 RANSAC。相似的坐标轴、条带背景和重复纹理可能误报。同视野多通道、合法复用的对照需要人工判断。
- 报告内含路径，带预览的 HTML 还包含图片内容。分享前请检查隐私。预览为压缩图，16 位单通道数据按百分位拉伸，勿用于定量分析。

## 能力边界

支持 Pillow 可解码的 PNG、JPEG、BMP、TIFF、GIF、WebP 等。多页或动画只取第一帧。未提供全切片、Z-stack、多通道逐层解析，SVS 等专用格式可能无法读取。超大图建议预先导出待检查的视野。图内分析会读取完整图像。整块补检覆盖尺寸相近的平移、180° 旋转和水平或垂直镜像，其他变换依赖局部特征。大规模候选比较仍有二次复杂度。

## 本次验证

基于 main 提交 74bcd40。Linux、Python 3.12.16、NumPy 2.3.5、OpenCV 5.1、Pillow 13，8 个工作线程。同一批合成数据各跑一次，计时不含生成报告。开发中使用了这些样本调整判定，不能据此推断真实投稿图片的准确率。

| 合成测试 | 原版 v5 | v6 |
|---|---:|---:|
| 120 张跨文件，命中 / 真值 | 23/24 | 24/24 |
| 1,200 张跨文件，命中 / 真值 | 195/200 | 198/200 |
| 1,200 张跨文件，误报 | 0 | 0 |
| 1,200 张跨文件，单次耗时 | 11.95 s | 11.07 s |
| 20 张含复用组图，检出组图 | 16/20 | 18/20 |
| 区域命中 / 误报 / 漏报 | 13 / 3 / 7 | 16 / 2 / 4 |
| 图内区域 F1 | 0.7222 | 0.8421 |
| 120 张跨文件加 20 张组图，单次耗时 | 5.23 s | 5.89 s |

另用独立随机种子生成 30 张无刻意复用的六联图，v6 标记了 1 张柱状图。大规模集仍漏掉 2 对调亮的 blot。原始统计见 [bench/v6](bench/v6)。基线 JSON 中 v4 是原仓库运行 v5 引擎的适配器名称。历史比较见 [COMPARISON.md](COMPARISON.md)。

### 复现

```bash
python -m pip install -r requirements-dev.txt
python -m pytest -q
python bench/gen_dataset.py --out bench/data
python bench/run_bench.py --detector v6 --data bench/data --out bench/results/check.json
python bench/gen_dataset.py --out bench/data_scale --cross-cases 200 --cross-negatives 4 --intra-figures 0
python bench/run_bench.py --detector v6 --data bench/data_scale --out bench/results/scale.json
python bench/negative_controls.py
```

复测基线请在 74bcd40 的独立工作树使用原版 bench/run_bench.py、--detector v4 和相同数据绝对路径。Windows 上如需自行构建 EXE，安装 PyInstaller 后运行 python build_exe.py。
