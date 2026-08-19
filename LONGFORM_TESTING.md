# 长音频转写测试复盘:MLX FireRedASR2 对齐 sherpa-onnx

> 个人复盘文档。记录 2026-08-19 用 MLX FireRedASR2 转写 4 小时中文播客
> 并与 sherpa-onnx 参考结果对齐的完整测试过程、工具、方法和结论。
> 相关工具:`tools/firered-export/Sources/longform/main.swift`(本次新增)。
> 姊妹篇:`OPTIMIZATION_NOTES.md`(推理性能优化)。

## 背景与目标

- 测试素材:`~/Desktop/乐童.m4a`,4 小时整(14400s)中文访谈播客,
  48kHz 立体声 AAC,夹大量英文术语(AI/数学话题)。
- 参考结果:`~/Desktop/onnx_4h_cn.txt`,由 sherpa-onnx
  (`deep-dive-inference/sherpa-onnx-mobile-wt`)的 FireRedASR AED 模型
  识别,带标点(其管线含标点恢复)。
- 旧 MLX 结果:`~/Desktop/mlx_4h_cn.txt`(同日早些时候产出),与 onnx
  参考对比发现 **21 处整段丢失(共 ~1979 字)**,开头"美国硅谷
  Facebook House"一段即缺失。
- 目标:用 MLX FireRedASR2 重新识别,**内容不丢段,尽量与 onnx 对齐**,
  并弄清旧结果丢失的原因。

## 核心问题:FireRedASR2 没有长音频能力

FireRedASR2 AED 是整句级模型:encoder 一次性吃下整段音频,decoder
自回归上限 1024 token,本身**没有任何长音频切分机制**。sherpa-onnx 侧
也是靠外部 VAD 切分后逐段识别的。因此对齐的第一步是复刻同样的
"VAD 切分 + 逐段 ASR"管线。

sherpa-onnx Silero VAD 默认参数(见其
`silero-vad-model-config.h`):阈值 0.5、最短语音 250ms、最短静音
500ms、最长语音段 20s(超时硬切)。

## 工具:longform(本次新增)

`tools/firered-export/Sources/longform/main.swift`,与已有的
`bench`/`convert`/`quantize` 并列的独立可执行产物。

管线:

1. 加载 FireRedASR2(本地目录或 HF repo),`warmUp(beamSize:)` 预热
   (见 OPTIMIZATION_NOTES.md 第十二节,消除首调用的 PSO 编译开销);
2. 加载 Silero VAD(`mlx-community/silero-vad`,HF 自动下载);
3. 按 **10 分钟一片**过 VAD(控制 MLX 图内存),片内调用
   `Sources/MLXAudioVAD/SpeechSegmenter.swift` 的 `segmentSpeech`,
   段偏移量换算回全程时间轴;
4. 逐段调用 `FireRedASR2Model.generate(audio:beamSize:)` 解码;
5. 输出 `<前缀>.jsonl`(每段:index/offset/duration/耗时/RTF/text,
   **空段也记录**,便于排查丢失)+ `<前缀>.txt`(逐段拼接全文)。

VAD 参数与 sherpa-onnx 对齐:`threshold=0.5, minSpeechMs=250,
minSilenceMs=500, maxChunkS=20, mergeGapS=0`(不跨静音合并,每段独立
送 ASR),`speechPadMs=30`(防切掉段首辅音)。

VAD 切分机制(详见 `SpeechSegmenter.swift`):Silero 每 512 采样点
(32ms)出一个语音概率,LSTM state 跨块传递;每 8 块(≈256ms)合成
决策块,块概率 = `1-∏(1-p_i)`;连续 ≥2 个静音块(≈512ms)切段;
短于 250ms 的段丢弃;超过 20s 的段硬切(唯一会句中切断的地方)。

构建与用法:

```bash
cd tools/firered-export
TOOLCHAINS=org.swift.624202602241a swift build -c release --product longform
xcrun -sdk macosx metallib .build/metal/*.air -o .build/release/mlx.metallib

# longform <模型目录或repo> <wav> <输出前缀> [--beam N] [--max-chunk S]
.build/release/longform /tmp/firered-models/8e4d input.wav out --beam 3
```

输入只接受 wav;m4a 需先转 16kHz 单声道:

```bash
ffmpeg -y -i 乐童.m4a -ac 1 -ar 16000 -c:a pcm_s16le letong.wav   # 461MB
```

## 测试步骤

### 1. 冒烟测试(120s 切片)

先切前 120s 跑通管线,重点验证旧结果丢失的开头段是否找回:

```bash
ffmpeg -y -i letong.wav -t 120 -c:a copy slice120.wav
.build/release/longform /tmp/firered-models/8e4d slice120.wav smoke --beam 3
```

结果:开头"今天我们来到了美国硅谷…Facebook House"段**成功识别**,
RTF ~0.04-0.06,管线可用。

### 2. 全程转写(beam3,8e4d int8 量化模型)

```bash
.build/release/longform /tmp/firered-models/8e4d letong.wav mlx_4h --beam 3
```

结果:**1000 段,14400s 音频推理 1577s,RTF 0.1095(约 9 倍实时),
空段仅 3 个**且均为 ≤0.5s 的噪声碎片(2.0s/6398.6s/8579.8s,无内容
损失)。

### 3. 对比方法论(归一化 + difflib)

两模型输出风格不同(onnx 带标点、英文大写;MLX 无标点、英文小写),
直接 diff 无意义。归一化:去掉文件头(`----` 之前),只保留
CJK 字符和字母数字,全部小写,然后用 Python `difflib.SequenceMatcher`
算字符级相似度和差异块。脚本要点:

```python
import difflib, re
def load(p):
    raw = open(p, encoding='utf-8').read()
    if '----' in raw: raw = raw.split('----', 1)[1]
    return ''.join(re.findall(r'[一-鿿㐀-䶿a-zA-Z0-9]', raw)).lower()
sm = difflib.SequenceMatcher(a=load(mlx_path), b=load(onnx_path), autojunk=False)
sm.ratio()          # 整体相似度
sm.get_opcodes()    # equal/insert/delete/replace 差异块
```

关键指标不是裸相似度,而是**差异块的结构**:

- `insert` 大块(>30 字,onnx 有而 MLX 没有)= **丢段**,是硬伤;
- `replace` 小块(≤16 字)= 词级识别差异,属模型输出层面的正常分歧。

### 4. 对比结果

| | 旧 mlx(beam1,旧管线) | 新 mlx(beam3,VAD 管线) |
|---|---|---|
| 整段丢失(>30字差异块) | **21 处 / ~1979 字** | **0 处** |
| 归一化字符数 | 78262 | 80691(onnx: 79873) |
| 总相似度 vs onnx | 0.9764 | 0.9711 |

新版相似度数字反而略低,**不是因为更差**:旧版的差异集中在少数大
insert 块(丢段),新版补齐内容后差异变成大量细碎词级差异——
Top15 差异块全部 ≤16 字,主要是:

- 英文术语处理分歧:`paloalto downtown` vs onnx"帕罗奥特当趟"、
  `compression` vs"审"(两边互有对错);
- 填充词/口癖取舍("呃""就是"的重复次数);
- 量化与 beam 搜索带来的选词差异。

**结论:内容完整性已 100% 对齐(无丢段),剩余 ~3% 为词级正常分歧。**

### 5. beam1 vs beam3 对照实验(前 5 分钟切片)

用户反馈旧结果的丢失出现在 beam=1 时。为验证,用同一 VAD 切分对前
300s(23 段)分别跑 beam1/beam3:

```bash
ffmpeg -y -i letong.wav -t 300 -c:a copy slice300.wav
.build/release/longform /tmp/firered-models/8e4d slice300.wav b1_300 --beam 1
.build/release/longform /tmp/firered-models/8e4d slice300.wav b3_300 --beam 3
```

结果:

- **丢段未复现**:23 段两者全部输出,段长一致,包括旧结果丢失的
  开头段。说明丢段不是 beam1 单独造成,更可能是**旧管线切分方式
  (疑似定长硬切)× greedy** 叠加:句子被切断后 greedy 在残缺上下文
  里崩成空串。VAD 按静音边界切、段完整,greedy 就稳了。
- 词级差异 7 处,**beam3 对的居多**:`题集`vs beam1`提及`(错两次)、
  `洪`乐童 vs`红`、beam3 恢复 beam1 丢的"表""几何";其余为
  "嗯/呃"无对错差异。
- 性能:beam1 RTF 0.0385(11.6s),beam3 RTF 0.0625(18.7s),
  **beam3 慢 ~1.6x**(decoder 每步 3 条假设,但 encoder 只跑一次,
  端到端被摊薄)。

### 结论(beam 选择)

- 长音频转写求质量/与参考对齐:**beam 3**(60% 额外耗时换模糊处
  选词正确率);
- 实时或批量赶工:beam 1 可用,VAD 管线下不会丢段,但模糊词正确率
  略降。

## 产出物

| 文件 | 内容 |
|---|---|
| `~/Desktop/mlx_4h_cn_v2.txt` | 新版 4h 全文(beam3),头部元信息沿用 onnx 文件 |
| `/tmp/firered-long/mlx_4h.jsonl` | 逐段明细(offset/duration/耗时/RTF/text) |
| `/tmp/firered-long/b1_300.jsonl`、`b3_300.jsonl` | beam 对照实验数据 |
| `/tmp/firered-long/letong.wav` | 转换后的 16kHz 单声道 wav(461MB) |
| `/tmp/firered-long/compare.py` | 归一化对比脚本 |

注意:`/tmp` 重启后会被清,模型 `/tmp/firered-models/8e4d` 和上述
中间产物需长期保留的话请移出 /tmp。

## 复现清单

1. `ffmpeg` 转 16kHz 单声道 wav;
2. 构建 longform(见上,注意 metallib 那步不能省,否则 MLX 找不到
   Metal 内核);
3. 120s 冒烟 → 全程跑;
4. 归一化 + difflib 对比,先看 >30 字差异块(丢段),再看词级差异;
5. 如需定位某段:jsonl 里按 offset 检索。

## 教训

- **ASR 长音频对比,先看"块结构"再看相似度**:整段丢失(大块
  insert/delete)和词级分歧(碎块 replace)是两种完全不同性质的问题,
  裸相似度会把它们混在一起,甚至误导(本次新版补全内容后相似度反而
  略降)。
- **greedy 丢段多为切分之罪,非解码之罪**:定长硬切制造残缺上下文,
  greedy 没有回溯能力就会崩;VAD 切完整语句后 greedy 与 beam 的差距
  只剩词级。
- **测试管线本身要留痕**:逐段 JSONL(含空段记录)让"丢没丢、丢在
  哪"变成一次 grep 的事,而不是翻全文猜。
