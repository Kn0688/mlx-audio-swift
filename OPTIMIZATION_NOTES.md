# 性能优化复盘记录

> 个人复盘文档。记录 2026-08 对 FireRedASR2、Whisper、Parakeet 三轮推理性能
> 优化的完整过程、代码细节、数据和结论，便于后续复盘、学习与继续优化。
> 相关提交:`a967447`(FireRed 优化)、`0fb6116`(FireRed 文档)、
> `ab2f357`(Whisper 优化)、`05bb684`(Whisper 文档)、
> `8e7edf7`(Parakeet/Nemo 优化)。
> 2026-08-18 追加:greedy vs beam 实测(第七节)、FireRedASR2 KV buffer
> 预分配(第八节,含 bench `--beam` 工具改动)、量化实测 + 分段计时
> (第九节)、decode step 编译阴性结果(第十节)、后续跟进项(第十一节)、
> encoder "固定成本"证伪 + warmUp(第十二节,含 bench `--warmup`)。

## 结果总览

| 模型 | 整体 RTF | 模型加载 | 转写一致性 | 验证 |
|---|---|---|---|---|
| FireRedASR2 (fp32 1.1B) | 0.571 → **0.222**(2.6x) | 1.8s → 1.3s | 5/5 逐字一致 | 11/11 单元测试 |
| Whisper medium (fp32) | 0.123 → **0.105**(~15%) | 1.4s → 1.2s | 5/5 逐字一致 | 7/7 单元测试 |
| Parakeet TDT 0.6B (bf16) | 0.0123 → 0.0123(**持平**) | 持平 | 5/5 逐字一致 | Parakeet/Canary/BatchParity 全过 |

测试集:5 个 16kHz wav(afconvert 从 Tests/media 转出,共 64.9s 音频,含
1.5s~30s 不同时长),Apple Silicon,MLX 默认 GPU device。
bench 工具:`tools/firered-export/bench`、`tools/whisper-export/bench`、
`tools/parakeet-export/bench`(注意它的参数序是 `bench <wav_dir> <out.jsonl> [model_repo]`,和前两个不同)。

## 阅读前提(术语与背景)

- **RTF**(Real-Time Factor)= 推理耗时 / 音频时长。RTF 0.1 表示 10s 音频
  1s 转写完,越小越快。
- **MLX 是惰性求值**:op 只构图,`.item()` / `asArray` / `eval` 才触发真正
  计算并把结果同步回 host。因此"每个 decode step 调一次 `.item()`"等于
  每步一次 GPU→host 同步,是常见性能杀手。
- **静态表(位置编码、mel 滤波器组、窗函数)是常量参数的纯函数**,用 Swift
  标量循环逐元素构建既慢又没必要:要么向量化(外积 + 整批 `sin`/`cos`),
  要么缓存复用。这是三轮优化里反复出现的同一个模式。
- **Swift 6 严格并发**:静态 `MLXArray` 缓存非 Sendable,需要
  `nonisolated(unsafe)`;可变字典缓存再加 `NSLock`。
- **正弦位置编码的两种布局别搞混**:FireRed/NeMo 是 sin/cos **交错**
  (even=sin, odd=cos);Whisper 是 **前半通道 sin、后半通道 cos**。

---

## 一、FireRedASR2(RTF 0.571 → 0.222)

提交 `a967447`,主文件
`Sources/MLXAudioSTT/Models/FireRedASR2/FireRedASR2Model.swift`、
`FireRedASR2Audio.swift`。

### 0. 成本结构:为什么提升这么大

模型规格:encoder 16 层 Conformer + decoder 16 层 Transformer,dModel 1280、
20 头(dK 64)、词表 8667,默认 beamSize=3,fp32。

一次推理 = 一次 encoder 前向(随音频长度增长)+ N 步 decoder 自回归解码。
关键在 decoder 每步的实际计算量极小——每步只处理 1 个新 token,16 层各做
3 个 `Linear(1280→1280)` 投影 + 2 个 SDPA + FFN,batch 只有 3。这种
"小计算、大步数"的负载,**瓶颈往往不在算力而在每步的固定开销**(kernel
发射、host 同步、内存搬运),而这正是本轮砍的东西:

- **KV gather(已砍)**:原实现每步对 16 层 × K/V 共 32 个
  `[3, 20, T, 64]` fp32 张量做 `take` 重排。单个张量 T=100 时约 1.5MB,
  每步合计 ~49MB,且随 T 线性增长,N 步累计是 O(N²) 的拷贝(N=100 时
  量级约 2.5GB 纯搬运)。beam=3 + 自信的模型,绝大多数步顺序不变 →
  几乎全部白搬。这解释了 noisy_audio 单文件 5.9x。
- **KV concat(仍在)**:每步 `concatenated([cache, new], axis: 2)` 同样是
  O(N²) 拷贝,量级与 gather 相当——这是剩余最大的已知浪费,对应后续
  候选第 1 条(预分配 buffer + slice 写入)。
- **每步 2 次 host 同步**:`topScores.asArray` + `topTokenValues.asArray`
  (Swift 侧要排序选候选,绕不开,但两次同步发生在同一次 eval 后,代价可控)。
- **一次性成本**:位置编码建表(init 时 5000×1280 标量循环,加载 1.8s→1.3s
  的主因)、cross-KV 投影(16 层 × 2 个 Linear 作用在 `[3, T_enc, 1280]`
  上,先投影后 tile 省掉 2/3 计算)。

结论:2.6x 里没有一项是"让 GPU 算得更快",全是**消灭搬运、同步和重复
计算**。这类模型进一步优化也应沿这个方向,而不是去抠 kernel。

### 1. 位置编码向量化(加载 1.8s → 1.3s 的主因)

encoder 的 rel-pos 表是 `[1, 2*maxLen-1, dModel]`(5000×1280),decoder 的
abs-pos 表是 `[1, maxLen, dModel]`。原实现在 init 里用 Swift 双重循环逐元素
算 sin/cos,填 ~51MB 的 `[Float]` 再 reshape:

```swift
// Before:FireRedASR2RelPositionalEncoding.init
for position in 0..<maxLen {
    for i in 0..<halfDim {
        let value = Float(position) * divTerm[i]
        let posBase = position * dModel + 2 * i
        positive[posBase] = sin(value)
        positive[posBase + 1] = cos(value)
        negative[posBase] = sin(-value)
        negative[posBase + 1] = cos(-value)
    }
}
// 之后还要再跑两轮循环把 positive/negative 按行序 merge
```

改成"偏移向量 × divTerm 向量"的外积,一次图求值出整张表:

```swift
// After:行序 = 正偏移 maxLen-1...0,然后负偏移 -1...-(maxLen-1)
let angles = MLXArray(offsets).expandedDimensions(axis: 1)
    * divTerm.expandedDimensions(axis: 0)
var encoding = MLX.stacked([MLX.sin(angles), MLX.cos(angles)], axis: -1)
    .reshaped([2 * maxLen - 1, 2 * halfDim])
if 2 * halfDim != dModel {
    // 奇数 dModel:最后一列保持为 0,逐位复刻原循环"最后一列不写"的行为
    let zeroColumn = MLXArray.zeros([2 * maxLen - 1, dModel - 2 * halfDim], type: Float.self)
    encoding = MLX.concatenated([encoding, zeroColumn], axis: -1)
}
self.pe = encoding.expandedDimensions(axis: 0)
```

要点:`stacked([sin, cos], axis: -1)` 再 reshape 正好复现交错布局;奇数
dModel 补零列是为了和原实现逐位一致(行为固化测试会校验)。

### 2. beam 顺序不变时跳过 KV cache gather(收益最大的一项)

原实现每个 decode step 结尾都对 tokens 和 16 层 decoder KV cache 按
`beamIndices` 做 `take` 重排:

```swift
// Before:beamSearch 循环尾部,每步无条件执行
tokens = take(tokens, beamIndices, axis: 0)
caches = caches.map { cache in
    cache.map {
        FireRedASR2DecoderKVCache(
            keys: take($0.keys, beamIndices, axis: 0),
            values: take($0.values, beamIndices, axis: 0)
        )
    }
}
```

但 beam search 大多数步的最优顺序其实没变,此时这些 gather 是纯开销。
加一个在 host 侧几乎零成本的 identity 检查:

```swift
// After
let beamOrderChanged = chosen.enumerated().contains { $0.element.beamIndex != $0.offset }
if beamOrderChanged {
    let beamIndices = MLXArray(chosen.map { Int32($0.beamIndex) })
    tokens = take(tokens, beamIndices, axis: 0)
    caches = caches.map { /* 同上 gather */ }
}
```

收益:长解码效果极大,noisy_audio(10s)单文件 25.1s → 4.2s(**5.9x**)。
教训:**先找"每步都在做但经常没必要做"的工作**,往往比微 kernel 优化
收益大得多。

### 3. cross-attn K/V 先投影再 tile

beam search 里所有 beam 共享同一份 encoder 输出。原实现先把 encoder 输出
tile 成 beamCount 份,再对每份做 16 层 K/V 投影——beamCount 倍的冗余
矩阵乘:

```swift
// Before
let expandedEncoder = beamCount > 1
    ? MLX.repeated(encoderOutput, count: beamCount, axis: 0)
    : encoderOutput
let crossKV = crossAttnKV(encoderOutput: expandedEncoder)
```

改成 batch=1 投影一次,再 tile 投影结果:

```swift
// After
var crossKV = crossAttnKV(encoderOutput: encoderOutput)
if beamCount > 1 {
    crossKV = crossKV.map {
        (keys: MLX.repeated($0.keys, count: beamCount, axis: 0),
         values: MLX.repeated($0.values, count: beamCount, axis: 0))
    }
}
```

**注意:MLX 的 SDPA 不支持 batch 维广播**(K/V 的 batch 必须等于 Q,C++
层直接抛错),所以 tile 这步省不掉,只能把"tile 后投影"换成"投影后
tile",省掉的是投影计算而不是显存。

### 4. 融合 logSoftmax

```swift
// Before:三个逐元素 kernel + 数值 hack
var stepScores = MLX.log(softmax(logits / MLXArray(softmaxSmoothing), axis: -1) + MLXArray(Float(1e-10)))
// After:MLXNN 现成的融合实现,更快且数值更稳
var stepScores = logSoftmax(logits / MLXArray(softmaxSmoothing), axis: -1)
```

### 5. encoder attention 去掉 4 次多余 transpose

rel-pos bias 加法原来要在 `[B, T, H, d]` ↔ `[B, H, T, d]` 之间来回转:

```swift
// Before
let qTransposed = qProj.transposed(0, 2, 1, 3)
let qWithBiasU = (qTransposed + posBiasU).transposed(0, 2, 1, 3)
let qWithBiasV = (qTransposed + posBiasV).transposed(0, 2, 1, 3)
```

per-head bias 直接在目标布局下广播相加即可,数学等价:

```swift
// After:bias reshape 成 [1, nHead, 1, dK],一次加法搞定
let qWithBiasU = qProj + posBiasU.reshaped([1, nHead, 1, dK])
let qWithBiasV = qProj + posBiasV.reshaped([1, nHead, 1, dK])
```

### 6. fbank 的 mel 滤波器组 + 汉明窗缓存为静态常量

`FireRedASR2Audio.extractFbank` 原来每次 `generate` 都用 Swift 双重循环
(257×80)重建 mel 滤波器组和汉明窗。改成静态缓存,并在使用点加参数守卫,
非标准参数回退原路径:

```swift
// After:FireRedASR2Audio
nonisolated(unsafe) private static let sharedWindow = hammingWindow(size: frameLength, periodic: false)
nonisolated(unsafe) private static let sharedMelBank = melFilters(...)

// 使用点:参数与缓存键一致才用缓存,否则现场计算(语义不变)
let window = winLength == Self.frameLength
    ? Self.sharedWindow
    : hammingWindow(size: winLength, periodic: false)
```

### 顺带发现并修复的正确性 bug:topK 的 take/takeAlong 语义

`topK` 的 2D 分支原来用 `take(x, indices, axis: -1)`。MLX 里 `take` 对 2D
索引是**展平后广播到所有行**——索引不随行绑定,导致 beam>1 时所有候选
token 都拿 beam 0 那行的分数打分:

```swift
// Before(语义错误)
return (take(x, topIndices, axis: -1), topIndices)
// After:takeAlong 把索引行绑定到对应输入行
return (takeAlong(x, topIndices, axis: -1), topIndices)
```

beam=1 恰好正确所以单 beam 没事;默认 beamSize=3 一直踩着。实测修复后
真实模型转写不变(top token 优势明显时 bug 不影响最终结果),toy 模型上
行为已纠正并钉死在测试里(`topKReturnsTopValuesDescending` 的 2D 断言:
`[[0.1,2.5,-1.0,3.3],[1.1,-2.0,4.0,0.0]]` 取 k=2,修复前会全取第一行)。
教训:**beam=1 能跑通不代表 beam>1 对,边界维度要用 toy 模型单独钉**。

### 固化的测试(`FireRedASR2Tests` 新增 5 个)

- `encoderRelPositionalEncodingMatchesFormula` / `decoderPositionalEncodingMatchesFormula`:
  逐元素对照公式(容差 1e-5),校验行序和切片语义。
- `topKReturnsTopValuesDescending`:1D 降序 + 2D 每行独立 topK(修复的关键固化)。
- `beamSearchMatchesBaselineOutput`:seed 42 的 toy 模型 beamSize=3,断言完整
  token 序列精确等于 `[3, 3, 1, 14, 9, 4, 4, 4]`(注释注明修复前为
  `[3, 3, 3, 3, 3, 3, 4, 4]`),confidence 逐值匹配基线。
- `fbankValuesMatchBaseline`:440Hz 正弦波,首末行采样值与优化前基线 1e-4 内一致。

### 放弃/未做的项

- **KV cache 预分配 buffer**(每步 concat 是 O(T²) 拷贝):Whisper 那边已有
  同款实现可借鉴(`WhisperLayerCache` 的 slice-assignment),但 FireRed 这波
  收益已经够大,改动偏大留给下次。
- **argPartition 替代 argSort**:topK 对 8667 词表全排序,但 GPU 上单 kernel
  开销本来就小,argPartition 收益不确定,没赌。
- **finished beam 提前踢出 batch**:实现复杂度高,收益取决于提前结束频率。
- ~~encoder rel-pos attention 换 SDPA~~(2026-08-18 复查:**此结论不完整**):
  score 虽是 `AC + relShift(BD)` 两项之和,但 SDPA 的 mask 参数是**加性
  score bias**,可以把 `BD*scale` 当 mask 传入,将 softmax + AV matmul 融进
  SDPA kernel(decoder 的 attend 已在这么用)。BD 仍要物化,但能省掉
  `[B,H,T,T]` 的 softmax 中间体和一次独立 matmul 发射,收益修正为"低-中"。
  同路径上更确定的优化是 relShift 的 concat+reshape 链(每层 ~17MB 搬运
  ×16 层)改成预计算 gather 索引一次、16 层共享。

---

## 二、Whisper(RTF 0.123 → 0.105)

提交 `ab2f357`,主文件
`Sources/MLXAudioSTT/Models/Whisper/WhisperModel.swift`、`WhisperAudio.swift`。

Whisper 起点比 FireRed 高(上个 commit `49ca656` 已做过一轮:预分配 KV
buffer、cross-KV 缓存、SDPA、mel 缓存、混合量化加载),剩余空间小,本轮
收益主要来自 decode 循环里的每步固定开销。

### 1. suppression mask per-chunk 预计算(主要收益)

原来每个 decode step 都新建 2~3 个 51865 长度的 `[Float]` mask 再转
MLXArray 做加法,而 mask 在整个 chunk 内是固定的:

```swift
// Before:循环内每步调用,每次新建 vocab 长度数组
for step in 0..<maxTokens {
    var stepLogits = logits
    if step == 0, !beginSuppress.isEmpty {
        stepLogits = suppressLogits(stepLogits, ids: beginSuppress)
    }
    if !suppress.isEmpty {
        stepLogits = suppressLogits(stepLogits, ids: suppress)
    }
    stepLogits = suppressFromIndex(stepLogits, fromIndex: tokenizer.timestampBeginId)
    ...
}
```

改成循环前只建两个 mask(首步含 `beginSuppressTokens`、后续步不含),
循环体内每步只剩一次张量加法;两个旧私有方法合并为一个
`static func suppressionMask`(放开访问级别以便测试):

```swift
// After:chunk 开头预计算
let stepMask: MLXArray? = suppress.isEmpty && tokenizer.timestampBeginId >= vocabLength
    ? nil
    : Self.suppressionMask(length: vocabLength, ids: suppress,
                           fromIndex: tokenizer.timestampBeginId)
let firstStepMask: MLXArray? = Self.suppressionMask(
    length: vocabLength, ids: suppress + beginSuppress,
    fromIndex: tokenizer.timestampBeginId)

for step in 0..<maxTokens {
    var stepLogits = logits
    if step == 0 {
        if let firstStepMask { stepLogits = stepLogits + firstStepMask }
    } else if let stepMask {
        stepLogits = stepLogits + stepMask
    }
    ...
}
```

语义注意:旧逻辑 timestamp 截断(`suppressFromIndex`)无条件执行;新逻辑
把它合并进 mask,且无需任何抑制时 `stepMask` 为 `nil`,连加法都省掉——
行为等价。

### 2. STFT Hann 窗缓存

`logMelSpectrogram` 每次调用都算一遍 Hann 窗,而窗只依赖固定的
`WhisperAudioConfig.nFft`。提为静态惰性常量(与已有的 mel filterbank 缓存
`filterCache` 并列;`static let` 惰性初始化一次,不需要锁):

```swift
// After:WhisperAudio
nonisolated(unsafe) private static let hannWindow: MLXArray = {
    let nIdx = MLXArray(0..<WhisperAudioConfig.nFft).asType(.float32)
    return 0.5 * (1.0 - cos((2.0 * Float.pi * nIdx) / Float(WhisperAudioConfig.nFft)))
}()
```

### 3. `whisperSinusoids` 向量化(加载 1.4s → 1.2s 的主因)

mlx-whisper 格式 checkpoint 加载时要现场算正弦位置编码,原来是
1500×512 次逐元素 Swift sin/cos 循环。改成外积一次算完:

```swift
// After
let positions = MLXArray((0..<length).map { Float($0) })
let angles = positions.expandedDimensions(axis: 1)
    * MLXArray(invTimescale).expandedDimensions(axis: 0)
// Whisper 布局:前半通道 sin、后半通道 cos(不是交错!)
return MLX.concatenated([MLX.sin(angles), MLX.cos(angles)], axis: -1)
```

### 重要教训:encoder 变长输入不可行(已回退)

**尝试**:Whisper 所有参考实现都把音频 zero-pad 到 30s 再送 encoder,1.5s
的音频也跑满 1500 帧。改成按实际长度跑(encoder 结构完全支持变长),短音频
encoder 工作量降 10~20 倍,看起来是白捡的优化。

**结果**:bench 直接打脸——decoder 失去 padded 帧上下文后**不发射 EOT,
陷入重复循环**("intention intention intention ..." 跑满 maxTokens),整体
RTF 反而从 0.123 劣化到 0.307。30s padding 是 Whisper 训练范式的一部分,
是 load-bearing 的,whisper.cpp / faster-whisper 都留着它不是没道理。

结论写进了 `padOrTrimToWindow` 注释和两个 README,避免后人再试。
教训:**"结构上支持"不等于"语义上支持"——训练时的输入分布就是模型
契约的一部分,打破它之前必须有 bench 兜底。**

### 固化的测试(`WhisperTests`)

- `logMelSpectrogramValuesMatchBaseline`:440Hz 正弦波,形状 `[80, 100]`,
  首/末列采样值与优化前基线 1e-5 内一致(钉死 Hann 窗缓存后数值不变)。
- `suppressionMaskMarksIdsAndCutoff`:固化和并后 mask 的语义(指定 id 与
  `fromIndex` 截断都置 -1e9,`fromIndex: nil` 时只标 id)。
- `whisperSinusoidsMatchFormula`:逐元素对照公式 1e-6,并确认"前半 sin、
  后半 cos"布局。

---

## 三、Parakeet(RTF 持平——本来就够快)

提交 `8e7edf7`,主文件
`Sources/MLXAudioSTT/Models/Parakeet/ParakeetAudio.swift`、
`ParakeetModel.swift`、`Sources/MLXAudioSTT/Models/Nemo/NemoAttention.swift`。

起点是三个模型里最高的:编译融合的 TDT decode step(整个 step 一张
`compile` 图)、可选编译 encoder、hybrid 批解码、bf16 计算、SDPA +
additive mask 的 rel-pos 技巧都已就绪。本轮只做清理性质的小项。

### 1. `ParakeetAudio` 的 window/melFilters 参数键控缓存

原来每次 `logMelSpectrogram` 调用都用标量循环重建窗和 mel 滤波器组;
`generateStream` 是 5s chunk——**每 5 秒音频重建一次**。与 FireRed/Whisper
的"固定参数静态常量"不同,这里 config 可变,所以用参数字符串做 key 的
字典缓存 + `NSLock`:

```swift
// After
private static let cacheLock = NSLock()
nonisolated(unsafe) private static var windowCache: [String: MLXArray] = [:]
nonisolated(unsafe) private static var melFilterCache: [String: MLXArray] = [:]

private static func cachedMelFilters(sampleRate: Int, nFft: Int, nMels: Int) -> MLXArray {
    let key = "\(sampleRate)-\(nFft)-\(nMels)"
    cacheLock.lock()
    defer { cacheLock.unlock() }
    if let cached = melFilterCache[key] { return cached }
    let filters = melFilters(sampleRate: sampleRate, nFft: nFft, nMels: nMels,
                             norm: "slaney", melScale: .slaney)
    melFilterCache[key] = filters
    return filters
}
```

缓存模式的三种形态,按场景选:参数固定 → `static let`;参数固定但要守卫
→ 静态常量 + 使用点回退(FireRed);参数可变 → 键控字典 + 锁(本例)。

### 2. `NemoRelPositionalEncoding.calculatePE` 向量化

与 FireRed 同款问题:init 时 `rows × dModel/2` 次标量 sin/cos(9999×512)。
NeMo 系共享此类型,**Canary / NemotronASR 同款受益**。改法同样是外积 +
交错 reshape + 奇数 dModel 补零列,注意它的 divTerm 定义是
`exp(-2i * log(10000)/dModel)`,与 FireRed 的指数底略有差别,向量化时
别抄错。

### 3. CTC 变体解码:逐帧 `.item()` → 一次 `asArray`

```swift
// Before:featLen 次 GPU→host 同步
let ids: [Int] = (0..<featLen).map { bestTokens[$0].item(Int.self) }
// After:整行一次取回
let ids = bestTokens.asArray(Int32.self).map(Int.init)
```

30s 音频省 ~375 次 GPU 同步。**只影响 CTC 变体**(FastConformer-CTC 类),
parakeet-tdt 不走此路,所以 bench 上看不到。

### 4. 加载合并 cast:2.5GB 权重只过一遍

原来 fp32 全量 `update` 写进模型一遍,再遍历全部参数 cast bf16 写第二遍:

```swift
// Before:两遍
try model.update(parameters: ModuleParameters.unflattened(sanitized), verify: .all)
let casted = Dictionary(uniqueKeysWithValues: model.parameters().flattened().map { key, value in
    guard value.dtype.isFloatingPoint, value.dtype != computeDType else { return (key, value) }
    return (key, value.asType(computeDType))
})
try model.update(parameters: ModuleParameters.unflattened(casted), verify: .noUnusedKeys)
```

改成 sanitize 之后、`update` 之前直接 cast:

```swift
// After:一遍
var sanitized = sanitize(weights: weights, variant: model.variant)
if computeDType != .float32 {
    for (key, value) in sanitized
    where value.dtype.isFloatingPoint && value.dtype != computeDType {
        sanitized[key] = value.asType(computeDType)
    }
}
try model.update(parameters: ModuleParameters.unflattened(sanitized), verify: .all)
```

行为等价性:非浮点张量(uint32 打包的量化权重)原样透传;量化 scales
落到 computeDType 的结果与旧的加载后 cast 完全一致。

**结果:热缓存公平对比 RTF 0.0123 → 0.0122,持平。** 收益在 bench 覆盖
不到的路径(流式 chunk、CTC 变体、NeMo 系加载)。改动行为不变、测试钉死,
属于"值得留着的清理",不是性能故事。

### 固化的测试

- `melValuesMatchBaseline`(ParakeetSTTTests):真实 parakeet-tdt 预处理配置,
  440Hz 正弦波 log-mel 首/末行采样值与优化前基线 1e-4 内一致。
- `nemoRelPositionalEncodingMatchesFormula`:逐元素对照闭式公式 1e-5,并校验
  `callAsFunction` 的中心切片语义。

### 测量陷阱:Metal PSO 预热(重要教训)

首轮 before bench 跑出 RTF 0.0519,其中首个文件的 2.72s 里约 2.4s 是
**Metal PSO(pipeline state)首次编译**——系统级缓存、跨进程共享,新
metallib 的第一次运行必付。stash 重测热缓存基线后 before 变成 0.0123,
与 after 持平。

**教训:bench 对比必须在同一 metallib 下先暖机一轮,或丢弃首轮数据,
否则会把 PSO 编译误算成优化收益(差点误报 4 倍)。** 凡是"重新构建了
metallib 之后第一次跑"的数据都不可作为基线。

---

## 四、反复出现的优化模式(模式清单)

三轮下来,真正生效的就这几类,以后接手新模型可以按这个清单过一遍:

1. **静态表向量化/缓存**:位置编码、mel 滤波器组、窗函数——凡"常量参数
   的纯函数 + Swift 标量循环"必有收益(加载时间或每次调用)。
2. **砍掉循环体内的每步固定开销**:suppression mask、KV gather 这类"每步
   都在建/排一样的东西"。先问"这个值整个循环内变不变",不变就提到循环外;
   再问"这一步经常是不是恒等操作",是就加廉价的 identity 检查跳过。
3. **减少 GPU→host 同步次数**:逐元素 `.item()` 换成一次 `asArray`;
   host 侧能做的判断(beam 顺序是否变了)不要下到 GPU。
4. **先算后复制,不要先复制后算**:beam tile vs 投影的顺序;加载路径上
   cast vs update 的顺序。数据量小的阶段做完变换再放大数据。
5. **用融合 kernel 替代逐元素链**:`log(softmax(x)+eps)` → `logSoftmax`;
   顺便消除数值 hack。
6. **消除布局往返**:transpose 来去往往是历史遗留,确认目标布局下能广播
   就直接在目标布局算。
7. **正确性红线**:转写逐字一致是判据;`take` vs `takeAlong`、sin/cos 布局
   (交错 vs 前后段)、奇数维度补零这类语义细节,靠 capture-and-pin 测试钉死。

## 五、方法论(可复用)

1. **行为固化测试先行(capture-and-pin)**:先用 `print` + 占位断言跑一轮
   抓到基线值,再钉进 `#expect`。本次固化了:位置编码公式、fbank/log-mel
   数值、topK 语义、beam search 完整输出、suppression mask 语义。优化改动
   必须保持这些测试绿;修 bug 改变行为时,显式更新基线并在注释里记旧值。
2. **真机 bench 前后对比**:`git stash` → 构建 bench → 跑 → `stash pop` →
   重建 → 再跑。判定标准:**转写文本逐字一致 + RTF 下降**;文本漂移的优化
   (如 Whisper 变长)直接回退。注意先暖机排除 Metal PSO 编译(见第三节)。
3. **单元测试命令**(Xcode 16.4 / Swift 6.1):
   ```bash
   xcodebuild test -scheme MLXAudio-Package -destination 'platform=macOS' \
     MACOSX_DEPLOYMENT_TARGET=14.0 -parallel-testing-enabled NO \
     -only-testing:MLXAudioTests/FireRedASR2Tests \
     -only-testing:MLXAudioTests/WhisperTests CODE_SIGNING_ALLOWED=NO
   ```
4. **bench 工具构建**(需要 swift.org 6.2 toolchain + 手动链接 metallib):
   ```bash
   cd tools/<name>-export
   TOOLCHAINS=org.swift.624202602241a swift build -c release --product bench
   xcrun -sdk macosx metallib .build/metal/*.air -o .build/release/mlx.metallib
   .build/release/bench <model_dir> <wav_dir> out.jsonl
   ```
5. **Swift 6.1 严格并发常见坑**:静态缓存 `MLXArray` 要 `nonisolated(unsafe)`;
   `@main` 的 async main 是 MainActor 隔离,跨隔离返回非 Sendable 类型会报错
   (本次给 `LoadedSTSModel` 补了 `@unchecked Sendable`)。

## 六、后续候选(按预期收益排序)

> 2026-08-18 结合运行时代码 + 导出/量化工具链全面复查后重排(两路调查
> 结论摘要见下)。

**量化/导出侧(工具链已就绪,几乎零开发):**

1. ~~8e4d 量化模型实测~~ **已完成(2026-08-18),见第九节。** 结论:8e4d
   是甜区(beam3 ~1.8x、beam1 ~3x,beam3 文本与 fp32 逐字一致);
   bf16 验证为负优化(decode 反而慢 2x,type promotion 每步 upcast 回
   fp32);int8 居中。
2. **decoder int4 的精度兜底**:OOD 音频漂移时 group 64→32,或对
   `tgt_word_prj`/前几层加 int8 per-layer override(机制已支持,不用改代码)。
   beam1+int4 已观察到 2 处微小文本漂移(见第九节),beam3 无漂移。
3. ~~encoder 激活 bf16 路径~~ **降级**:分段计时显示 encoder 只占 ~17%
   (且其中 ~0.5s 是与音频长度无关的固定成本),bf16 激活的端到端收益
   上限被压到个位数百分比;bf16 权重路径已验证无价值(见第九节)。

**运行时代码侧:**

4. ~~decode step 编译~~ **已调查,阴性结果(2026-08-18),见第十节。**
   编译本身带来 ~12% 分发收益,但函数式图里 KV 追加只能写成 `MLX.where`
   全容量 scatter(每步 32 个 buffer 整体复制,~4.2ms),把收益吃成净负。
   开关保留(`useCompiledStep: false`),MLX 若支持图内原地 scatter 可复测。
   残留廉价版:只编译循环尾部 logSoftmax+topK(shape 恒定,收益小,未做)。
5. ~~encoder relShift gather 化~~ **降级**:encoder 只占 17%(第九节),
   端到端收益上限个位数百分比;~~但 encoder 有 ~0.5s 与长度无关的固定成本,
   短音频/流式场景值得单独 profile~~ **已查清(2026-08-18,第十二节)**:
   "固定成本"实为进程预热,非每次调用成本;已提供 `warmUp()` 吸收。
6. ~~顺手级~~ **已完成(2026-08-18,见第十节)**:`MLX.eval(topScores,
   topTokens)` 合并同步、beam=1 换 argMax、smoothing/eosPenalty 标量提升
   循环外。未做:beam>1 换 argPartition(<1%,意义不大);`MLXArray(scale)`
   (存 Module 上会被参数反射当权重,见 CMVN 注释先例,不值得绕)。
7. **不做**:finished beam 踢出 batch(partial-finish 步数占比估计 <10%,
   复杂度高);跨文件 batch 推理(改动面巨大,只对吞吐场景有意义)。

**encoder SDPA 加性 mask 融合** softmax+AV(见第一节"放弃/未做的项"的
修正)收益低-中,排在 relShift 之后,测量 encoder 占比后决定。

---

## 七、greedy(beam=1)vs beam=3 实测(2026-08-18)

问题:FireRedASR2 换 greedy 会不会更快?给 `tools/firered-export/bench`
加了 `--beam N` 参数(`--beam 1` 时改走 `FireRedASR2Model.generate(audio:beamSize:)`)
做了实测。

**测量方法**:每个文件独立进程跑(避免批内顺序/热状态干扰),beam3/beam1
各 2 轮取中位数。fp32 `mlx-community/FireRedASR2-AED-mlx`,同上文 64.9s 测试集。

| 文件 | 时长 | beam3 RTF | beam1 RTF | 加速 | 文本 |
|---|---|---|---|---|---|
| conversational_a | 13.3s | 0.191 | 0.102 | 1.87x | 逐字一致 |
| false-turn | 10.2s | 0.143 | 0.092 | 1.56x | 逐字一致 |
| intention | 1.5s | 0.175 | 0.107 | 1.63x | 逐字一致 |
| multi_speaker | 30.0s | 0.161 | 0.095 | 1.69x | 逐字一致 |
| noisy_audio | 10.0s | 0.100 | 0.093 | 1.08x | 逐字一致 |
| **整体** | 64.9s | **0.156** | **0.096** | **1.62x** | 5/5 一致 |

结论:

1. **greedy 整体快 ~1.6x,不是 3x。** decode batch 3→1 让每步计算和 KV
   concat 搬运 ÷3,但每步 kernel 发射次数和 2 次 host 同步不变,encoder
   也完全是公共成本——固定开销决定了收益上限。
2. **解码占比越高的文件收益越大**(conversational_a 78 token → 1.87x);
   解码短、encoder 占大头的文件几乎无感(noisy_audio 43 token 但 encoder
   只有 250 帧、decode 也短 → 1.08x;它 beam3 本来就快,0.100)。
3. **本测试集上转写 5/5 逐字一致、解码步数完全相同**——这套音频上 beam
   没有纠错贡献。但样本只有 5 个,噪声/多人/口音更复杂的真实数据上
   beam=3 的 WER 优势可能才体现;换 greedy 前应拿目标场景数据回归。
4. 注意:beam=1 不会触发 beam 重排(`beamOrderChanged` 恒 false),但 topK
   路径**没有绕开**——`topK(k: 1)` 仍对 8667 词表做全量 argSort(2026-08-18
   复查修正;此前本节误写为"绕开 topK 路径")。刚修的 `takeAlong` bug
   只在 beam>1 时才有意义。

**测量教训(又一条)**:批量连跑时最后一个文件出现 15~20x 的离谱离群值
(noisy_audio 在批末跑出 36s,单独跑/排第一只要 1.7s;intention 也有
0.10↔0.35 的漂移),疑似进程内热状态/显存分配器累积效应,未定位。
**批式 bench 的尾部文件数据不可尽信;有离群值时用独立进程 + 中位数复测。**

---

## 八、FireRedASR2 KV buffer 预分配(2026-08-18)

把第一节"成本结构"里标记的剩余最大浪费——每步 `concatenated([cache, new])`
的 O(N²) 拷贝——干掉了。实现完全照搬 `WhisperLayerCache` 的成熟范式:

- 新增 internal `FireRedASR2DecoderKVBufferCache`:预分配
  `[B, nHead, capacity, dK]` 零 buffer + `length` 有效前缀;capacity =
  `maxDecode + 1`(beamSearch 开头已算出),容量不足时倍增扩容兜底。
- 每步 slice 赋值写入新 K/V(`buf[0..., 0..., len..<len+1, 0...] = newK`),
  SDPA 只取有效前缀,不再整段拷贝。
- 保留"beam 顺序不变跳过 gather";顺序真变时只对**有效前缀** `take` 后写回,
  不动整段 capacity。
- 公共 API(`FireRedASR2DecoderKVCache`、`decodeOneStep`)原样保留,
  新路径只在 beamSearch 内部使用。

**验证**:钉死测试 `beamSearchMatchesBaselineOutput` 原样通过(断言未改);
新增 `bufferCacheMatchesConcatCache` 逐步对比两条路径 logits < 1e-5(并故意
用小 capacity 覆盖扩容分支),FireRedASR2Tests 12/12。bench 5/5 文本与
gen_tokens 逐字一致。

**收益**:端到端 beam1 总耗时 -16%(7.4s → 6.2s);beam3 端到端数字被
机器节流噪声淹没,决定性证据来自进程内 ABBA 交错微基准(真实规格 16 层、
141 步):4/4 轮 buffer 全胜,decode-only min -6%、最佳轮 -20%。量级符合
预期:beam3、141 步下 concat 拷贝约 4.9GB,摊到 ~28ms/步的解码里省
1-2ms/步;音频越长、beam 越大,收益越明显。

**测量教训(第三条,关于这台机器)**:节流严重且恢复慢——同一二进制同一
文件,进程内第二次解码起 RTF 从 0.18 跳到 1.5+(8x),sleep 90-120s 也不能
完全恢复,导致跨进程 A/B 先后手偏差极大(一度出现"优化后全面更慢"的假象)。
**这台机器上只有两种测量可信:同进程 ABBA 交错微基准,和同位置批式对比;
跨进程先后跑的 A/B 不可信。** 加上前两条(PSO 预热、批末离群值),bench
方法论在这台机器上已经是"先怀疑数据,再相信数据"。

---

## 九、量化变体实测 + encoder/decode 分段计时(2026-08-18)

两个测量空白一次填掉:(a) 量化模型从来没有 RTF 数据;(b) encoder/decode
时间拆分没有数据。库改动只有一处:`generate` 加了 `FIRERED_TIMING=1`
开关的分段计时(stderr 打 fbank/encoder/decode 三段,无数值行为变化,
FireRedASR2Tests 12/12 保持绿)。

### 变体与体积(quantize/convert 工具产出,零新开发)

| 变体 | 体积 | 加载 | 说明 |
|---|---|---|---|
| fp32 | 4.3G | 1.2-1.8s | 基线 |
| bf16(convert) | 2.1G | 0.4-0.5s | 纯 dtype cast |
| int8(8/8, g64) | 1.2G | 0.4s | uniform 量化 |
| 8e4d(enc8/dec4, g64) | 1.0G | 0.4s | base 8bit + 161 条 decoder 4bit override |

### RTF(同批相对对比;本机当日偏热,fp32 锚 0.24 高于第八节的 0.156,绝对值跨天不可比)

| 变体 | beam3 | beam1 | beam3 文本 vs fp32 | beam1 文本 vs fp32 |
|---|---|---|---|---|
| fp32(2 轮锚) | ~0.24 | ~0.12 | — | — |
| bf16 | 0.323 | 0.198 | 5/5 一致 | 5/5 一致 |
| int8 | ~0.183 | ~0.052 | 5/5 一致 | 5/5 一致 |
| **8e4d** | **0.136** | **0.039** | **5/5 逐字一致** | 2 处微 diff |

分段加速(vs fp32 同 beam,清洗离群后):bf16 decode **0.5~0.65x(变慢)**;
int8 decode 1.28x(b3)/ 2.62x(b1);8e4d decode **1.6-1.9x(b3)/ 3.42x(b1)**,
encoder(int8 权重)~1.3-1.8x。

beam1+8e4d 的 2 处 diff:`caldy`→`calde`(实际专名是 Kaldi,8e4d 反而更对)、
noisy_audio 句首多一个 `um`(43→45 token)。**beam3+8e4d 零漂移**——beam
的容错把 int4 的 logits 噪声吸收掉了,这和 topK bug 不影响转写是同一个机制。

### 结论

1. **8e4d 是甜区,可直接作为部署默认**:beam3 RTF ~1.8x、beam1 ~3x,
   beam3 文本与 fp32 逐字一致,体积 24%,加载快 3-4x。beam1+int4 有轻微
   漂移,质量敏感场景用 beam3+8e4d。
2. **bf16 验证为负优化(旧判断坐实)**:MLX matmul type promotion 每步把
   bf16 权重 upcast 回 fp32,decode 稳定慢 ~2x(单文件复测确认,同 tokens)。
   bf16 变体无部署价值;"encoder bf16 激活"候选降级(encoder 只占 17%)。
3. **累计收益(相对最初 fp32 beam3 RTF 0.571)**:beam3+8e4d ≈ **4.2x**;
   beam1+8e4d RTF 0.039 ≈ **14.6x**。

### encoder/decode 拆分(fp32 beam3,TIMING 数据)

| 文件 | fbank | encoder | decode | decode 占比 |
|---|---|---|---|---|
| conversational_a (13.3s) | 0.024 | 0.621 | 3.151 | 83% |
| false-turn (10.2s) | 0.003 | 0.588 | 2.009 | 77% |
| intention (1.5s) | 0.002 | 0.557 | 0.269 | 33% |
| multi_speaker (30s) | 0.001 | 0.630 | 4.840 | 89% |
| noisy_audio (10s) | 0.015 | 0.540 | 1.918 | 78% |
| **合计** | 0.3% | **17%** | **83%** | |

两个关键观察:

- **≥10s 音频 decode 占 77-89%** → 下一轮做 decode step 编译(静态 KV
  shape + 长度 mask,候选清单第 4 条),encoder 优化(relShift/SDPA)的
  端到端上限只有 ~17%,降级。量化后 decode 占比更高(8e4d-b3 为 78%),
  decode 编译的相对收益进一步放大。
- **encoder 有 ~0.5s 与音频长度几乎无关的固定成本**(1.5s 音频 0.557s vs
  30s 音频 0.630s)。短音频/流式场景这是主要矛盾,值得单独 profile
  (疑似固定 shape 的 rel-pos 表切片、conv 子采样、首次 trace 开销)。
  **⚠️ 2026-08-18 第十二节修正:此结论有误。该"固定成本"实为进程
  预热(PSO 编译 + 首次 eval),热态 encoder 随手长线性增长,1.5s 音频
  仅 ~0.05s。详见第十二节。**

### 测量纪律执行记录(本轮新增数据点)

- 批末离群值再次复现(noisy_audio encoder 8x 虚高),单文件复测修正;
  反向跨进程噪声也观察到一次(8e4d-b3 noisy decode 批式 0.62s vs 单文件
  1.37s,同 tokens)——**批式数据两个方向都不可全信,离群必须复测**。
- 共 10 组矩阵 + 14 组单文件复测;每组间 sleep 30s;暖机轮丢弃。
- bench 数据与复测脚本在 /tmp(bench-*.jsonl、run-bench-matrix.sh、
  analyze-bench.py),未入库。

---

## 十、decode step 编译:阴性结果 + 顺手级小项(2026-08-18)

第九节的分段计时把 decode 编译列为下一步首选(预期 -20%~-40%)。实现
完成、正确性全部达标,但**实测不快反慢**,默认关闭——记录为什么。

### 实现(保留在代码里,`useCompiledStep: false` 默认关)

- 静态 shape 化:KV 追加从 slice 赋值改为 `MLX.where(writeMask, newK, keys)`
  (one-hot 写入位置作为输入数组);自注意力改全 capacity + 布尔长度 mask
  (复用 attend 的 0/-1e9 加性 mask,masked 位置 softmax 后精确为 0,数值
  与前缀注意力一致)。每步 mask 从循环外预计算的 `[cap, cap]` 表取行视图。
- 编译粒度:整个 decode step(embed → 16 层 → layerNorm → tgtWordPrj)一张
  图,68 个定 shape 输入、33 个输出;trace 首步 22.6ms、稳态提交 1.76ms、
  每音频 re-trace ~19ms,本身可接受。beam gather/host 逻辑留在图外。
- 位置:`makeCompiledDecodeStep()`(FireRedASR2Model.swift:743)、
  `decodeOneStepCompiled`(:801)、beamSearch 开关(:839)。

### 为什么慢(进程内 ABBA,Tenc=750 / cap=249 / beam3 / 141 步)

| 变体 | ms/step | vs buffer |
|---|---|---|
| buffer 路径(对照) | ~26.8 | — |
| compiled 完整图 | ~27.9 | **+4%** |
| compiled 去 where-scatter | 23.8 | −11% |
| compiled 去 where 和 mask | 23.6 | −12% |

**编译确实省下 ~12% 分发开销,但 `MLX.where` 形式的 KV scatter 要求每步
把 32 个 `[3,20,249,64]` buffer 整体复制一遍(~4.2ms/step、122MB),正好
把收益吃成净负。** 前缀 slice 赋值之所以难进编译图,本质是 MLX 函数式图
没有"按数据索引的原地 scatter"——这是框架能力边界,不是实现问题。
若 MLX 未来补上这个能力,开关打开复测即可,~12% 分发收益还在那里。

### 顺手级小项(已落地,默认路径)

- `MLX.eval(topScores, topTokens)` 一次提交合并两次 host 读取(:958);
- beam=1 用 `argMax` + `takeAlong` 替代 `topK(k: 1)` 全排序(:947-953);
- `softmaxSmoothing`/`eosPenalty` 标量数组提升到循环外(:875-876)。

### 验证

FireRedASR2Tests **14/14**(主代理复跑确认):新增
`compiledStepMatchesBufferStep`(编译 vs buffer 逐步 logits < 1e-5)、
`beamSearchCompiledMatchesBaselineOutput`(编译路径复现钉死序列);所有
原钉死断言未改。bench:fp32 beam3/beam1、8e4d beam3 抽查,5/5 文本与
gen_tokens 逐字一致(编译 ON 的轮次文本也一致——正确性无问题只是不快)。

### 教训(第四条)

**"理论上该快"的手段要用分解实验定位再下结论**:如果不是把 where/mask
逐项剥掉测,就会误报"编译无用"(其实 -12% 是真的)或误报"scatter 无碍"
(其实它吃掉了全部收益)。阴性结果也值得完整记录——它防止下一个人
重走这条路,并精确指出了框架侧解锁条件(原地 scatter)。

---

## 十一、后续跟进项(Follow-ups)

> 被外部依赖 block 的优化线索。每项记录解锁条件、预期收益和复测步骤,
> 条件成熟后按步骤复测即可,不需要重新调查。

### 1. decode step 编译转正(等 MLX 图内原地 scatter)

- **状态**:blocked,代码已就绪但默认关(`useCompiledStep: false`,
  `FireRedASR2Model.swift`)。详见第十节。
- **解锁条件**(任一,需改 MLX 上游,即 ml-explore/mlx C++ 核心或
  mlx-swift 的绑定,不是我们仓库能解决的):
  1. MLX 提供图内安全的原地 scatter / index_put 原语(`buffer[t] = newKV`
     语义,不物化整 buffer 拷贝);
  2. 或编译图支持动态 shape(KV 可以直接 concat,不需要全容量 buffer +
     `MLX.where`)。
  可考虑去 ml-explore/mlx 提 issue 询问动态 shape 编译路线图。
- **预期收益**(基于第十节分解实测,不是猜测):
  - 每步 decode 省 ~12% 分发开销(26.8ms → 23.6ms);
  - 端到端:长音频(≥10s,decode 占 77-89%)约再快 8-11%,8e4d+beam3
    的 RTF ~0.136 预计可到 ~0.12;短音频收益小(decode 占比低,且
    encoder 稳态成本本就只有 ~0.027s/秒音频,见第十二节);
  - 附加收益:消掉每步 122MB(32 个 `[3,20,249,64]` buffer)的内存
    搬运,降低带宽压力和热节流风险,利好持续解码与并发场景。
- **复测步骤**:
  1. 升级 mlx-swift 后,确认上述能力之一已进入 release;
  2. 打开 `useCompiledStep: true`,跑 `compiledStepMatchesBufferStep`
     和 `beamSearchCompiledMatchesBaselineOutput`(钉死测试,须全绿);
  3. 微基准:同进程 ABBA 交错对比 compiled vs buffer 单步耗时(沿用
     第十节的微基准方法);
  4. 端到端:bench 矩阵(fp32/8e4d × beam1/beam3),同位置批式对比,
     离群单文件复测(测量纪律见第五/九节);
  5. 转正标准:端到端净收益 ≥ 5% 且文本一致,再把默认值改为 true。

---

## 十二、encoder "0.5s 固定成本" 证伪 + warmUp()(2026-08-18)

第九节曾下结论"encoder 有 ~0.5s 与音频长度无关的固定成本,短音频/流式
场景的主要矛盾"。本轮细查后**证伪**:它是进程预热,不是每次调用的固定
成本。已修正第九节,并提供 `warmUp()` 把预热从首个用户请求挪到加载后。

### 调查方法

1. TIMING 把 encoder 拆成 `enc_build`(lazy 构图)与 `enc_eval`(执行):
   build 仅 1-2ms,0.5s 全在 eval —— 排除"Swift 侧图构建开销"嫌疑。
2. 构造**同形状重复矩阵**区分"第几次调用"与"多长输入"两个变量:
   `/tmp/firered-prof`(1.5s×3、10s×2、30s×2)正序,`/tmp/firered-prof2`
   (30s、13s、1.5s×3)反序。

### 数据(冷进程,fp32 beam3)

正序(1.5s 起步):

| 调用序 | 文件 | enc_eval | decode |
|---|---|---|---|
| 1 | 1.5s | 0.546 | 3.968 |
| 2 | 1.5s(同形状) | 0.460 | 0.284 |
| 3 | 1.5s(同形状) | **0.047** | 0.284 |
| 4 | 10s(新形状) | 0.242 | 1.791 |
| 6 | 30s(新形状) | 0.764 | 5.017 |

反序(30s 起步):第 1 次调用 30s enc 0.830;第 4/5 次调用 1.5s 仅
0.144 / 0.041。**慢不慢取决于"第几次调用",不取决于输入长度** ——
预热实锤。

### 结论

1. **热态 encoder 随手长线性,无显著截距**:1.5s→0.04s、10s→0.16-0.24s、
   30s→0.76-0.86s(约 0.027s/秒音频)。第九节的 0.557s(1.5s)是矩阵
   每配置一个进程、短文件恰好排在预热窗口内(前 ~2 次调用)的误读。
2. 预热构成:Metal PSO 编译 + 首次 eval + 分配器,前 ~2 次调用摊销完,
   且**热后对新形状不再慢**(b1 新形状 0.242 即稳态)。decode 预热更贵:
   首次 3.97s vs 稳态 0.28s;首次调用总预热 ~4.2s。
3. **`warmUp(rounds: Int = 2, beamSize: Int = 3)`**(`FireRedASR2Model`):
   加载后跑 2 轮 1.5s 低幅噪声 dummy generate(~1.3s)。`beamSize` 要与
   实际转写一致 —— greedy 和 beam 是不同的内核路径。
   - 效果:首个真实调用 encoder 0.546 → **0.040**(全热);decode
     3.97 → **0.79**(残存 ~0.5s 形状相关成本,dummy 的短解码覆盖不了,
     第二次真实调用即达稳态 0.25)。
   - dummy 用噪声不用静音:静音解码 ~0 token,decode 回路半冷(首轮
     dummy decode 0.29s 说明噪声驱动了真实步数)。
4. bench 新增 `--warmup`(FireRedASR2):得到不含预热的稳态计时。此前
   所有批式 RTF 对短文件略偏悲观(含预热摊入)。

### 验证

- FireRedASR2Tests **15/15**(新增 `warmUpRunsBothBeamPaths`,greedy +
  beam 两路径不崩)。
- `bench --warmup` 7 文件文本与冷跑逐字一致。

### 教训(第五条)

**"长度无关的固定成本"要先分离调用序号与输入形状**:同形状重复 + 反序
对照各一轮,就能看出耗时是"第几次调用"的函数(预热)而不是"多长输入"
的函数(固定成本)。每配置一个进程的批式矩阵会把预热误读成固定成本。
