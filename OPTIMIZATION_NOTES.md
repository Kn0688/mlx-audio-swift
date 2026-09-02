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

### 2. Parakeet 批量与串行的文本对齐(encoder padding 掩码)

- **状态**:未开始,根因已定位(排查过程见十五节"后续"小节)。
  demo 因此回退到逐段串行;库级 `generateBatch` 保留但长音频管线
  不用它。
- **根因**:`ParakeetConformer` 不给 block 传 attention mask,
  `compiledEncoderFeatures` 不传 `lengths`;padding 帧通过 attention
  key 和 conv 边界污染有效帧,丢句尾词。
- **修法**(预期可让批量与串行逐字对齐):
  1. `ParakeetConformer.callAsFunction` 从 `outLengths` 构建加性 key
     mask(`[B,1,1,T]`,padding 位 -1e9)传给每层 block;
  2. block 内 conv 输入对 padding 位清零(`MLX.where(validMask, x, 0)`,
     对齐单条输入尾部 conv 看到的零填充);
  3. `compiledEncoderFeatures` 改为接收 `[features, lengths]` 两个输入;
  4. mel 域保持零填充(掩码后 padding 值只影响 conv 边界,零正好与
     单条输入一致)。
- **验收**:先恢复真实模型冒烟测试(十五节"后续"第 4 条描述的版本),
  要求批量与串行逐字一致;然后 demo 重新启用批量组批(注意按 slice
  全局排序落盘,别再只按批内恢复),真机对比 246s 基线。
- **Canary 注意**:`ParakeetConformer` 被 Canary 共用;只有传入
  `lengths` 且存在短行时掩码才生效,单条/等长输入行为不变。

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

---

## 十三、iOS 真机长音频转写:从反复崩溃到 RTF 0.015(2026-08-20)

> 场景:`Examples/MLXSTTDemo`(XcodeGen 工程,参照 SenseTranscription,
> onnxruntime → MLX),iPhone(iOS 26,7GB 内存,GPU maxWorkingSet 5461MB),
> Parakeet 8bit,1 小时 TED 英文(实际 3456.8s,44.1k 立体声 m4a)。
> 本节所有结论都有真机日志支撑;定位手段是"全路径落盘日志 + 分段分解
> 计时",不是猜。

### 最终数据(同一文件,跨版本对比)

| 阶段 | 首次能跑通的版本 | 最终版本 | 倍数 |
|---|---|---|---|
| 总耗时(点击→完成) | 19 min | **81 s** | 14× |
| 纯推理(381 段累计) | 186 s | 50.7 s(RTF **0.015**) | 3.7× |
| VAD 切分(每 10 分钟切片) | ~22 s | **4 s** | 5.5× |
| 音频解码(44.1k→16k 单声道) | 45 s | **1.3 s** | 35× |
| 段间 return 延迟 | 0→5s 锯齿增长 | **0.00 s** | 消除 |
| 内存 | GPU cache 无限涨 → ~25min 被 jetsam | cache 平顶 511MB,phys 恒定 ~1.4GB | 稳定 |

### 问题清单与修复(按发现顺序)

1. **全量读音频 OOM(SIGABRT)**:库的 `loadAudioArray` 把整文件按源格式
   读进一个 AVAudioPCMBuffer——4h 44.1k 立体声 float32 ≈ 5.5GB,8GB 设备
   直接被杀。修复:**解码流式写临时 PCM 文件**(120s/块,显式 vDSP 降混
   → AVAudioConverter 重采样),VAD/识别再按 10 分钟切片读回,段就绪立即
   解码释放。峰值内存与音频时长解耦。(对齐 SenseTranscription 的结构:
   它从不在内存里持有整段 16kHz 数组。)

2. **VAD 走网络下载卡死**:Silero VAD 仅 2MB,但 `fromPretrained` 每次
   都要解析远端 revision,镜像网络一卡就无限干等。修复:模型直接打进
   bundle(`SileroVAD.fromModelDirectory`),网络仅作兜底。

3. **MLX GPU buffer cache 无限增长 → jetsam(本节最重要的一条)**:
   VAD 段长各不相同,MLX 的 buffer cache 按尺寸缓存显存块,尺寸一直出新
   就无限增长——实测 **~14MB/段**,50 段 1271MB、100 段 1963MB,约 25
   分钟后被 SIGKILL。**jetsam 无信号可捕获**(CrashCatcher 接不到),现象
   就是"日志戛然而止 + 下次启动出现新 session"。修复一行:
   `Memory.cacheLimit = 512 * 1024 * 1024`(超上限后下次分配自动回收最旧
   缓存块)。512MB 的选择依据:单段(≤20s)稳态工作集 ~150MB(active
   787MB / peak 935MB),512MB 已在回收空闲路径,推理耗时不降;更大只
   占内存不产性能。**任何变长输入的长时 MLX 任务都应设置此上限。**

4. **AAC `file.length` 是估算值**:20 分钟文件元数据报 1200.0s,实际只
   解码出 1151.9s;按估算值读尾部时 `AVAudioFile.read` 返回失败且不带
   NSError(Swift 侧抛 `_GenericObjCError.nilError`)。修复:读失败记日志
   按 EOF 处理。推论:**时长元数据只能用于进度显示,不能用于循环控制。**

5. **Debug 构建的标量降混慢 400 倍**:逐样本 Swift 循环在 -Onone 下不
   向量化——4h 音频降混实测 172.5s(-O 下 0.4s)。真机调试默认 Debug,
   所以这不是理论问题。修复:vDSP(`vDSP_vadd` + `vDSP_vsmul`),预编译
   与优化级别无关,Debug 下 0.18s。**数值热点循环不要用裸 Swift 循环,
   尤其当用户以 Debug 构建运行时。**

6. **SwiftUI 大文本渲染拖垮主线程,还抢 GPU**:
   - 症状:每段墙钟从 0.55s 平滑涨到 5s+,锯齿回落;纯推理时间全程
     恒定。
   - 分解计时(`sched`/`infer`/`return` 三段打点)定位:增长全部在
     `return`——推理完成后的结果回主线程的等待,即主线程被渲染占满。
   - 两个来源:结果 `Text` 开了 `.textSelection(.enabled)`(大文本走
     TextKit 全量排版,文本越长每段重排越慢,O(N²) 总耗时);日志面板
     每行发布,同样越涨越慢。
   - 修复:转写中结果**不发布 UI**,按段追加写文件;日志只写文件,
     面板改为手动刷新快照。
   - 附带发现:UI 渲染和 MLX 推理共享 GPU——渲染负载下来后,**纯推理
     本身也从 186s 降到 56s**(同文件同模型)。在真机上,UI 不是"推理
     之外"的开销,它会直接拖慢推理。

7. **Silero VAD 批量化(库级,`MLXAudioVAD`)**:旧路径每个 512 样本
   窗口单独建图+派发(10 分钟切片 = 18750 次,~1.2ms/次,纯调度开销)。
   利用"卷积栈把每个窗口压成 1 帧"的结构,把 W 个窗口重排成长度 W 的
   序列让 LSTM 一次跑完(窗口即时间步,与逐窗递推数学等价)。
   `predictProba` 新增 `windowBatch: Int = 1024` 参数,`windowBatch: 1`
   保留逐窗路径作对照。真机 10 分钟切片 22s → **4s**。
   - 注意:Mac 基准噪声极大(同配置两次差 4 倍,cache 污染),批量大小
     ≥32 后桌面端收益看不清;真机收益是确定的。**这类派发开销优化以真机
     数据为准。**

### 验证

- VAD 等价性:`predictProbaBatchedMatchesSequential`(随机权重,合成音频,
  刻意不整除的批量)批量 vs 逐窗逐样本 diff < 1e-5,`SileroVADModelTests`
  9/9。
- 真机回归:1h 英文全程 0 崩溃,`mem[segment N]` 每 25 段采样 cache
  平顶 511MB、phys 1350~1420MB 无趋势。

### 测量纪律补充(第六条)

- **真机对比必须先记录设备状态**:同代码同模型,仅因机身热状态/电量
  不同,每 token 推理成本可差 67%(1.8ms vs 3.0ms/字符,两次会话各自
  全程恒定)。demo 现在每次转写开始记录 battery/thermal/LPM。
- **分解计时优于总耗时**:把"段耗时"拆成 sched/infer/return 后,一次
  运行就排除了推理和调度,直接定位到渲染;没有分解时这个问题被错误
  怀疑过内存、VAD、文件写三轮。
- **jetsam(SIGKILL)不可捕获**:能捕获信号不代表进程不会被杀;"日志
  中断点 + 无 CRASH 行 + cache 单调增长"即可确诊。

### 剩余已知限制(demo 级,不阻塞)

- VAD 按 10 分钟切片,片边界若恰在语音中间可能切掉/重复一两个字
  (SenseTranscription 是连续流式喂 VAD,无此问题)。
- 无转写取消按钮;`Memory.memoryLimit`(硬上限,jetsam 保险丝)未启用,
  当前 phys 1.4GB 余量充足。

## 十四、VAD/解码流水线化:一次完整的负结果(2026-08-20)

VAD 切片占串行长音频转写的 ~1/3(3h40 英文:108s / 330s)。尝试把第 N+1
片的 VAD 与第 N 片的解码重叠,四轮真机实验后**判定为负结果并回退**,demo
保持"逐片串行"。

### 尝试与数据(同一 3h40 文件,iPhone)

| 方案 | 与 VAD 重叠的段的速率(每秒音频耗时) | 无重叠段 | 墙钟 |
|---|---|---|---|
| 串行基线 | — | 0.0167(冷机) | 330s |
| GPU VAD + 即时 collect(带锁等待) | 0.067(3.5x 慢) | 0.019 | 328s |
| CPU VAD + 两阶段 collect | 0.067 | 0.019 | 339s |
| GPU VAD + 两阶段 collect | 0.071 | 0.019 | 336s |

劣化精确锁定在"窗口前 ~6s"(= VAD 执行时段),之后立即满速。

### 逐层排除的过程(教训:每个假设都要能证伪)

1. **GPU 时间片争用**(最初假设)→ 换 CPU 跑 VAD,劣化不变,排除。
2. **CPU 核被 BLAS 占满饿死解码派发线程** → `VECLIB_MAXIMUM_THREADS=2`
   无效,排除。
3. **mlx-swift 全局 evalLock 持锁等待**(真实存在):所有阻塞式读取
   (`eval`/`asArray`/`item`/`synchronize`)持进程级锁直到图执行完。
   流水线版 VAD 的收尾 `asArray` 持锁 ~6s/片,期间 decoder 的提交全部
   阻塞。**修法**:库里把 `segmentSpeech` 拆成 `submitSpeechSlice`
   (建图 + `asyncEval`,立即返回)与 `collectSpeechSegments`(物化 +
   切段);demo 提前一片提交,解码完当前片后再 collect——collect 实测
   0.00s,锁不再被持有。**但劣化依旧**,锁只是第二因。
4. 最终剩余解释:**MLX C++ 调度器/分配器内部串行化**——任意并发执行的
   图共享内部分配器锁等全局状态,userspace 无法绕过。此为推测,未在
   MLX 源码层面确证。

### 过程中顺手修的真 bug(保留)

- **iOS 上 VAD CPU 前向必崩**:mlx-swift 的 `MLXNN.relu` 是 `compile()`
  包装的,iOS 版 MLX 走 `no_cpu` 后端没有 CPU JIT 编译器,CPU eval 到
  Compiled 原语即抛错;报错后数组 buffer 为空,旧代码直接 `asArray`
  读空指针 SIGSEGV。修复:SileroVAD 前向改用原生 `maximum(x, 0)`(8 处,
  数学等价);`detectSpeechRuns` 在读数据前 `eval` + `withError` 的
  `error.check()`,MLX 层错误转成 Swift throw 而不是段错误。
- 模拟器无法验证 MLX:iOS Simulator 上 MLX 的 Metal 设备初始化会
  `std::string(nil)` abort(`MTLDevice.architecture.name` 为 nil,可用
  `MLX_METAL_GPU_ARCH` 环境变量绕过),绕过后又撞 heap 限制——MLX 的
  统一内存把所有数组(含 CPU 流的)分配为 Metal buffer,模拟器禁止
  非 Private heap。结论:MLX 目前在 iOS 模拟器上跑不了任何计算。

### 复测条件

若未来 MLX 改善跨图并发(调度器/分配器粒度细化),可用库的
`submitSpeechSlice`/`collectSpeechSegments` 两阶段 API 重开流水线,
预期收益上限 = VAD 串行耗时(当前 ~5s/600s 片 ≈ 总时长 1/3)。判断指标:
重叠窗口内每秒音频 decode 耗时是否回到窗口外水平(~0.019)。

## 十五、Parakeet 段间批处理:decode -34%,RTF 0.017→0.011(2026-08-20)

串行逐段解码是**派发瓶颈**而非算力瓶颈:RNNT/TDT 每 token 一轮
"构图→提交→同步读回",单段 ~0.15s 中 90%+ 是 CPU 派发与 GPU↔CPU 同步
延迟,GPU 利用率很低(真机跑 3h40 机身几乎不热)。

### 做法

库里已有现成的批量路径,这次只是让长音频管线用上它:

- `ParakeetModel.generateBatch`:编码器按 batch 一次前向(compiled
  encoder),TDT hybrid 解码器每一轮对所有活跃序列只做一次 joint 前向 +
  一次同步读回,派发/同步成本被 batch 内所有段分摊。
- demo(MLXSTTDemo)对每个 VAD 切片的段不再逐段 `generate`,改为
  **按长度排序装箱 + padding 后样本数预算(3.5M ≈ 220s 音频)动态组批**,
  批上限 32。两个要点缺一不可:
  - **不排序直接按顺序切批**,批内长度参差,全部 pad 到最长段,实测
    padding 浪费 ~1.8 倍,批量的收益被抵消殆尽(折算速率与串行持平);
  - **不定预算直接 32 一批**,长段批的瞬时 active memory 冲到 2.8GB
    (基线 787MB),真机直接 jetsam(日志无 CRASH 行、戛然而止)。

### 结果(同一 3h40 英文文件,iPhone,段落数 1386)

| 版本 | 墙钟 | 推理 | RTF | active 峰值 |
|---|---|---|---|---|
| 串行逐段(冷机) | 330s | 215.5s | 0.017 | ~950MB |
| 批量(排序+预算装箱) | **246s(-25%)** | **142.0s(-34%)** | **0.011** | 1.8GB,平稳 |

正确性:`ParakeetBatchParityTests`(批量 vs 逐段文本一致)17/17。

### 新的瓶颈结构

批量后 VAD 串行切分(~98s)重新占墙钟的 ~40%。第十四节的负结果是在
"解码派发敏感"的前提下测的;批量后解码变成长 GPU 突发、对调度干扰
不再敏感,**VAD 流水线化在新结构下可能重新成立**——如需再榨,这是
下一个实验(预期上限 ~-30%:246s → ~150s)。

### 后续:文本抽查暴露质量问题,demo 回退串行(2026-08-21)

批量版第一次文本抽查(`mlx_en_3h40.txt` 串行 vs `_2` 批量)发现两类
问题,**demo 已回退到逐段串行解码**;库级 `generateBatch` 保留(问题
在 encoder,不在批量 API 本身)。

1. **demo 组批恢复 bug(修复过,随回退移除)**:批内
   `sorted(by: offset)` 只恢复单个 batch 内的顺序,文本却按 batch
   (长度分组)顺序追加 → 全局乱序(3h40 文件里电池演讲混进 polio
   演讲)。**教训:批量化验收必须抽查文本内容与顺序,只看速度、段数、
   内存不够;而且 17 个 fixture 等价测试全绿也没能防住——见第 4 条。**
2. **库级批量尾部词丢失(未修,转跟进项十一.2)**:真实模型三路径
   实验(serial / hybrid plain / hybrid compiled):
   - hybrid 批量 **B=1(无 padding)与 serial 逐字一致** → 解码逻辑
     本身无差异;
   - B>1 时丢句尾词(`begins in` → `begins`、`How much fun?` → 空);
   - 根因:**encoder 不做 padding 掩码**——`ParakeetConformerBlock` 的
     `mask` 参数存在但 `ParakeetConformer` 从未传入;compiled encoder
     路径(`compiledEncoderFeatures`)甚至连 `lengths` 都没传。padding
     帧通过 attention(作为 key 参与 softmax)和 conv(核跨越边界)
     污染有效帧;
   - padding **值**的实验(均未解决,因为值不是关键):per-bin min
     (静音代理)和解析静音帧(`log(guard)` 经该行归一化)结果一致,
     反而在静音段产生幻听;零填充(mean 能量)丢尾词。
3. **compiled batch step 实验(已实现并验证等价,随回退移除,未保留
   代码)**:把 hybrid 每轮融成一张 `compile` 图,固定 batch + 图内
   `where` 提交 LSTM 状态(替代每轮 O(B) 切片/concat 的 gather/merge)。
   fixture 31/31 全绿,真实模型 compiled==plain 逐字一致;真机 A/B
   因 thermal=fair 起步被热状态污染,未定论。若批量重新启用,可按
   本节思路重做,工作量约半天。
4. **fixture 盲区(教训第七条)**:`ParakeetBatchParityTests` 的零权重
   玩具模型每行输出相同,**测不出行交叉、顺序错乱和数值漂移**。真实
   模型冒烟测试(8 段不同语音、长度乱序装箱、排列不变性断言、
   B=1 探针)在本轮编写并发挥了决定性作用,随回退一并移除;**恢复
   批量时必须先恢复该测试**。

回退后 demo 与串行逐字对齐,3h40 墙钟回到 ~330s。批量及其后续优化
(compiled step、VAD 流水线复测)全部以"先修 encoder 掩码"为前提。

## 十六、Silero VAD:compile() 步进 + gather 取窗,VAD 再快 ~2x(2026-08-21)

### 背景

demo 回退串行解码后(十五节),3h40 英文文件 iPhone 墙钟 ~330s 的
构成:推理 ~215-230s,**VAD ~98s(42%)**;中文 3h48 文件 VAD ~147s
(decode 2893s,占比 5%)。VAD 在快解码器(parakeet)场景成为
相对瓶颈。

### 诊断:瓶颈是每张图的节点数,不是批次固定开销

MLX Swift 的 `LSTM`(Recurrent.swift)把时序循环**展开进计算图**:
每窗 ~15 个节点(1 addMM + split + 3 sigmoid + tanh + mul/add),600s
切片 18750 窗 ≈ 28 万节点。windowBatch 扫描(Mac GPU,600s 噪声):

| windowBatch | 耗时 |
|---|---|
| 256 | 5.47 s |
| 1024 | 4.98 s |
| 4096 | 7.13 s |
| 8192 | 9.85 s |
| 全量单图 | 7.40 s |

批次越大越慢 → 每批固定开销可忽略,成本 ∝ 节点数(图构建 + 派发)。
**调 windowBatch 是死路,要减少每窗节点数。**

### 做法(SileroVAD.swift `predictProba` 批量路径)

1. **compile() 包住每批步进**:`compile { (windows, state) in branch(...) }`。
   关键机制(读 Transforms+Compile.swift 源码确认):编译图缓存以
   `CompiledFunction` 实例 id 为键,**缓存命中时完全跳过 Swift 侧图
   重建**,直接 kernel 派发,且逐元素算子被 Metal JIT 融合。因此编译
   闭包必须活得比一次 `predictProba` 调用久——缓存挂在模型/进程上,
   不能在函数内临时创建。
2. **gather 取窗替代逐窗切片**:原来每批 1024 个 slice 节点 + stack;
   现在一张预算好的索引矩阵(按批复用,每批只做一次标量加法)+
   一次 `take`,~4 个节点。
3. **零 LSTM 状态 ≡ nil 状态(位级一致)**:`addMM(x, 0, Wh)` 精确等于
   `x`,`sigmoid(f)*0 + i*g == i*g` —— 首批传 `zeros([2, n, 128])`,
   编译签名恒定。
4. **末批 padding 到满批**(编译图形状固定):gather 索引 clamp 到
   数组尾,多余概率切片丢弃,被污染的 LSTM 状态直接弃用(末批之后
   没有后续批)。
5. **仅 GPU 启用**(`Device.defaultDevice() == .gpu`),CPU 回退非
   编译路径——MLX 没有 CPU 编译后端(参见 iOS relu 崩溃修复)。

### 结果(Mac GPU,600s / 18750 窗,真实模型)

| 版本 | 耗时 | 与串行路径 max|diff| |
|---|---|---|
| 改前(wb=1024) | 4.98 s | — |
| compile+gather(wb=1024) | **2.5 s** | 3.6e-06 |

compiled wb 扫描:512→2.8s,1024→2.6s,2048→5.2s,4096→11.0s
(编译大图成本超线性),**wb=1024 仍是最优默认值**。
真机预期:VAD ~98s → ~50s,EN 3h40 墙钟 ~330s → ~280s。

### 坑:CompiledFunction 析构竞态(SIGILL)

实例级缓存时测试进程**不确定崩溃**(EXC_CRASH/SIGILL,崩溃线程在
`mlx::core::array::ArrayDesc::~ArrayDesc` 的 unordered_map 插入里):
`CompiledFunction.deinit` → `mlx_detail_compile_erase` 与图拆除在
worker 线程上竞态。修复:**编译闭包进程级常驻**(`CompiledStepCache`,
键 = `ObjectIdentifier(branch)` + 形状——闭包强引用 branch,地址即
键永久有效,不会撞上复用地址)。缓存条目钉住模型权重,VAD 实例实际
是长生命周期单例,可接受。排查教训:**xcodebuild 测试失败先看是不是
编译错误**(本轮把 Swift 6 静态属性并发报错误判成崩溃复现,白跑数轮);
print 定位要写 stderr(stdout 重定向到管道时是块缓冲,崩溃会丢尾部)。

### 验证

`SileroVADModelTests` 10/10 连续三轮全绿(改前该套件因崩溃无法完整
跑完);demo iOS 构建通过;真机回归待跑。

---

## 十七、FireRedASR2 段间批量 decode:iPhone RTF 0.209 → 0.165(2026-08-21)

### 背景

FireRedASR2 的 decode 是 dispatch-bound:每 token ~350 个小 kernel(见
第六节候选 3 的分解),iPhone 串行跑 3h48 中文 RTF 0.209,且中段热降频
明显(1.23s → 2.12s/段)。十五节 Parakeet 已验证段间批量有效
(decode -34%);FireRed 是自回归 beam search,单步成本几乎不随行数
涨,理论上比 Parakeet 更适合批量。

### A. decoder self-attn QKV 融合

`w_qs`/`w_ks`/`w_vs` 三个独立 4bit Linear 在加载时(sanitize 阶段)合并
成单个 `w_qkv`,每步每层少 2 次 GEMM 派发。仓库权重格式不变,纯加载时
变换。新增 `FireRedASR2DecoderSelfAttention` 承载融合路径。

### B. 批量 beam search(库级)

1. **cross-attn additive mask 管道**:
   `FireRedASR2DecoderMultiHeadAttention.attend` 增加 `additiveMask:`
   参数(与原 mask 二选一),`decodeOneStepBuffered` / `DecoderLayer.step`
   一路透传。
2. **`beamSearchBatch`**:行 = 段 × beam,段主序(s0b0, s0b1, …)。
   - cross KV 用 `repeated(axis:1)` 展开 beam 维——**axis:0 会产生
     s0…sN, s0…sN 的交错序,和段主序的行对不上**,这是一个专门注释
     钉住的坑;
   - 加性 cross mask `[B,1,1,Tmax]` 只预算一次,贯穿整个 decode;
   - 每段独立 cap(`min(T, T*4/100*8+8)`),到顶的段冻结、后续步只补
     EOS(因此原始 sequence 尾部可能带多余 EOS,由 generate 层统一
     trim——这是批量路径的约定,测试按 trim 后比较);
   - self-KV 复用第八节的预分配 buffer,批量只是行数变大。
3. **`generateBatch`**:encoder 仍逐段(conformer 无 padding mask,
   不动),encoder 输出 padding 到等长 + `validMask`,进
   `beamSearchBatch`;输出按输入顺序返回。
4. **`warmUpBatch`**:批量路径的 shape 串行 warmup 摸不到,冷启动首批
   要 ~30s Metal PSO 编译,必须预热;GEMM kernel 按行数对齐类选择,
   所以预热要用真实 batchSize。

### demo 侧(MLXSTTDemo)

- FireRed 选中时出现「批量大小」步进器(1-16,默认 4);
- 段按长度升序排序装箱(padding 浪费最小),整批结果**缓冲到 slice
  级数组、全 slice 解码完按时间序统一落盘**(见下面的坑);
- mem guard:phys > 3000MB 时该组退回串行;
- 每 25 段日志带 thermal 状态。

### 结果

Mac(10min,42 段,beam3,真实模型):

| batch | 耗时 | 加速 | 与串行逐字一致 |
|---|---|---|---|
| 1(串行) | 126.6 s | 1x | — |
| 4 | 88.2 s | 1.4x | 42/42 |
| **8** | **61.8 s** | **2.0x(甜点)** | 42/42 |
| 16 | 71.6 s | 1.8x(变差) | 42/42 |

每步成本:B=3 → 26ms,B=30 → 40ms(+mask 45ms)。batch16 变差的两个
原因:每步随行数涨价 ~1.5x;批内步数由最慢段决定,批越大尾部浪费越多。
批量后耗时构成:decode ~44s + encoder ~17.5s(encoder 成为下一个杠杆,
但需要 conformer padding mask,未动)。

iPhone(3h48,1732 段,beam3,batch2):RTF 0.209 → **0.165**(1.27x)。
thermal 第 51 段(~1 分钟)就进 fair,之后 serious 为主,后半程每批
慢 ~50%——热降频吃掉了部分批量收益。内存:active 稳定 1187MB,phys
峰值 2.4GB,全程无 mem guard 触发。

内存预估(fp32 KV,最坏 N × 20s 段):cross-KV 每行 82MB × N×3 行是
主项——batch2 实测 phys 峰值 2.4GB,batch4 预估 2.9~3.2GB(jetsam
边缘,mem guard 兜底)。

### 坑:demo 组间未回排,transcript 按长度乱序

第一版 demo 只在**每个 batch 组内**按原始序号回排,组间仍是长度序
→ 2min transcript 开场白跑到文中,整篇按段长排名排列。Mac 上库级
parity 测试(generateBatch 自然序 vs 串行 42/42 逐字一致)抓不住它
——bug 在 demo 的装箱/回写包装层,库返回的顺序本来就是对的。修复:
slice 级缓冲,全 slice 解码完按时间序统一落盘(十一节第 2 条曾给
Parakeet 预警过同一个坑:"注意按 slice 全局排序落盘,别再只按批内
恢复"——FireRed 侧还是踩了一次,教训坐实)。

**教训:包装层的顺序/映射逻辑必须端到端验证,库级 parity 必要不充分。**

### 能耗/热结构(手机收益打折的原因 + 下一步方向)

发热 = 能耗,大头是 **DRAM 搬运**而非乘加。decoder 每 token 步要搬:
权重重读 ~210MB(4bit 解压)+ cross-KV 重读 ~246MB/段(beam3 tiling
存三份读三份)+ self-KV ~83MB → 单段 decode 总流量 ~90GB;iPhone 带宽
~100GB/s,纯搬运就 ~1s/段,与实测单段耗时吻合——**decode 是纯带宽
瓶颈**。批量摊薄了权重流量(每步一次摊 N 段)但摊不掉 cross-KV(每行
各读各的),这是批量收益在手机上进一步被压缩的原因之一。

### 后续候选(本节新增,按预期收益排序)

1. ~~cross-KV 按 beam 共享~~ **已完成(见本节末尾"增补")**;
2. **KV buffer fp32 → fp16**:self/cross KV 流量再减半;
3. **encoder 批量**:需 conformer padding mask(参考十一节 Parakeet
   的修法),Mac 上可再省 ~17.5s/10min,风险中。

### 增补:cross-KV 按 beam 共享落地(同日)

做法:cross-KV 不再按 beam tile(beamSearchBatch 里每段只留一份
`[S,H,Tmax,dK]`),beam 维折进 SDPA 的**查询序列轴**
(`[S*B,H,1,dK] → [S,H,B,dK]`,各 beam 作为独立 query position 共享
同段 KV;`Tq*beamFold ≤ 8` 保持在 Metal SDPA vector kernel 范围内)。

两个坑:
1. 把 beam 折进 **head 轴**(标准 GQA `[S,H*B,1,dK]`,gqa_factor=beam)
   数学等价(头映射 `i // beam` 已对 C++ 源码核实),但实测 batch8
   10min 61.8s → 148.8s(**慢 2.4x**)——GQA vector kernel 在这个
   shape 上远不如普通 batched vector kernel,弃用;
2. 折进序列轴的 5-D 形式 `[S,H,1,B,dK]` 被 mlx-c 绑定的 rank-4 断言
   拒绝(`fast.cpp:629`),必须 squeeze 成 rank-4 `[S,H,B,dK]`。

结果(Mac,10min/42 段,beam3):batch8 62.6s(与 tile 版持平,
Mac 本来就不缺带宽),**峰值 RSS 1.44GB**(tile 版光 cross-KV 理论
~2GB);2min batch2 vs 串行 10/10 逐字一致,`beamSearchBatchMatchesSerial`
等 17/17 单测全绿。真机收益预期:cross-attn 每步 KV 读流量 ÷3,
缓解带宽瓶颈与热降频。

### 增补2:decoder KV fp16(同日)

做法:self-attn QKV 与 cross-attn Q/K/V 投影出口统一 `.asType(.float16)`
(QKV 在融合张量上只 cast 一次,拆开再 cast 每层每步要多 2 次派发),
KV buffer 按 fp16 分配;残差流、LayerNorm、logits 保持 fp32。
**注意 SDPA 要求 q/k/v 同 dtype**——混合 dtype 会被 astype 成公共类型,
等于每步把 KV 物化回 fp32,流量反而没省;mask dtype 也必须能 promote
到输出类型(fp32 mask + fp16 qkv 直接 fatal,批量路径 crossMask 改
fp16、负值用 -3e4 避免 fp16 溢出成 -inf)。

结果(Mac):2min/10min 与 fp32 全部逐字一致(10/10、42/42);
串行 10.6s → 9.5s,但 batch8 62.6s → 68.4s(**+10%,每层每步 2 次
cast 派发在 dispatch-bound 的 Mac 上是净损**)。

结果(真机 iPhone,3h48/1732 段,beam3+batch4):**RTF 0.132 →
0.118(-10.6%),phys 峰值 2.4GB → 1.97GB,无 mem guard**——与 Mac
相反,手机是带宽/功耗瓶颈,KV 读流量减半直接兑现为速度,cast 派发
开销可忽略。质量:与 fp32 全文 69526 字仅 5 处差异(0.007%),且
其中 4 处是 fp16 把 fp32 听错的 "n to n" 修正为 "end to end"。
fp16 KV 保留。

### 增补3:decoder 隐状态全程 fp16(同日)

动机:增补2 留下每层每步 2 次 cast(QKV 出口 + cross-query 出口,
32 次/步)。做法:decode 隐状态在 fp16 下贯穿 16 层——embedding+pe
出口 cast 一次,层内零 cast(所有投影 matmul 随之跑 fp16,4bit
权重直接反量化到 fp16),最终 layerNormOut+logits 前 cast 回 fp32
保 beam 打分精度;cast 32 次/步 → 2 次/步。投影出口的 cast 改为
条件式(`asFP16IfNeeded`,已是 fp16 则跳过),非量化权重时隐状态
自动保持 fp32(MLX matmul 要求两侧同 dtype,`wQkv is
QuantizedLinear` 判定)。

结果(Mac,10min/42 段,beam3):串行 59.6s(fp32 串行 126.6s,
**2.1x**),batch8 25.6s(fp16 KV 版 68.4s,**2.7x**;fp32 串行的
**4.9x**);文本与 fp32 42/42 逐字一致,单测 17/17。

结果(真机):**无收益**——beam3+batch4 3h48 RTF 0.126(与 fp16
KV 版的 0.118 在降频噪声内持平,开局未降频段 0.76 vs 0.74 s/seg
基本相同)。原因:decoder 是 4bit 量化,每步 matmul 的成本大头是
读 4bit 权重,与激活 dtype 无关;fp16 只砍激活带宽,而 batch12 的
激活本来就很小。Mac 的 2.7x 来自省派发 + fp16 GEMM,真机这两者都
不是瓶颈。保留(真机无损、桌面收益大、已验证文本一致)。

附 beam2 实验(真机,同音频):RTF 0.118 → 0.108(-8.5%),尾部
降频明显缓和(每步计算量 -33%);但文本漂移 1.0%(244 处/700 字),
抽样判断 beam3 明显更准的点多于 beam2(`bet→bad`、`aime→aimean`
等),**默认维持 beam3**,beam2 仅作为可选速度档。beam 数对内存
几乎无影响(cross-KV 已按段共享,self-KV 占比小),beam2 phys 峰值
2.04GB 与 beam3 持平。

真机 RTF 全链路(3h48,iPhone,beam3):串行 fp32 0.209 → batch2
(tiled)0.165 → batch4+GQA 0.132 → +fp16 KV **0.118**(最终配置)。

### 增补4:热约束边界确认——batch8 / compiled step / 温控调速均无效(次日)

增补3 之后围绕"真机 RTF 能否破 0.118"做了三个实验,全部失败,
但失败方式把真机瓶颈彻底钉死了:**RTF ~0.12 是该设备 beam3+batch4
下的热力学终点,只有降低每 token 真实能耗才能再快**。

1. **batch8(库零改动,仅调批量)**:RTF 0.122。开局未降频段
   0.64~0.69 s/seg(batch4 是 0.73~0.76,快 13%——总步数减半、
   权重读取摊薄的理论收益都在),但每步瞬时功耗更高,thermal
   serious 从 58~64 涨到 76,降频更深更久,收益被全部吃回。
   phys 峰值 2.37GB 无 guard,内存不是障碍,热才是。
2. **批量 compiled step**(`makeCompiledDecodeStep(crossMask:
   crossBeamFold:)` + `beamSearchBatch`/`generateBatch` 的
   `useCompiledStep` 开关,opt-in 默认 false):整步一张图、
   where-scatter 更新 KV。Mac 10min batch8 25.6s → 30.0s(+17%);
   真机 RTF 0.118 → 0.144(+22%),**开局未降频段就已慢 12%**——
   where-scatter 每步全量复制 KV buffer 的流量 + 每组 Tmax 不同
   触发的重 trace,双端都超过省下的 ~350 次/步派发。文本 42/42
   逐字一致(实现正确,仅性能不成立)。保留开关,**等 MLX 支持
   图内原地 scatter 再复测**(与串行 compiled step 的遗留结论合并)。
3. **温控调速(demo 侧 bang-bang 调速器:serious +100ms/batch、
   nominal -50ms、上限 1500ms)**:推理时间持平(RTF 0.122),但
   休眠 619.5s 纯亏,墙钟 +10 分钟;调速器顶到上限后 thermal 依然
   全程 serious。教训:**系统 thermalState 由累积温度决定,惯性
   极大,15~20% 的占空比让步对温度无影响**;要真压温度得 ~50%
   占空比,亏的时间超过降频罚款。代码已回退。

三个实验的共同解读:真机上 decode 的墙钟 ≈ 可持续功耗预算 ÷
每 token 能耗。batch8/compiled/fp16 隐状态只省开销或抬高瞬时功耗,
不碰每 token 能耗;fp16 KV(减字节流量)和 beam2(减计算量)有效,
正是因为它们直接降低了每 token 能耗。

### 增补5:encoder fp16 实验——MLX fp16 量化 GEMM 宽矩阵净亏(同日)

背景:decode 优化到 0.118 后,encoder(Mac 串行实测 13.4s/10min,
占 27%;批量管线里占比过半,且真机上每段 ~0.3-0.5s)成为最大剩余项。
encoder 权重是 int8 量化(QuantizedLinear),理论上可像 decoder 一样
让 fp16 激活贯穿(反量化直接出 fp16、ALU 翻倍、带宽减半)。

做法与结果(Mac,10min):加载时把 encoder 非量化 fp32 参数
(LN/位置偏置/Linear bias;量化 scales 与 conv 权重保留 fp32)预转
fp16,激活链修 dtype(0.5 标量、relShift 零垫、padRight、posEmb)。
**文本 42/42 逐字一致**,但 encoder 13.4s → 23.5s(+75%)。分诊:
conv 岛 fp32 → 31.6s(岛间 cast 更亏);仅 attention fp16 → 15.2s
(+13%)。**每个模块的 fp16 都是净亏**——MLX int8→fp16 反量化 GEMM
在宽矩阵(M≈帧数 2000)上全面慢于 fp32 qmm;decoder fp16 胜在
瘦矩阵(M≤24),两者是不同内核路径。且 encoder 权重每段只读一次
(~6ms),本来就不是带宽瓶颈而是 ALU 瓶颈,fp16 的唯一卖点就是
内核吞吐,内核不行则满盘皆输。代码已全部回退。

结论:encoder 优化只剩**批量**(结构性摊薄,不赌内核)一条路,
风险中(conformer padding mask,参考十一节 Parakeet)。

### 增补6:encoder 批量实验——双端零收益,已回退(次日)

增补5 断定"encoder 只剩批量一条路",做完验证后是**负结果**:

实现:encoder 加 padding mask(self-attention 掩 padding key +
depthwise conv 前清零 padding 位;subsampling 是纯 valid conv,有效
前缀与批量行同源;输出长度闭式公式),`generateBatch` 改一次批量
前向。parity 完全正确(tiny 模型 allclose<1e-4,Mac 10min 真实模型
42/42 逐字一致)。

性能:
- **Mac**:encoder 9.27s→10.30s(+11%,总 28.0→30.0s)。dispatch
  节省(Mac CPU 快,~1ms/段)抵不过宽 M int8 qmm 效率损失 + 4 倍
  relShift/注意力中间带宽——与增补5 fp16 的失败同根。
- **真机**(iPhone,3h48/1732 段,batch4):enc 489s(≈0.28s/段),
  与逐段编码估算持平;RTF 0.120 vs 基线 0.118(噪声内)。**"真机
  encoder 是 dispatch 瓶颈"的假设被证伪**:encoder 在真机同样是
  算力/带宽瓶颈,批量不减 FLOPs。
- **事故**:首版真机跑到 segment 103 闪退(jetsam,无 ips)。排查:
  Mac 全长复现两次干净跑完、峰值 RSS 1635MB 平坦,排除代码 bug;
  4×20s 批量编码的 fp32 中间矩阵(matrixBD [4,20,500,999]≈160MB +
  relShift 拷贝等)瞬时 ~0.5GB,叠加常驻 ~2.0GB 顶过 jetsam 线
  (历史数据:1.97GB 峰值能活,~2.0GB+尖峰被杀)。加 4096 帧编码
  子批预算(长组拆 2+2)后全程跑完(phys 1743-2075MB),但子批把
  dispatch 收益又砍掉一半——两头落空。

结论:encoder 优化在 MLX 现有内核下**没有可行的加速路径**
(fp16 净亏见增补5,批量零收益见本节),代码已全部回退,encoder
维持逐段 fp32。保留的产出:`generateBatch` 的 `lastBatchTiming`
(每批 fbank/pad/encoder/decode 墙钟)+ `FIRERED_TIMING` 的
TIMING-BATCH 输出 + demo 每批 `batch start`/`batch split` 日志和
2100MB mem guard(原 3000,高于实际 jetsam 线形同虚设)。
**至此 FireRedASR2 的优化空间已基本穷尽**,RTF 0.118 为终点;
剩余理论空间在 MLX 内核侧(图内原地 scatter、宽 M 量化 GEMM)。

### 增补7:图内原地 scatter(捐赠覆盖)——机制打通,真机持平,优化线收官(2026-08-22)

第六节候选 1 的后续:compiled step 的 KV 更新从 `where(writeMask,…)`
(可融合但每步全量读写 cache,真机 RTF 0.144 反而最慢)改为
`sliceUpdateDynamic`(动态 scatter,只写一行),并给 MLX 加了捐赠
覆盖使 scatter 在 compiled 图内原地写。

**MLX 侧改动(四个仓库,均未上游化)**:

- `mlx`(fork 分支 `inplace-scatter-v0311`,基于 v0.31.1——mlx-swift
  0.31.4 的 Cmlx 子模块实际版本):`ArrayDesc` 加 `donatable` 标志,
  `is_donatable()` 改为 `flag || (use_count==1 && data.use_count==1)`。
  机理:eager 下 `slice_update` 在 buffer 引用计数为 1 时本就原地写
  (`DynamicSliceUpdate::eval_gpu` 的 `copy_gpu` 捐赠后零拷贝,只剩
  `copy_gpu_inplace` 写更新行);compiled 图里 Swift 侧与图各持一引用
  → count≥2 → 全量复制。flag 就是覆盖这个判断。
- `mlx-c`:`mlx_array_set_donatable()`;`mlx-swift`:
  `MLXArray.setDonatable(_:)` + `sliceUpdateDynamic(_:_:start:axes:)`
  (包 `mlx_slice_update_dynamic`)。模型每步对 cache buffer 重设
  flag(图返回新 array,flag 会丢)。
- 主项目 `Package.swift` 临时指向本地 `../mlx-swift` 做验证;
  验证结束后全部回退(见本节末结论)。

**验证**:`compiledStepWritesCacheInPlace` 单测直接证明图内原地写
(留原 buffer 引用,compiled step 后原 buffer 内容被更新);
Mac 10min longform 文本与基线逐字一致;iOS demo 构建通过。

**真机 A/B**(iPhone,3h48 中文,beam3+batch4):

| 路径 | RTF | enc | dec | phys 峰值 |
|---|---|---|---|---|
| buffer(compiled=off) | 0.135 | 562s | 1271s | ~2072MB |
| 捐赠 compiled | 0.117 | 490s | 1088s | ~2081MB |

粗看 -13%,但 encoder 两次跑的是同一份代码也差了 13%(第一次
紧接着重负载跑,热积累更深)——用 enc 做热状态归一化后 dec 真实
差距仅 ~2%,**判定持平**。内存无额外占用。

**为什么持平 + 为什么不再往下做**:

- 捐赠生效后带宽已不是瓶颈,剩余成本是 32 个不可融合的
  `DynamicSliceUpdate` dispatch/步。但真机三组数据说明 dispatch
  不是瓶颈:where 版 compiled(0 次 scatter dispatch)最慢、
  捐赠版(32 次)≈ buffer 路径(每步上百次 eager dispatch)——
  dispatch 从上百降到 ~40 都没收益,再砍 32→2 预期 ≈ 0。
- 堆叠 KV cache(16 层并为 2 个 tensor,scatter 32→2)被数据依赖
  堵死:第 i 层自注意力必须 attend 到当前步刚写入的 K/V(因果
  注意力含当前位置),写入没法推迟到循环末尾合并;改 "cache 掩掉
  当前行 + 当前行修正" 的精确合并需要 LSE(SDPA 不返回),手写
  softmax 每层 dispatch 从 3 涨到 ~6,净亏。
- MLX 融合 pass(`compile.cpp` 只融 unary/binary/ternary/broadcast
  且要求同 shape)支持 scatter 汇点是编译器级手术,收益上限同为
  ~0。

结论:FireRedASR2 优化线就此收官,**捐赠/compiled 相关代码已全部
回退,依赖回到官方 mlx-swift,不维护 MLX 分支**(compiled step 保持
HEAD 上原有的 where-scatter opt-in 版本)。MLX/mlx-c/mlx-swift 的
补丁仅留在本地 fork 备查,如未来上游化了 `slice_update` 的图内捐赠
再考虑重新启用。

### 验证

- `FireRedASR2Tests` 17/17(新增 `beamSearchBatchMatchesSerial`:
  合成模型批量 vs 串行逐 token,trim EOS 后比较);
- Mac 2min / 10min 真实模型:batch2/4/8 与串行逐字一致;
- demo iOS BUILD SUCCEEDED;真机 2min 顺序正确,3h48 全量对齐 ONNX
  参考(归一化长度 101.6%,19 点抽样 15 个严格单调对齐,其余 4 个
  为解码措辞差异)。

## 十八、SenseVoice 精度对比:int8 在真机全维度胜出(2026-08-27)

SenseVoiceSmall(0.23B,encoder-only + CTC,fp32 936MB)的 fp32 / fp16 /
int8 三档对比。工具:`tools/sensevoice-export`(quantize = int8 g64
weight-only、fp16cast、bench、gemmbench);工件在
`Kn90688/mlx-sensevoice-{fp16,int8}`,fp32 用 `mlx-community/SenseVoiceSmall`。

加载侧配套改动:`SenseVoiceModel.fromDirectory` 读 config.json 的
`quantization` 对象,只对 checkpoint 里有 `.scales` 的层建
QuantizedLinear;forward 跟随 ctc_lo 权重 dtype(fp16 checkpoint 激活
自动转 fp16,fbank/CMVN 保持 fp32)。

### Mac(M3 Pro):三档速度打平

bench(600s/120s 中文、英文短句,模型加载后热身 + 多次计时):
fp32 RTF 0.0114 / int8 0.0116 / fp16 0.0112,全部打平;int8 甚至
微慢。gemmbench 微基准给出机理:

- fp32 GEMM 已打满 ~5 TFLOPS(M3 Pro 峰值 ~6.4),encoder 整段前向
  M≈10000(LFR 后帧数),算术强度超 roofline 拐点近千倍,**纯计算受限**。
- int8 是 weight-only:kernel 内反量化回 fp32 再算(MLX Metal 没有
  int8×int8 整型 GEMM,Apple GPU 也没有 int8 点积单元),反量化开销
  把峰值压到 ~3.6 TFLOPS,M≥10000 时只有 fp32 的 0.7~0.87x;
  只在 M=1(逐 token decode)时快 1.07~1.25x。
- fp16 峰值 ~5.9 TFLOPS:4096³ 方阵也只有 fp32 的 1.16x——
  **M 系 Pro GPU 的 fp16 没有 2 倍 ALU 速率**(A 系手机芯片的老黄历
  不适用于 M 系 Pro),只剩带宽减半,计算受限时用不上。

### iPhone(A19 / g18p,MLXSTTDemo,VAD 切 ≤20s 段):int8 唯一有真实收益

2min 中文:RTF fp32 0.030 / fp16 0.011 / int8 0.009,内存
893/448/258MB。**注意:fp32 那轮是 app 首次跑 SenseVoice,3.5s 推理里
2.85s 是 Metal pipeline 首次编译**——按每段温热耗时排序始终是
int8(0.060s/段)< fp32(0.083)< fp16(0.107),fp16 在 A19 上同样
没有 2 倍率。对比测试一定要先热身,否则把编译开销当成性能差异。

3h48m 中文(1732 段,三轮连跑):推理 fp16 167.9s / fp32 150.7s /
**int8 146.2s**。热状态逐轮劣化(nominal→fair→serious),int8 在
最热的第三轮仍最快,实际优势被低估。VAD 23 个 slice 共 62~81s,
占墙钟 ~30%,热降频对 VAD 影响最明显(2.7→3.5s/slice)。

效果:2min 三档逐字节一致;3h48m int8 vs fp32 相似度 99.80%
(149 处差异全是单字级增删替换,无一句丢失),fp16 vs fp32 99.98%。
Mac 上整段直跑时 int8 多吐语气字的现象,在 VAD 分段(短 T)下消失。

### 部署结论

真机 int8 全维度胜出(最快、258MB、发热最低、效果无结构性损失),
demo 已只保留 int8。fp16 的价值仅剩"比 fp32 省一半内存且无损",
被 int8 覆盖。Mac 端无速度收益但量化对部署体积仍有意义。

## 十九、Whisper 第二轮:int8 基准的图内回喂 + QKV 融合 + compile(2026-08-28)

### 背景与问题

第一轮(`ab2f357`,第二节)后 Whisper medium fp32 RTF 0.105。本轮问题:
**在 int8 量化基础上**,减派发类优化的收益是否放大(FireRed 经验:量化后
GEMV 带宽成本下降,派发/同步占比升高)。全部测量在 Mac、medium、6 wav /
71.9s(`Tests/media` 输入集)上进行,bench 新增 `WHISPER_TIMING=1` 分段计时
(mel/enc/dec per chunk)与 `--compiled-step` 开关。

### 基线(优化前,同机同集)

| 配置 | 总 RTF | enc 合计 | dec 合计 |
|---|---|---|---|
| fp32 | 0.1108 | 1.92s | 6.01s |
| int8(uniform, g64, 877MB) | 0.0707 | 1.76s | 3.32s |

int8 本身快 1.57x,且与 fp32 文本 6/6 逐字一致。量化后 enc 几乎不变
(一次性大 GEMM,计算/带宽混合型),dec 大降(逐 token GEMV 纯带宽型)——
与第九节 FireRed 的量化分段结论同构。

### A. 图内回喂,消除每 token 同步(greedy 路径,默认开)

原来每步 `eval(logits)` + `argMax().item()` 读回 host,等于每 token 把 GPU
流水线排空一次。改成 argmax 结果以 MLXArray 留图内、直接回喂下一步
embedding;host 每 8 个 token(`feedbackBlock`)一次 `asArray` 块读回,
统一查 EOT/补文本/发 streaming delta;每步 `asyncEval(tokenArr)` 无阻塞
提交以防懒惰图膨胀。EOT 落在块中间时截断(多算的 ≤7 步随 chunk 丢弃)。
temperature>0 走原逐步路径不变。可测入口:`WhisperModel.drainTokenBlock`。

| 配置 | 总 RTF | dec |
|---|---|---|
| fp32 | 0.1108 → 0.1019 | 6.01 → 5.54(-7.8%) |
| int8 | 0.0707 → 0.0635 | 3.32 → 2.78(**-16.3%**) |

文本 6/6 逐字一致(两种精度)。**假设成立:int8 上 dec 收益是 fp32 的两倍。**

### B1. decoder self-attn QKV 融合(加载时,默认生效)

`sanitize` 末尾把 decoder 各层 `q/k_v_proj` 合成 `w_qkv`(k 无 bias 补零;
量化 checkpoint 的 packed weight/scales/biases 沿输出维 axis-0 拼接同样成立),
decoder 层改用 `WhisperFusedSelfAttention.projectQKV`(一次 matmul + 三次
slice);量化加载路径按"精确 override 键优先、缺失才回退 q_proj"解析
`w_qkv` 的量化设置(回退兼容逐层枚举 q/k/v 的旧配置)。仓库权重格式不变。

Mac 结果:**噪声内持平**(int8 dec 2.78→2.74;fp32 两轮 0.1066/0.1148,但未
改动的 enc 段同轮也在劣化 1.78→1.85→2.14,机器在漂移,数据不可信)。
教训复述:**顺序 bench 要穿插对照组,否则热漂移会被记到优化头上。**
保留融合(真机派发延迟更高;且是 B2 编译步的前置),真机数据待补。

### B2. 固定形状 compile decode step(opt-in,默认关)

照搬 FireRed `makeCompiledDecodeStep`:token/posRow/writeMask/attnMask 作
输入数组,KV append 用 `MLX.where(writeMask, newK, keys)`(one-hot 数据依赖
替代 slice 赋值——切边界是 Swift 值会逐步重 trace),attention 走全 buffer +
加性 mask。进程级缓存编译闭包(`WhisperCompiledStepCache`,VAD 的 SIGILL
教训:`CompiledFunction` 析构与图拆除竞态)。开关
`WhisperModel.useCompiledDecodeStep` / bench `--compiled-step`,失败一次性
回退 plain 路径。

Mac 结果:**dec 无差异**(int8 2.76 vs 2.73;fp32 5.61 vs 5.58),与第十节
FireRed 的 Mac 阴性结论一致。保留开关等真机。

**坑(测试抓住的)**:编译图输出若按"每层 K/V 交替"append
(`[K0,V0,K1,V1...]`),与读取端约定的 `[logits, K..., V...]` 布局错位,
首轮就把 cache 写坏(diff 0.79)。`compiledDecodeStepMatchesPlainStep`
(plain vs compiled 各 5 步,1e-4)固化了正确布局。

### C. encoder compile(默认开,GPU only)

输入形状永远固定(30s → `[1, 3000, 80]`),进程级缓存
(`WhisperEncoderCompileCache`,键 = 实例 + 形状)逐 chunk 回放。

- 稳态:enc 每 chunk 0.288s → 0.276s(int8,~4%);fp32 合计 1.92 → 1.71。
- **一次性成本:首个 chunk 付 ~0.6s 的 Metal JIT trace**(b2off 首轮
  enc=0.895s vs 稳态 0.274s)。Metal 系统级 shader 缓存跨进程复用,
  第二次进程起基本消失。短音频一次性场景净亏,长音频/常驻进程可忽略;
  demo 侧可用 warmUp 吸收(FireRed 已有同款)。

### 汇总(medium,int8 为主)

| 配置 | RTF | 相对基线 |
|---|---|---|
| base | 0.0707 | — |
| +A | 0.0635 | -10.2% |
| +A+B1 | 0.0634 | 持平(噪声内) |
| +A+B1+C(B2 off) | 0.0701* / 稳态约 0.063 | *含一次性 JIT trace 0.62s |
| +A+B1+C+B2 on | 0.0614 | **-13.2%** |

最终部署配置(8e4d + compiled step)RTF **0.0571**,见附录。

fp32:0.1108 → 0.1016(-8.3%)。所有配置文本与基线 6/6 逐字一致。
测试:WhisperTests 13/13(新增 drainTokenBlock ×2、融合投影/键名 ×2、
compiled step 等价、compiled encoder 等价)。

结论:A 是本轮主要收益,且在 int8 上放大(验证了"量化后减派发类优化收益
放大"的假设);B1/C 量级小但在噪声外的方向上为正;B2 Mac 阴性、开关保留
待真机。真机(int8)才是这组优化的目标场景,demo 集成后复测。

### 附:Whisper 混合精度(8e4d)实验与部署决策

sherpa-onnx 的 Whisper 部署配方是 encoder int8 + decoder int4,FireRed 的
8e4d 也很成功(第九节),照搬到 Whisper:

| 配置 | 体积 | RTF(B2 off/on) | 文本 |
|---|---|---|---|
| int8 g64 | 877MB | 0.0634 / 0.0614 | 6/6 与 fp32 一致 |
| 8e4d g64 | 649MB | 0.0652 / **0.0571** | 4/6 有 diff,**noisy_audio 整段幻听** |
| 8e4d g32 | ~700MB | 0.0790 / 0.0697 | 仍幻听,intention 也飘,且更慢 |

- decoder int4 后 GEMV 更快、派发占比更高,**compiled step 首次出现真收益**
  (dec 2.71→2.40,-11%)——佐证了"量化越深,compile 价值越大"。
- 但精度否决:FireRed 的 8e4d 靠 beam3 兜底(beam1 也只有微 diff,第九节),
  Whisper 是 greedy,无此保护;**group 64→32 救不回来**(幻听内容变了但同样错),
  反而更慢(scale 带宽翻倍)。
- 结论:**decoder int4 在 greedy 下有噪声音频幻听风险,与 group 无关**。
  部署决策(2026-08-28,用户拍板):**用 8e4d**(体积 -26%,compiled step
  下 decode -12%,干净音频 diff 均为词级且有来有回);噪声/音乐段的幻听
  留作已知跟进项(候选:检测低置信段重跑、给 Whisper 加 beam、或 decoder
  int6)。
- 过程中修了一个加载 bug:quantize 工具枚举的 override 键已是 `w_qkv`,
  加载侧的 `w_qkv→q_proj` 回退映射会把 4bit 覆盖顶成 8bit(shape mismatch
  报错);已改为"精确键优先,缺失才回退"(兼容旧配置)。

## 二十、FireRedASR 第三轮:encoder SDPA 融合 + 串行 beamFold(2026-08-28)

十七节宣布收官后,又从外部资料(KV cache 量化、WhisperKit/ANE 路线)
反查出两条**无损**的剩余空间并落地。Mac bench:4×30s 中文(共 120s),
`Kn90688/mlx-fireredasr`(8e4d),beam3 + warmup。

### 1. encoder rel-pos attention:relShift gather 化 + SDPA 融合

原实现每层手工 `q·kᵀ + relShift(q·pᵀ)` → softmax → `·v`,relShift
是 concat+reshape+切片的数据搬运链(每层 ~17MB × 16 层),softmax
中间体 `[B,H,T,T]` 也要落显存再读回。relShift 的切片结果是纯置换:
**`BD[i,j] = raw[i, j+(T-1)-i]`**(对 j∈[0,T) 恒成立)。于是:

- `bdIndices = j + (T-1) - i`([1,1,T,T] int32,与内容无关,encoder
  每次 forward 建一次、16 层共享,`takeAlong` 沿末轴 gather,广播不
  物化);
- softmax scale 折进 qV 分支(`qV*scale` 后再与 p 点积),BD 直接就是
  加性 mask;
- 整步换成 `MLXFast.scaledDotProductAttention(qU, k, v, scale, mask)`,
  softmax+·V 融进一个 kernel。

> **修正(2026-08-29):本节初版把公式写成 `j+T-i`,off by one**——
> 第 i 行整体右移一帧(相对位置错 40ms),最后一列还越界读了未定义
> 内存。长音频上输出因此缩短 ~5%、vs-onnx 相似度降 ~1pp(全部差异
> 集中在笑声/填充词和音译词,曾误判为"浮点重排翻转近平分 beam")。
> 已修正为 `j+(T-1)-i` 并补了逐元素对照测试
> (`relShiftGatherMatchesOriginalRelShift`);修正后 PyTorch 官方
> encoder 与 MLX encoder 逐层 cos = 1.000000,全 encoder cos 0.9944
> (剩余为 fp32 CPU/GPU 累计噪声),2min 文本与 pre-round-3 9/10 段
> 逐字一致;**3h48 全量与 pre-round-3 相似度 0.9999、字符数完全
> 一致(68287),vs-onnx 回到 0.9184**。教训:**"数学等价"的推导
> 必须配逐元素数值验证**,只靠端到端文本"看起来差不多"会让一个
> 符号错误混过去。

### 2. 串行 beam search 的 cross-KV beam 共享(beamFold)

串行路径历史遗留:cross-KV 仍按 beam tile(`MLX.repeated`),每步
cross-attn 把同一份 KV 读 beamCount 遍。批量路径的 beamFold(beam 折进
query 序列轴)机制现成,串行直接复用:去掉 tile,`decodeOneStepBuffered`
与 `makeCompiledDecodeStep` 传 `crossBeamFold = beamCount`。reshape 级
等价变换。受益场景:短音频整段转写、batch=1 的串行解码(demo 原
2100MB 内存护栏降级串行的机制已随护栏一并移除——beam4 + fp16 KV
后峰值已远离 jetsam 线,护栏失去存在意义)。

### 结果(Mac,120s 中文,beam3)

| | RTF | 推理耗时 |
|---|---|---|
| 优化前 | 0.0813 | 9.8s |
| 优化后 | 0.0589~0.0629 | 7.1~7.5s |

端到端 **-22~-28%**(30s 短段 encoder 占比高,encoder 融合吃满收益)。
beam1 同步验证 0.0375。文本:4 段中 3 段有个别字差异(SDPA 浮点重排
翻转了近平分 beam,如"top→target"、补回句首"先"),token 数 ±3 以内,
无语义变化;重复运行逐字一致(确定性)。

真机预期:encoder 约占批量管线 30%,融合主要省带宽与中间体,真机
encoder 侧收益待真机验证;串行 beamFold 只在护栏降级/短音频场景生效。

### 3. cross-KV int8 量化(opt-in,有损,A/B 中)

decode 是带宽瓶颈,每步流量 = 权重 ~210MB + cross-KV(batch4 下
~164MB,fp16)。cross-KV 是权重之外最大的每步读项,量化为 int8:

- K 保持自然布局 `[B,H,T,dK]`,沿 dK 打包(per-token 尺度的 group);
  V 转置为 `[B,H,dK,T]` 后沿 T 打包——这样两个 attention matmul 都
  能用 `quantizedMM(..., transpose: true)`,反量化在 GEMM kernel 内
  完成,读的是 int8 而不是 fp16。
- T 补齐到 groupSize(64)的倍数,补零行由 cross mask 遮盖(串行路径
  在量化开启时也会建 mask,否则补零位置会分到注意力权重)。
- 代价:SDPA 融合换回 2 个 qmm + 显式 softmax(softmax 走 fp32,
  probs 回 fp16 再乘 V),每层每步多 ~3 个 kernel 的派发。
- 开关:`generate/generateBatch/beamSearch(Batch)` 的
  `crossKVQuantizeBits`(默认 nil = 关);与 compiled step 互斥(compiled
  图没有量化 KV 输入,量化开启时自动走 buffer 路径)。bench/longform
  工具加 `--qkv8`,demo 有开关。

Mac 结果(4×30s,beam3):串行 RTF 0.0605 → **0.0404(-33%)**;
批量(2min/10 段)RTF 持平(0.0441 vs 0.0444——Mac 是派发瓶颈,
省带宽不体现)。**文本:串行 4/4 段、批量 10/10 段逐字一致。**

3h48 全量 A/B(结论:无损,已转默认):

- Mac 批量(beam3/batch4):RTF 0.0475 → **0.0397(-16.4%)**;
  文本 67325 vs 67330 字,相似度 **0.9997**(差 ~200 字,全是笑声
  重复数/音译词的近平分翻转)。qkv8 代码对 dense 路径零影响(开关
  关闭时逐字一致 = 1.0000)。
- 真机(iPhone,beam3/batch4):dec 1263.1s → 1170.2s(**-7.4%**),
  且是全程 thermal=serious 热降频下的下限;RTF 0.132 → 0.127。
  文本与 dense 相似度 0.9997。
- 注意:不同代码版本/机器间的文本差异(0.96~0.99)远大于量化
  本身的扰动(0.9997)——int8 翻转率 ~0.03%,低于模型自身数值
  噪声,统计上不可分辨。
- 排查插曲(已翻案):曾发现新代码输出比旧构建少 ~5% 字符,当时
  误判为"SDPA 浮点重排在笑声/填充词区域翻转近平分 beam"。真实根因
  是 relShift gather 公式的 off-by-one(见本节开头的修正块)——这
  也解释了为什么"笑声"区域差异最大:相对位置错一帧主要扰乱高度
  重复的 token 序列。修复后该差异消失。
- 与 compiled step 互斥( compiled 图无量化 KV 输入);compiled
  step 真机实测 RTF 0.144(dense),双端净负,维持默认关。

部署:库内保持 opt-in(`crossKVQuantizeBits`,上游友好),demo
默认开启。

### 4. encoder 上 ANE(CoreML)spike 结论:不上(2026-08-29)

为评估"encoder 迁 ANE"做了完整可行性验证:官方 PyTorch 权重
+ coremltools 转 fp16 静态形状(T=2000,20s 段)模型。

- 转换链坑位记录(复用价值):pos_emb 动态切片要预计算为 buffer;
  relShift 的 view_as/NumToTensor 链改预计算 gather;torch.tensor(
  size) 与 view 的 tensor 形状参数(c*d)要用 flatten 替代。
- 精度:CoreML fp16 vs torch fp32 cos 0.999991,可用。
- **速度(Mac,20s 段):MLX GPU 257ms > CoreML(ALL)324ms >
  CoreML(CPU)472ms——CoreML 比现状慢 26%**。
- 致命伤:VAD 段平均 ~8s,静态 20s 模型对短段浪费 ~2 倍(MLX 按
  实际长度计费);补齐要 4 档 bucket 模型,单档包已 1.3GB。
- 结论:Mac 无收益,真机 ANE 也不会更快(~450ms/段的 MLX 现状
  难以撼动),仅剩省电降温的二阶价值,不够抵集成成本。转换脚本
  留存于 .scratch/convert_coreml.py,MLX 宽 M 量化 GEMM 修复或 ANE
  代际提升后可重估。

副产出:对齐 PyTorch 参考时逼出了第 1 节的 relShift off-by-one
(已修复),并新增 dumpenc 工具(fbank/encoder 中间层 npy 导出)
与 encoder 各层的 public 只读访问。

## 二十一、FireRedASR2 注意力头剪枝:不重训即崩(负结果,2026-08-30)

动机:encoder/decoder 均为 20 头 × 64 维,减头能否白拿推理速度。

方法:按每个注意力模块输出投影(fc)的列范数给头的重要性排序,保留
top-N,Q/K/V(及 encoder 的 linear_pos/pos_bias)对应行、fc 对应列切片,
`d_head=64` 不变、内维缩到 N×64;剪枝后按产线方案重新量化(encoder
int8 + decoder int4)。切片正确性做了逐头数值校验(剪枝模块输出 ≡
原模型被砍头贡献置零),排除实现错误。

结果(3h48 中文,beam 3 + batch 4 + qkv8,Mac):

| 配置 | RTF | 相似度(vs ONNX 参考) |
|---|---|---|
| 20 头基线 | 0.0392 | 0.9438 |
| 16 头(-20%) | —(失真无意义) | 0.0538 |
| 8 头(-60%) | 0.0334(-15%) | 0.0064 |

- **16 头就已崩溃,且从第一段开始**:fp32 未量化的 16 头模型在 2
  分钟音频上同样陷入 token 重复循环,排除量化因素,是剪枝本身。
- 失败模式:decoder self-attention 被破坏 → 语言建模失稳 → 重复
  循环。该模型 20 个头几乎无冗余,全部 load-bearing。
- 收益上限本就有限:注意力只占参数量 ~10%(8 头省 240M 参数里大
  头在 FFN),即便剪枝+微调做到无损,提速上限约 15%。
- 结论:推理侧不可行;训练侧(剪枝+蒸馏)成本远超收益。不再尝试。

副产出(已保留):quantize 工具修复——融合后的 `self_attn.w_qkv`
的量化配置键改写为 `w_qs`(加载端按此键解析,也是既有量化
checkpoint 的格式),此前直接写 `w_qkv` 会导致 self-attention 落回
默认 8-bit、与 4-bit checkpoint 形状不匹配。实验设施(`d_head`
配置、剪枝脚本)已回退/留存于 .scratch,不进库。

## 二十二、可上游化的 PR 清单(按优先级,2026-08-26)

从本 fork 已落地的改动里筛出对上游(Blaizzy/mlx-audio-swift)有价值、
可独立成 PR 的项。共同前提:**先 fetch 上游 main 确认没有等价改动**,
rebase 后按 `CONTRIBUTING.md`(原子 PR、带测试、签名 commit)拆分提交;
本分支是 Swift 6.1 降级版(dfb8cf6),PR 时要回到上游的 tools-version。

### P0 —— 正确性修复(最该提,零争议)

1. **模型缓存不完整 bug**(cfb447e):`resolveModelType` 预下载不带
   additional patterns,之后带 patterns 的 `fromPretrained` 误命中残缺
   缓存,SenseVoice 的 am.mvn/tokenizer 永远缺失(输出裸 token ID)。
   影响全部 19 处用 additionalMatchingPatterns 的模型。修复:下载后写
   `.mlx-audio-patterns` manifest,缓存命中要求请求 patterns ⊆ 已记录,
   否则带并集重下(hub 缓存去重大 blob)。
2. **FireRedASR2 beam search topK 索引 bug**(a967447 + 0fb6116):
   beam>1 时候选索引展平后广播到所有行、不随行绑定,导致候选错配。
   真 bug,修复小,附单测。上游若还没修,这是最高价值 PR。
3. **fbank int16 缩放修正**(fe1e997):FireRedASR2/SenseVoice 无条件
   按 int16 量程缩放输入,与参考实现对齐。

### P1 —— 自包含的性能收益(带测试,数值已验证逐字一致)

3. **FireRedASR2 decode 2.6x**(a967447 主体):首轮优化全集。
4. **KV buffer 预分配**(728db95):干掉每步 concat 的 O(N²) 拷贝,
   beam search 通用模式。
5. **段间批量 decode**(18711bf,批内按长度排序 + 每段独立 cap):
   真机 RTF 0.209→0.165;`beamSearchBatchMatchesSerial` 单测可直接带过去。
6. **cross-KV 按 beam 共享 + decoder fp16 路径**(a241bc4):
   encoder 输出只投影一次;beam3 省 2/3 cross 投影。
7. **self-attn QKV 融合为单次 matmul**(6440829):小而干净。
8. **Parakeet/Nemo:mel 窗/滤波器缓存、PE 向量化、CTC decode 同步修复**
   (8e7edf7)+ **段间批处理**(十五节,decode -34%)。
9. **Silero VAD 批量 + compile() 步进 + gather 取窗**(98c0525):
   VAD ~2x,与具体 ASR 模型无关,通用性最好。
10. **Whisper:抑制 mask 预计算 + 混合精度量化加载 + KV buffer**
    (ab2f357 + 49ca656 + 05bb684):~15%,注意 05bb684 记录的
    30s 零垫是 load-bearing,PR 描述里要写清楚。
    2026-08-28 追加(十九节):**greedy 图内回喂**(每 8 token 一次同步,
    int8 dec -16%)+ **decoder QKV 融合**(加载时,含量化权重拼接)+
    **encoder compile**(固定 30s 形状,稳态 enc -4~7%),均带等价性
    单测、逐字一致,可并入同一 PR 或单列。

### P2 —— 工具与体验(价值明确但 upstream 维护意愿待确认)

11. **量化加载 + export/quantize/bench 工具**(94ce3a3、
    tools/firered-export、whisper-export、parakeet-export、
    sensevoice-export;SenseVoiceModel 的 quantization 加载 +
    dtype 跟随,十八节)。
12. **`warmUp()`**(23e777e):吸收首段 JIT/编译开销,API 小。
13. **model_type 回退推断**(1695aae):无法识别的 model_type 按
    repo 名推断,小 feature。
14. **模型无关的 longform 转写工具**(0991ff2,VAD 切分 + 逐段解码)。

### 不建议提的

- **compiled decode step**(32acd78/aedffbf):真机实测负收益
  (第十节、增补7),留在 fork 里 opt-in 即可,提了也是噪音。
- **encoder fp16 / encoder 批量 / 捐赠 scatter**:均已回退,
  负结果本身可以在相关 issue 里评论分享,不必成 PR。
- **MLXSTTDemo**(eaf4a3c):重度定制(日志落盘、mem guard、
  hf-mirror 等),更像 fork 私产;若上游想要示例应用再另说。
- **LEARNING_*.md / 本优化文档**:个人学习材料,不进上游。

## 二十三、已知问题登记(2026-09-01,暂不修)

Qwen3-ASR 选型评测(二十二节之后)中暴露的两个长音频 bug,均不影响
MLXSTTDemo(demo 走 StreamingAudioLoader 分块解码 + 自有参数路径),
先登记,后续按需处理:

1. **`loadAudioArray` 超长压缩音频溢出**(`Sources/MLXAudioCore/AudioUtils.swift:62`):
   4 小时 m4a(44.1 kHz,~6.35 亿采样点)一次性 `AVAudioFile.read(into:)`
   解码触发 `std::overflow_error`(CoreAudio C++ 内部路径),CLI 直接崩。
   修法方向:分块读取拼接,或像 demo 一样先落盘 PCM 再读。
2. **STT CLI `--max-tokens` 是全局预算**(`Sources/Tools/mlx-audio-swift-stt`
   + Qwen3ASR `generate()` 内 `remainingTokens` 逐块递减):Qwen3 按
   20 分钟切块识别长音频,但所有块共享一个 token 预算;CLI 默认 2048,
   第一个块花光后剩余块全部空跑——4h 音频 48s"跑完"且无任何报错,
   输出被静默截断。修法方向:CLI 默认值调大,或改为每块独立预算。

---

## 二十四、Qwen3-ASR 第一轮:图内回喂 + 投影融合 + 段间批量 decode(2026-09-02)

把 FireRed/Whisper 的优化模式移植到 Qwen3-ASR(0.6B-8bit,encoder
Conv+Transformer 18 层 fp32 + LLM decoder 28 层 8bit,GQA 16q/8kv 头)。
动机:真机实测 Qwen3 打平 FireRed 最优配置(RTF 0.124 vs 0.126)且内存
低 1GB,定为三场景统一模型;但 decode 与 FireRed 一样是 dispatch-bound
(0.6B 模型每 token ~500 个小 kernel),有系统性收益空间。

### 成本结构(Mac M3 Pro,2min 中文,VAD 60s 段,优化前)

decode 78% / prefill 11% / encoder 10% / mel 1%。decode 每 token
14.3ms;8bit 权重 ~0.7GB 的带宽下限约 5ms/token → 60% 以上是
dispatch/同步开销。

### A. 图内回喂(greedy 路径,默认生效)

Whisper 十九节同款:argmax 结果留在设备上直接喂下一步,host 每 8 个
token 才同步一次读回(查 EOS + 重复兜底)。原实现每 token `.item()`
完全 drain 流水线。改 `generateSingleChunk` greedy 分支;采样路径
(temperature>0 / repetitionPenalty≠1.0)保留原逐 token 循环。

### B. decoder QKV + gate/up 投影融合(加载时,默认生效)

Whisper B1 同款:`fuseProjections()` 在 sanitize 阶段把每层
`q/k/v_proj` 拼成 `qkv_proj`、`gate/up_proj` 拼成 `gate_up_proj`
(沿输出维 concat;量化权重同样可拼——同输入维 + 同 group_size 时
packed weight/scales/biases 直接 axis-0 拼接,带形状校验)。encoder
attention 的 q/k/v(带 bias)同样融合。每 token 少 3 次 GEMM dispatch
×28 层。`Qwen3ForcedAlignerModel.sanitize` 复用同一融合函数。

### C. 段间批量 decode(generateBatched,默认经 demo batchSize 开启)

最大的结构收益。FireRed 批量证明:dispatch-bound 的 AR decode,N 段
一批的每步成本≈1 段。Qwen3 是 LLM,批量比 FireRed 难在:prompt 长度
不一 + KV cache 变长 + RoPE 位置。做法:

- **左填充**到批内最大长度,pad 列在 prefill/decode 全程用加性 mask
  屏蔽(prefill [B,1,L,L] 因果+去 pad;decode [B,1,1,S] 静态 pad 前缀
  mask,追加列恒有效);
- **RoPE 位置直接用列号**(内容从 padLen 开始,一个 per-row 的恒定
  平移;RoPE 注意力只依赖相对位置,实测 60s/0.5s 混批效果无损);
- KVCacheSimple 原生支持 B>1(256 步预分配 buffer,无需改);
- 逐行 EOS 跟踪 + 图内回喂(每 8 token 一块读回,按行状态机截断);
- 组批按段长排序(沿用 FireRed 模式),结果按原序回排。

### 坑(关键):MLX 标量 offset RoPE 在 B>1 时算错

排查路径(每层排除法,prefill 全 28 层 row-diff=0 → 定位到 decode 第一
步;再逐项探针:matmul/QuantizedLinear 3D、KV slice 赋值、SDPA GQA+
strided+Tq=1 全部无错):最终定位到 `MLXFast.RoPE` 的**标量 offset**
路径——B>1 且 offset>0 时只有第 0 行正确,其余行 maxdiff ~1.2(疑似
kernel 把标量 offset 只应用到首个 batch 元素)。**向量 offset**
(`offset: MLXArray`,每 batch 元素一个值)结果完全正确。规避:B>1 时
`Qwen3ASRTextAttention` 改用向量 offset。此 bug 影响所有"批量 + KV
cache 步进"用 MLXNN RoPE 的模型;值得单独提 MLX issue。

### 结果(Mac M3 Pro,2min 中文,VAD 60s 段)

| 变体 | RTF | decode ms/token |
|---|---|---|
| 基线(优化前) | 0.0643 | 14.3 |
| +A 图内回喂 | 0.0609 | 12.9 |
| +B 投影融合 | 0.0613 | 12.5(与 A 合计 -13%) |
| +C 批量 4 | **0.0437** | —(按段摊销) |

正确性:串行逐字一致;批量与串行全文仅 1 字差(滔不倒→套不到,
near-tie argmax 翻转,与 FireRed 批量同类的数值噪声)。同段×4 自测:
四行输出逐字相同。

### 固化的测试

`Qwen3ASRModuleSetupTests` 新增 3 个:融合纯权重(拼接顺序/键清理)、
融合量化权重(scales/biases 同拼)、不完整三元组跳过。全套 41 通过。

### 未做/负向

- **mel 滤波器/窗缓存**:`computeMelSpectrogram` 每次重建,但 60s 段
  只占 1%,不值得。
- **encoder compile**:窗口形状随内容变(按长度分组才固定),trace 复用
  率低;encoder 只占 10%,先不动。
- **decode step compile**:FireRed 第十节已证伪(原地 scatter 缺失),
  同一框架限制直接适用,不重复走。
- **encoder 跨段合并批量(负结果,已回退)**:试图把 generateBatched
  内各段的 mel→encoder 合成一次调用。实测更慢(0.044→0.064,最长行
  的 mel padding 浪费)且行切分对不齐——`getFeatExtractOutputLengths`
  里 `(inputLengths / 100) * 13` 是**浮点除法**(官方 PyTorch 为整
  除),整段调用与按 100 帧分块调用结果不同(52 帧:13 vs 7)。这个
  移植 bug 同时抬高了串行/批量的 numAudioTokens(多出幻影
  audio_pad,模型可容忍;约占 prefill 的 17%),并导致 encoder 内部
  window 按虚高长度错位(靠 clamp 兜住,输出仍正常)。**修复它会改
  变 token 流(影响输出),登记待决策,见二十三节同款流程。**
- **encoder compile**:窗口形状随内容变(按长度分组才固定),trace 复用
  率低;encoder 只占 10%,先不动。

### 4h 长音频基准(4h 中文访谈,VAD 60s 段,593 段,含 A+B)

| 变体 | 推理时间 | RTF | 峰值内存 |
|---|---|---|---|
| 串行 | 841.2s | 0.0601 | 3060MB |
| batch4 | 335.3s | 0.0239(-60%) | 4112MB |
| batch8 | 281.9s | **0.0201(-67%)** | 5349MB |

批量 vs 串行全文相似度:batch4 99.80%、batch8 99.77%(162-186/80750 字,
argmax tie 翻转,与 FireRed 批量同类的数值噪声)。代价是峰值内存随批
增大(+1GB / +2.3GB,批内 KV cache);demo 默认 batch4(真机内存留
余量),batch8 可通过 demo 的批量 Stepper 手动开。


## 二十五、Qwen3-ASR 有损量化轮:三者皆不落地(2026-09-02)

对 Qwen3-ASR-0.6B(基线 repo:mlx-community/Qwen3-ASR-0.6B-8bit,decoder
已 8bit、audio tower BF16 未量化)测了三个有损方向,结论全部不落地,
仅留记录。基准:Mac M3 Pro,VAD 60s 段,batch4。

### decoder 4bit(mlx-community/Qwen3-ASR-0.6B-4bit)——否决

- 2min RTF 0.0457 vs 8bit 0.0428,**无速度收益**(decode 是派发瓶颈,
  反量化开销抵消带宽收益)
- 相似度 93.8%,且是实质退化:Anthropic→"O P P E C"、咱们呢→"Zetta"
  等实体错误。LLM 逐 token 自回归会放大量化误差,4bit 对实体伤害大。

### KV int8(自注意力 KV cache 量化)——否决

- 2min RTF 0.0717 vs 0.0428,**慢 68%**。QuantizedKVCache 每个 token 都
  要量化新 KV + 两次 quantized matmul,在派发瓶颈的 decode 循环里是纯
  负优化。与 FireRed 的 cross-KV int8 不同:那个只量化一次(encoder
  输出),这个每步都量化。
- 附带修了真 bug:量化 cache + GQA 时 quantizedScaledDotProductAttention
  产出 5D scores [B, kvHeads, repeats, L, S],4D mask 需扩维才能广播。
  (开关与修复随本轮回滚,未保留;若日后重开 KV 量化需重新加回。)

### audio tower 8bit(111 个 Linear 张量 BF16→int8 g64)——有效但用户决定不落地

- 4h 中文:RTF 0.0239→0.0219(-8.4%),峰值内存 4112→3033MB(-1GB),
  模型文件 969→816MB
- 准确率:4h 中文相似度 99.52%;FLEURS 9 语言 300 条短音频逐条对照,
  各语言均值 99.06%-99.97%,最差单样本是德语数字写法差异
  ("vierhundert drei"→"403"),无实体/语义退化
- 验证过完整落地路径:权重级导出(mx.quantized 逐张量)+ loader 改为
  "按 checkpoint 是否携带 scales 决定量化"(向后兼容)。因用户对任何
  有损改动保持保守,决定不采用;若日后内存吃紧可重开,实验代码在
  .scratch/vad-bench(--atq / --kv8 / export-atq 模式)。
