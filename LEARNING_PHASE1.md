# 阶段 1：MLX Swift 基础（2 天）

> 个人学习文档，不提交仓库。对应 `LEARNING_PLAN.md` 阶段 1。
> 目标：理解 MLX 的核心抽象——MLXArray、惰性求值、Module 系统、量化、序列化。
> 所有 API 签名已对照本仓库实际依赖的 mlx-swift 源码（`tools/whisper-export/.build/checkouts/mlx-swift/Source/`）核实。

---

# Day 1 上午：MLXArray 与惰性求值

## 1.1 MLX 是什么

MLX 是 Apple 的阵列计算框架，设计对标 NumPy/PyTorch，但为 Apple Silicon 的统一内存（unified memory）而生。mlx-swift 是它的 Swift 绑定，C++ 核心在背后执行。

```
        Swift 代码 (你的模型)
              │
              ▼
     MLXArray（Swift 值类型，惰性）
              │
              ▼
     C++ 核心：计算图构建 / 调度
              │
        ┌─────┴─────┐
        ▼           ▼
   CPU stream   GPU stream (Metal kernel)
   （统一内存，CPU/GPU 共享同一块 buffer，零拷贝）
```

统一内存的含义：**CPU 和 GPU 访问同一块物理内存**，不像 CUDA 那样需要 `cudaMemcpy` 来回搬运。这让"哪些算子放 CPU、哪些放 GPU"成为纯调度问题。

## 1.2 MLXArray 基础

`MLXArray` 是核心数据类型（值语义的结构体，内部是指向 C++ array 的引用）：

```swift
import MLX

let x = MLXArray([1.0, 2.0, 3.0, 4.0], [2, 2])  // shape [2,2], 默认 float32
let y = MLXArray.ones([2, 2])
let z = x + y                                    // 此时什么都没算！

x.shape    // [2, 2]
x.dtype    // .float32
x.ndim     // 2
```

要点：

- **dtype**：`.float32`、`.float16`、`.bfloat16`、`.int32`、`.uint32`、`.bool` 等。模型计算常用 fp32/bf16；量化权重存储用 uint32 打包。
- **广播（broadcasting）**规则与 NumPy 一致。
- 算子分两类：MLXArray 上的方法（`x.sum()`、`x.T`）和 `MLX` 命名空间下的自由函数（`MLX.softmax(x)`、`MLX.matmul(a, b)`）。
- 索引/切片：`x[0..., ..<4]`、`x[.newAxis]` 等，见 `MLXArray+Indexing.swift`。

## 1.3 惰性求值（本阶段最重要的一节）

**核心事实：算子调用只构建计算图，不做任何计算。** 只有以下动作会触发真正执行：

```
let a = MLXArray([1.0, 2.0])
let b = MLXArray([3.0, 4.0])
let c = a * b        // ← 只记下了 "mul(a, b)"，c 是图节点
let d = c + a        // ← 图变成 add(mul(a,b), a)

eval(d)              // ← 此刻才真正执行！
// 或者隐式触发：
print(d)             // 取值（如 .item()、转 Swift 标量）也会 eval
```

计算图的样子：

```
        a ─────┬──────────┐
               │          │
        b ─────┤          │
               ▼          │
            mul(a,b) ──┐  │
                       ▼  ▼
                    add(·, ·)──▶ d
        eval(d) 时：C++ 核心遍历图、融合 kernel、提交到 stream 执行
```

触发 eval 的 API（`Source/MLX/Transforms+Eval.swift`）：

```swift
eval(_ arrays: MLXArray...)              // 同步求值
eval(_ arrays: some Collection<MLXArray>)// 同步，数组版本
asyncEval(_ arrays: ...)                 // 异步提交，不阻塞
eval(model)                              // 也可以 eval 整个 Module 的所有参数
```

### 1.3.1 为什么惰性？——kernel 融合

```
x = a * b
y = x + c
z = y.sqrt()
如果每步都立即执行 → 3 次 GPU kernel launch，中间结果各写一遍内存
如果攒成图再 eval → 可融合成 1 个 kernel，中间结果只在寄存器里
```

### 1.3.2 eval 时机对性能的决定性影响（逐 token decode 案例）

自回归 decode 循环的两种写法：

```
【写法 A：每步隐式 eval —— 推荐模式】
for step in 0..<maxLen {
    logits = model(tokens)          // 只建图
    nextToken = argmax(logits).item()  // .item() 隐式 eval 这一步的图
    tokens.append(nextToken)
}
→ 每步图小而清晰，执行完即释放中间结果，内存可控

【写法 B：攒 N 步再 eval —— 危险】
for step in 0..<maxLen {
    logits = model(tokens)
    tokens.append(argmax(lazy))     // 不取值，图越攒越大
}
eval(tokens)
→ 图随步数膨胀，内存爆炸，且依赖链串行化，通常更慢
```

**本项目实测案例**（FireRedASR2 beam search，RTF 0.13 → 0.46 的教训）：

```
给 KV cache 换成"预分配大 buffer + scatter 写入"后：
  每步 cache.update 产生 scatter 节点 ──▶ beam 重排序又要 gather
  惰性图里 scatter/gather 链不断堆积、互相依赖
  eval 时机被打乱，kernel 无法融合
  → 步均开销翻倍以上，负收益
```

**经验法则：**
- 循环里每步取出控制流需要的值（如 argmax 的 token id）是正确做法，不要试图"攒图省 eval"。
- 权重类张量在加载后统一 `eval(model)` 一次，保证它们物化在内存里，之后前向只剩激活值的图。
- 想异步预取，用 `asyncEval`（如边 decode 边 eval 下一批权重）。

## 1.4 Device 与 Stream

```swift
Device.defaultDevice()        // 默认 .gpu
MLXArray.zeros([4], stream: .cpu)   // 指定计算流
```

- `Stream` 分 `.cpu` / `.gpu`，同一个图里可以混合，框架自动调度。
- 统一内存意味着切 stream 不搬数据，只换执行者。
- `GPU+Metal.swift` 里有 Metal 相关的底层开关（如查询显存/有线内存上限 `WiredMemory.swift`），bench 时关注。

### 上午动手任务

- [ ] A1. 写脚本验证惰性：构造 `z = (x*y)+x`，在 `eval` 前后分别打印 `z`，用 `Time` 打点时间，确认计算发生在 eval。
- [ ] A2. 构造一个 100 步的"伪 decode 循环"，写法 A（每步 `.item()`）和写法 B（攒图最后 eval）各跑一遍，对比耗时和峰值内存（`GPU.peakMemory` 或 `Memory` API）。预期 B 明显更差。
- [ ] A3. 熟悉常用算子：`matmul`、`softmax`、`argmax`、`concatenated`、`split`、`reshaped`、`transposed`、`expandedDimensions`、`mean/sum/max`、`MLXFast.scaledDotProductAttention`（注意力融合 kernel，阶段 3 会反复见到）。

---

# Day 1 下午：Module 系统（MLXNN）

## 2.1 Module = 参数树

`Module`（`Source/MLXNN/Module.swift`）是所有网络层的基类，对应 PyTorch 的 `nn.Module`。核心概念：**Module 形成一棵树，参数挂在叶子或节点上**。

```swift
open class Linear: Module {
    public let weight: MLXArray      // 直接持有参数
    public let bias: MLXArray?
}

class MyModel: Module {
    @ModuleInfo var encoder: Encoder        // 子模块，属性包装器注册
    @ModuleInfo(key: "proj") var outputProj: Linear  // 自定义 key 名
}
```

- `@ModuleInfo` 注册子模块；`@ModuleInfo(key:)` 指定在树里的名字（默认用属性名）。
- 参数名 = 从根到叶子的路径，用 `.` 连接——**这就是 safetensors 里的权重 key**：

```
            model (WhisperModel)
           ├─ encoder
           │   ├─ conv1.weight          ← Conv1d 参数
           │   └─ layers.0.self_attn.q_proj.weight
           │                  ▲
           └─ decoder         └── flatten 后的 key：
                └─ layers.0.self_attn.q_proj.weight
                   "model.encoder.layers.0.self_attn.q_proj.weight"
```

## 2.2 参数树的遍历与操作

核实过的关键方法（`Module.swift`）：

```swift
model.parameters()                          // 所有参数（嵌套结构 ModuleParameters）
model.parameters().flattened()              // → [String: MLXArray]，key 是点路径
model.leafModules()                         // 所有叶子子模块
model.leafModules().flattened()             // → [String: Module]
model.update(parameters: ModuleParameters.unflattened(dict), verify: .all)
                                            // 按 key 加载权重，.all = 严格校验
model.update(modules: ModuleChildren.unflattened(dict))
                                            // 按 key 替换子模块（quantize 内部就用它）
```

一个完整的"加载权重"流程（项目里每个模型的 `fromDirectory` 都是这个模式）：

```
model.safetensors
      │ loadArrays(url:)                → [String: MLXArray]（扁平 key）
      ▼
sanitize(weights:)                      → 重命名 key / reshape（对齐 PyTorch→MLX 差异）
      ▼
（可选）quantize(model:){...}           → 把 Linear 换成 QuantizedLinear 占位
      ▼
ModuleParameters.unflattened(dict)      → 嵌套结构
      ▼
model.update(parameters:verify: .all)   → 写回参数树（严格校验 key 全覆盖、shape 匹配）
      ▼
eval(model)                             → 物化所有权重
```

`verify: .all` 的价值：key 缺失、shape 不匹配、多出未知 key 都会报错——**加载时就把错暴露，而不是推理时静默出错**。

## 2.3 常用层及其参数形状

| 层 | 参数 | 形状约定 |
|----|------|----------|
| `Linear` | `weight`, `bias?` | weight: `[output, input]`（注意是 out×in，与 PyTorch 相同，前向算 `x @ W.T`） |
| `Embedding` | `weight` | `[vocab, dims]` |
| `LayerNorm` | `weight`, `bias` | 逐特征 `[dims]` |
| `Conv1d` | `weight`, `bias?` | MLX 的 Conv1d weight 布局与 PyTorch 不同，加载时要转置（Whisper 的 sanitize 就干这个） |

前向调用约定：层实现了 `UnaryLayer` 协议，直接 `layer(x)` 调用（`callAsFunction`）。

## 2.4 自定义 Module 的模式

项目里所有模型层都是这个套路，记住它：

```swift
class Attention: Module {
    @ModuleInfo(key: "q_proj") var qProj: Linear
    @ModuleInfo(key: "k_proj") var kProj: Linear
    let nHeads: Int                       // 非参数属性，不进树

    init(dim: Int, nHeads: Int) {
        self.nHeads = nHeads
        self._qProj.wrappedValue = Linear(dim, dim)   // 注意：属性包装器用 _ 前缀赋初值
        self._kProj.wrappedValue = Linear(dim, dim)
        super.init()
    }

    func callAsFunction(_ x: MLXArray, cache: MyCache? = nil) -> MLXArray {
        let q = qProj(x); let k = kProj(x)
        ...
    }
}
```

### 下午动手任务

- [ ] B1. 手写一个两层 MLP（Linear→GELU→Linear），用 `@ModuleInfo` 注册，`parameters().flattened()` 打印所有 key 和 shape。
- [ ] B2. 把 B1 的参数手动改几个值（构造新 dict → `unflattened` → `update(parameters:verify:)`），验证 `verify: .all` 在故意删一个 key 时报错。
- [ ] B3. 读 `Sources/MLXAudioSTT/Models/Whisper/WhisperModel.swift` 的 `sanitize(weights:config:)`，列出它做了哪些 key 变换（至少：conv 转置），理解为什么需要 sanitize——**PyTorch checkpoint 的 key/布局 ≠ MLX Module 树的 key/布局**。

---

# Day 2 上午：量化（Quantization）

## 3.1 weight-only 仿射量化原理

本项目用的是 **weight-only** 量化：权重存低位宽整数，推理时反量化回浮点再算（激活值始终是浮点）。仿射（affine）模式：

```
对每组 group_size 个连续权重（沿 input 维分组）：

     w_fp32 ≈ scales[g] * w_quant + biases[g]

存储：w_quant 按 bits 位宽打包进 uint32
     scales/biases 每组各一个浮点数（通常 fp16/bf16）
```

以 `bits=4, group_size=64` 为例：

```
一行权重（input 维 = 256 个 fp32 值）:

量化前:  [w0 w1 w2 ... w255]            256 × 4B = 1024 B
              │ 每 64 个一组，共 256/64 = 4 组
              ▼
量化后:
  packed weight: 256 个 4bit 值 → 8 个挤一个 uint32 → 256×4/32 = 32 个 uint32 = 128 B
  scales:  4 组 × 2B = 8 B
  biases:  4 组 × 2B = 8 B
  合计 ≈ 144 B  →  约 7.1x 压缩（4bit 理论 8x，减去 scale/bias 开销）
```

打包示意（一个 uint32 装 8 个 4bit 值）：

```
uint32: [v7|v6|v5|v4|v3|v2|v1|v0]   每个 v 占 4 bit
         高 ◀──────────────▶ 低
```

checkpoint 里的张量形态（以一个 Linear 为例）：

```
<path>.weight   [out, in×bits/32]  uint32   ← 打包后的量化值
<path>.scales   [out, in/group]    fp16
<path>.biases   [out, in/group]    fp16
```

**加载时判断某层是否量化的标志就是：checkpoint 里存在 `<path>.scales`**（项目里 Whisper/FireRedASR2 的加载代码都是这么判断的）。

## 3.2 quantize(model:filter:) 的工作机制

核实过的签名（`Source/MLXNN/Quantized.swift:106`）：

```swift
public func quantize(
    model: Module,
    filter: (String, Module) -> (groupSize: Int, bits: Int, mode: QuantizationMode)?,
    apply: (Module, Int, Int, QuantizationMode) -> Module? = quantizeSingle(...)
)
```

内部流程：

```
model.leafModules().flattened()
      │  遍历每个叶子模块: (path, module)
      ▼
filter(path, module)                 ← 你写的回调
      │  返回 (groupSize,bits,mode) → 量化这层
      │  返回 nil                  → 跳过
      ▼
quantizeSingle(layer:)               ← 默认实现
      │  Linear    → QuantizedLinear
      │  Embedding → QuantizedEmbedding
      │  已是 Quantized / 其他类型 → nil（不动）
      ▼
model.update(modules: unflattened(updates))   ← 替换进模块树
```

两个用途（本项目都用了）：

1. **导出时**（tools quantize 工具）：量化真实权重，然后保存。
2. **加载时**（`fromDirectory`）：把 Linear **换成空的 QuantizedLinear 占位**（结构替换），再用 `update(parameters:)` 把量化权重灌进去。

### 项目的 8e4d 配方回顾（把知识接回你的实践）

```
quantize(model: model) { path, module in
    guard let linear = module as? Linear,
          linear.weight.shape[1] % group == 0 else { return nil }  // ① 整除约束
    if path.hasPrefix("decoder") {                                  // ② 按路径分层
        return (groupSize: group, bits: 4, mode: .affine)           //    decoder int4
    }
    return (groupSize: group, bits: 8, mode: .affine)               //    encoder int8
}
```

- ① 为什么要求 `input_dim % group_size == 0`：分组打包时最后一组不满就没法存 scales——FireRedASR2 的 subsampling 投影（1280×608，608 % 64 ≠ 0）因此被跳过，保持 fp32。
- ② `path` 就是模块树路径（如 `decoder.layers.0.self_attn.q_proj`），按前缀区分 encoder/decoder 给不同位宽。

## 3.3 量化配置的两种 schema（flat vs per-layer）

`config.json` 里 `quantization` 字段的两种写法：

```
【flat 形式】整个模型统一参数          【per-layer / interleaved 形式】逐层覆盖
{                                     {
  "quantization": {                     "quantization": {
    "group_size": 64,                       "group_size": 64,
    "bits": 4                                "bits": 8,
  }                                          "decoder.layers.0.self_attn.q_proj": {
}                                                "group_size": 64, "bits": 4
                                             },
                                             "decoder.layers.0.mlp.fc1": { ... },
                                             ...（decoder 每层 Linear 一条）
                                         }
                                     }
```

- flat：加载时所有命中的层用同一组 (group,bits)。
- per-layer：顶层是默认值，每层 key 单独覆盖——8e4d 混合精度就靠它。
- 解码逻辑在 `BaseConfiguration`（MLXLMCommon）+ 各模型的 `*QuantizationConfig`（如 `WhisperQuantizationConfig`）。

## 3.4 QuantizedLinear 的前向

```
x [.., in] ──▶ QuantizedLinear ──▶ 内部:
                    weight (uint32 打包) ──┐
                    scales, biases         ├─▶ 反量化/dequant matmul 融合 kernel
                    ─────────────────────────▶ 输出 [.., out]（浮点）
```

- 权重量化 → **内存带宽**大幅下降（decode 是 memory-bound，每步要读全部权重）——这是量化加速 decode 的原理。
- 计算本身仍是浮点 matmul（weight-only 的特点：省显存/带宽，不省算力）。
- `QuantizedLinear.from(linear:groupSize:bits:)` 可以从浮点 Linear 直接构造。

### 上午动手任务

- [ ] C1. 手算：一个 `[1024, 1024]` 的 Linear，fp32 → int4 group 64，存储各是多少字节？压缩比？（答案：4MB → 权重 0.5MB + scales/biases 各 1024×16×2B = 64KB，≈ 6.7x）
- [ ] C2. 用 `QuantizedLinear.from(linear:)` 量化一个 Linear，对比 `linear(x)` 和 `quantized(x)` 的输出误差（max abs diff / 相对误差），分别试 bits=8 和 bits=4，感受位宽对精度的影响。
- [ ] C3. 读 `tools/firered-export/Sources/quantize/main.swift` 的 filter 回调（你已经写过），对照 3.2 的流程图复述一遍。

---

# Day 2 下午：序列化（safetensors）与综合实战

## 4.1 safetensors 格式

HuggingFace 推的安全张量格式（对比 pickle：无代码执行风险，支持 mmap 零拷贝加载）：

```
┌──────────────────────────────────────────────────────┐
│ 8 字节: header 长度 N (uint64 LE)                      │
├──────────────────────────────────────────────────────┤
│ N 字节: JSON header                                   │
│   { "model.encoder.layers.0.q_proj.weight": {         │
│        "dtype": "F32", "shape": [512, 512],           │
│        "data_offsets": [0, 1048576] }, ... }          │
├──────────────────────────────────────────────────────┤
│ 二进制张量数据（连续排列，offset 对齐）                  │
└──────────────────────────────────────────────────────┘
```

MLX 侧 API（`Source/MLX/IO.swift`）：

```swift
let arrays = try loadArrays(url: modelURL)          // → [String: MLXArray]，惰性 mmap
try save(arrays: dict, url: outURL)                  // 保存
// 分片模型: model-00001-of-00002.safetensors → 逐个 loadArrays 再 merge
```

项目里的标准加载循环：

```swift
let safetensors = files.filter { $0.pathExtension == "safetensors" }
                       .sorted { $0.lastPathComponent < $1.lastPathComponent }
var weights: [String: MLXArray] = [:]
for url in safetensors {
    weights.merge(try MLX.loadArrays(url: url)) { _, new in new }
}
```

## 4.2 综合实战：量化小模型全流程（阶段 1 的结业任务）

写一个独立 Swift 脚本（可以放在 tools 包里临时跑，或新建 playground 包），完成：

```swift
// 1. 构造模型
class TinyModel: Module {
    @ModuleInfo var layer1: Linear
    @ModuleInfo var layer2: Linear
    init() {
        _layer1.wrappedValue = Linear(64, 128)   // Linear(input, output)
        _layer2.wrappedValue = Linear(128, 64)
        super.init()
    }
    func callAsFunction(_ x: MLXArray) -> MLXArray { layer2(gelu(layer1(x))) }
}

// 2. 随机输入，记录 fp32 输出
let model = TinyModel()
eval(model)
let x = MLXRandom.normal([4, 64])
let refOut = model(x)

// 3. 量化（layer1 用 int8，layer2 用 int4，练习 per-layer filter）
quantize(model: model) { path, module in
    guard module is Linear else { return nil }
    return path.hasPrefix("layer2") ? (64, 4, .affine) : (64, 8, .affine)
}
eval(model)

// 4. 对比误差
let quantOut = model(x)
print(max(abs(refOut - quantOut)).item(Float.self))

// 5. 保存 → 重新加载 → 再对比
let params = model.parameters().flattened()
try save(arrays: Dictionary(uniqueKeysWithValues: params), url: tmpURL)

let model2 = TinyModel()
quantize(model: model2) { path, module in ... }  // 同样的结构替换
let loaded = try loadArrays(url: tmpURL)
try model2.update(parameters: ModuleParameters.unflattened(loaded), verify: .all)
eval(model2)
print(max(abs(model2(x) - quantOut)).item(Float.self))   // 应为 0
```

**验收标准**：
- int8 层误差 ≪ int4 层贡献的误差；
- 重载后输出与保存前**完全一致**（说明量化参数往返无损）；
- 打印 `model2.parameters().flattened().keys`，能指出哪些是 packed weight、scales、biases。

## 4.3 与下一步（阶段 2/3）的衔接

- 阶段 2（MLXAudioCore）会用到：safetensors 加载、`resolveOrDownloadModel`、音频转 `MLXArray`。
- 阶段 3（STT）会用到：Module 树（encoder/decoder 嵌套）、`MLXFast.scaledDotProductAttention`、KV cache（`MLXLMCommon` 里有 `KVCacheSimple`，项目模型多用手写 cache）、量化加载的 6 条路径。

---

# 两天总验收自测题

1. `let c = a * b` 之后立即 `print(c)`，中间发生了什么？为什么说 MLX 是惰性的？
2. 为什么逐 token decode 时应该每步 `.item()` 而不是攒图？（用计算图膨胀 + 依赖链解释）
3. `model.parameters().flattened()` 返回的 key 是怎么生成的？为什么它能直接对应 safetensors 的 key？
4. `quantize(model:filter:)` 里 filter 返回 nil 和返回元组分别导致什么？`quantizeSingle` 对 `LayerNorm` 会做什么？
5. 为什么要求 `input_dim % group_size == 0`？608 输入的 Linear 用 group 64 会怎样，项目里怎么处理的？
6. weight-only 量化为什么能加速 decode 但不省算力？
7. safetensors 的 header 里有什么？为什么它比 pickle 安全、加载快？
8. config.json 里 flat 和 per-layer 两种 quantization schema 的区别？8e4d 用的是哪种，为什么必须用那种？

# 参考阅读（按需）

- mlx-swift 源码（本机路径）：`tools/whisper-export/.build/checkouts/mlx-swift/Source/`
  - `MLX/Transforms+Eval.swift`、`MLX/MLXArray+Ops.swift`、`MLX/IO.swift`
  - `MLXNN/Module.swift`、`MLXNN/Linear.swift`、`MLXNN/Quantized.swift`
- mlx-swift-lm：`Libraries/MLXLMCommon/KVCache.swift`（`KVCacheSimple`，标准 KV cache 实现）
- MLX 官方文档：https://ml-explore.github.io/mlx/build/html/index.html
