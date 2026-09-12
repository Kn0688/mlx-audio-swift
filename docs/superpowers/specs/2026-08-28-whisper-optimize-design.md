# Whisper medium 第一轮优化设计(A+B+C,int8 基准)

日期:2026-08-28
状态:已获用户批准(2026-08-28)
范围:仅 Mac 端测量;真机验证后续单独进行

## 背景

Whisper 已有两轮优化(见 OPTIMIZATION_NOTES 第二节):

- `49ca656`:预分配 KV buffer(`WhisperLayerCache` slice-assignment)、cross-KV 缓存、
  SDPA、mel 缓存、混合精度量化加载、语言自动检测。
- `ab2f357`:suppression mask per-chunk 预计算(主要收益)、Hann 窗缓存、
  `whisperSinusoids` 向量化。medium fp32 RTF 0.123 → 0.105,5/5 逐字一致。

剩余特征:decoder 每 token 是典型派发密集型负载(medium 24 层,每层 self-attn
q/k/v/out 四个独立 Linear + cross-attn(q/out,KV 已缓存)+ FFN + norm ≈ 300+
kernel/token),每步 `eval(logits)` + argmax 读回 host 一次(流水线排空)。
encoder 输入形状永远固定(30s → `[1, 80, 3000]`,padding load-bearing 不可动)。

FireRedASR2 已验证可迁移的经验:KV buffer 预分配(已做)、QKV 融合(`6440829`)、
compile step(`aedffbf`,Mac 负收益/真机正收益,故默认关)、进程级编译闭包缓存
(VAD 的 SIGILL 教训)、量化后派发占比升高(SenseVoice §18)。

## 目标与基线

**核心问题:在 int8 量化基础上,A/B/C 三项优化各自的收益。**

- 第一步:用 `tools/whisper-export` 的 quantize 产出 medium **uniform int8**
  (group 64)本地模型——真机目标精度,所有收益在它上面测量。
- 双基线:int8 为主,fp32 为参照(同一 bench 集各跑一遍)。
- 待验证假设:量化后 GEMM 成本下降、派发占比升高,减派发类优化(A/B)在 int8
  上的相对收益应大于 fp32。
- 动手前重测基线(记录设备状态、先暖机,遵守笔记十三节测量纪律)。
- 验收:RTF 下降且转写与**同精度优化前**逐字一致(量化本身精度已在此前验收);
  任何一项实测为负即回退并记入笔记。

## A. 图内回喂,消除每 token 同步(`WhisperModel.transcribeChunk`)

- greedy(temperature=0)路径:argmax 结果以 `MLXArray` 留在图里,直接回喂下一步
  `decoder(tokens:)`;host 每 K=8 步 `asArray` 读回一块,统一检查 EOT、追加文本、
  发 streaming delta。
- 每步仍 `asyncEval(nextToken)`(无阻塞提交,防止懒惰图无限膨胀)。
- EOT 出现在块中间:截断;KV cache 多走的 ≤ K-1 步随 chunk 结束丢弃。
- temperature > 0 走原逐步路径,不变。
- 副作用:streaming delta 粒度从每 token 变为每 K token(文档注明)。

## B. decoder self-attn QKV 融合 + 可选 compile step(`WhisperLayers`)

- 加载时 sanitize 合并 decoder self-attn `q/k/v_proj` 为单个 `w_qkv`
  (k 无 bias,补零);量化权重的 QuantizedLinear packed 权重沿输出维拼接
  (FireRed 融合 4bit Linear 已验证)。int8/fp32 共用一份代码,仓库权重格式不变。
- compile 前置:当前 self-attn 每步切片 KV cache `0..<end`,形状每步变化,编译
  缓存会失效。固定形状路径:full-buffer attention + 加性因果 mask(超当前位置
  置 -1e9),即 FireRed 批量路径的做法。固定形状走 compile,变长走原路径。
- compile 开关默认关;进程级缓存编译闭包(键 = 模块实例 + 形状);仅 GPU 启用
  (iOS MLX 无 CPU 编译后端)。

## C. encoder compile()

- 输入形状固定 `[1, nMels, 3000]`,compile 后每 chunk 一次图回放。
- 进程级缓存,键 = `(encoder 实例, nMels, 帧数)`;仅 GPU。

## 错误处理与回退

- compile 路径仅 GPU;CPU/异常回退 eager 路径,行为不变。
- 任一优化数值发散或实测负收益:回退该项,记入 OPTIMIZATION_NOTES。

## 测试

沿用 `WhisperTests` 风格(Swift Testing):

- QKV 融合前后单层输出 1e-5 对齐(fp32 与 int8 各一)。
- 固定形状加性 mask 语义(超界位置不影响 softmax)。
- compiled vs plain decode step 逐 step logits 对齐。
- 图内回喂 vs 逐步同步:转写逐字一致,含 EOT 落在块中间的用例。
- encoder compile 输出 1e-5 对齐。
- bench 复跑既有 5 文件集,encoder/decode 分段计时(FireRed TIMING 经验),
  int8 + fp32 双精度各出一份数。

## 交付物

1. `tools/whisper-export` 产出 medium int8 本地模型(不上传,本地实验用)。
2. A/B/C 三项实现(各带开关,默认:A 开、B 融合开 compile 关、C 开)。
3. 测试如上。
4. OPTIMIZATION_NOTES 新增一节:三项在 int8 vs fp32 上的收益对比、
   "量化后减派发类优化收益放大"假设的验证结论。
