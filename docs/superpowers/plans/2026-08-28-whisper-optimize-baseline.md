# Whisper 优化测量记录(2026-08-28,Mac)

设备:Mac(台式,交流供电)。bench 集:`.scratch/whisper-bench-wavs`(Tests/media
6 个输入 wav,71.9s 音频,中英文混合,不 pin --lang)。模型:medium
(fp32 = 本地 `openai/whisper-medium` 快照;int8 = `tools/whisper-export/out-int8`,
uniform int8 group 64,877MB)。

命令(每个配置一条,`WHISPER_TIMING=1`):

```bash
cd tools/whisper-export
WHISPER_TIMING=1 .build/release/bench <model> ../../.scratch/whisper-bench-wavs <out>.jsonl 2><out>.timing.log
```

## 优化前基线(Task 1)

| 配置 | 总 RTF | 推理耗时 | 文本一致性 |
|---|---|---|---|
| fp32(base-fp32) | 0.1108 | 8.0s | — |
| int8(base-int8) | 0.0707 | 5.1s | 与 fp32 6/6 逐字一致 |

- int8 本身比 fp32 快 1.57x。
- TIMING 分解:mel 计入 enc(mel 是懒惰求值,被 `eval(encoderHidden)` 覆盖);
  dec 占大头(如 conversational_a fp32:enc 0.26s / dec 2.55s;int8:enc 0.28s /
  dec 1.16s——量化后 dec 占比下降但仍最大;enc 几乎不吃 int8,符合预期:encoder
  一次性大 GEMM 是计算/带宽混合型,decoder 是逐 token GEMV 纯带宽型)。
- intention.wav(1.5s 短音频)RTF ~0.27 远超均值:30s 定窗固定成本主导。

## 各优化结果(Task 2/3/4/5 后补)

### A. 图内回喂(Task 2)

| 配置 | 总 RTF | enc | dec | 文本 |
|---|---|---|---|---|
| fp32 base / A | 0.1108 → 0.1019 | 1.92 → 1.78 | 6.01 → 5.54(-7.8%) | 6/6 一致 |
| int8 base / A | 0.0707 → 0.0635 | 1.76 → 1.79 | 3.32 → 2.78(**-16.3%**) | 6/6 一致 |

**假设验证成立**:int8 上 decode 段收益(-16.3%)显著大于 fp32(-7.8%)——
量化后 GEMV 带宽成本下降,每 token 同步/派发占比升高,消同步收益放大。

### B1. QKV 融合(Task 3)

| 配置 | 总 RTF | dec | 文本 |
|---|---|---|---|
| int8 A / B1 | 0.0635 → 0.0634 | 2.78 → 2.74 | 6/6 一致 |
| fp32 A / B1(两轮) | 0.1019 → 0.1066 → 0.1148 | 5.54 → 5.79 → 6.10 | 6/6 一致 |

Mac 上噪声内持平甚至略负——但 fp32 两轮复测中**未改动的 enc 段也在同步劣化**
(1.78 → 1.85 → 2.14),说明机器状态在漂移,fp32 结论不可信。融合让 fused 输出
多了 3 个 slice,抵消了少 2 次 GEMM 的派发收益。保留(真机派发延迟更高,且是
B2 编译步的前置),真机数据待补。

### B2. compile step / C. encoder compile

| 配置 | 总 RTF | enc | dec | 文本 |
|---|---|---|---|---|
| int8 A+B1+C(B2 off) | 0.0701* | 2.27* | 2.76 | 6/6 一致 |
| int8 A+B1+C+B2 on | 0.0614 | 1.69 | 2.73 | 6/6 一致 |
| fp32 A+B1+C(B2 off) | 0.1021 | 1.71 | 5.61 | 6/6 一致 |
| fp32 A+B1+C+B2 on | 0.1016 | 1.71 | 5.58 | 6/6 一致 |

\* b2off-int8 的 enc 2.27 含首个 chunk 的一次性 Metal JIT trace(~0.62s,
0.895s vs 稳态 0.274s);Metal 系统 shader 缓存跨进程复用,b2on 进程首轮
仅 0.309s。稳态 compiled enc ≈ 0.276s vs eager 0.288s(~4%)。

- **B2(compile step)Mac 无收益**:dec 逐 chunk 持平(1.000 vs 1.004 等),
  与 FireRed 第十节 Mac 阴性结论一致。开关保留,待真机。
- **C(encoder compile)稳态 enc -4~7%**,一次性 trace 成本长音频可忽略、
  短音频一次性场景净亏(demo 用 warmUp 吸收)。
- 测试 13/13。期间抓到一个真 bug:编译图输出 K/V 交错 append 与读取端
  `[logits, K..., V...]` 布局错位,`compiledDecodeStepMatchesPlainStep`
  (diff 0.79)直接抓住。

## 最终汇总

| | fp32 | int8 |
|---|---|---|
| base | 0.1108 | 0.0707 |
| 全量(A+B1+C,B2 off) | 0.1021(-7.9%) | 稳态 ~0.062(-12%) |
| 全量 + B2 on | 0.1016(-8.3%) | 0.0614(-13.2%) |

## 附:8e4d(encoder int8 + decoder int4)实验 —— 负结果

| 配置 | 体积 | RTF(B2 off/on) | 文本 |
|---|---|---|---|
| int8 g64 | 877MB | 0.0634 / 0.0614 | 6/6 一致 |
| 8e4d g64 | 649MB | 0.0652 / **0.0571** | 4/6 diff,noisy_audio 整段幻听 |
| 8e4d g32 | ~700MB | 0.0790 / 0.0697 | 仍幻听且更慢 |

结论:Whisper greedy 下 int4 decoder 在噪声音频上有幻听风险,与 group 粒度
无关。部署决策(2026-08-28):**用 8e4d**,噪声段幻听留作已知跟进项。
顺带修了混合精度加载 bug(quantize 的 override 键已是 w_qkv,加载侧回退映射
把 4bit 顶成 8bit 导致 shape mismatch;改为精确键优先)。


