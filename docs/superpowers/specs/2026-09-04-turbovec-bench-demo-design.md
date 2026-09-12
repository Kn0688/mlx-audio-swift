# turbovec 集成 benchmark 设计（MLXSTTDemo）

日期:2026-09-04
状态:已批准(用户 "干吧")

## 目标

把 `~/Documents/github/deep-dive-vector/on-device/turbovec-ios/dist/turbovec.xcframework`
(TurboQuant 量化向量索引,C ABI,静态库)集成进 MLXSTTDemo,与现有
EmbeddingBench 结合,一次运行输出:turbovec 建索引耗时、搜索耗时、索引体积、
内存变化,以及召回率(turbovec top-10 vs 暴力 top-10 重合度)。

## 已确认决策

- 测试内容:性能 + 召回率
- bit_width:只测 4bit(dim=1024/512 均满足 dim % 8 == 0)
- 结构:嵌入现有 EmbeddingBench(方案 A),不新建独立 UI
- 集成:project.yml 相对路径引用 xcframework(方案 A),不提交二进制

## 库 API(turbovec.h)

```
tv_index_new(dim, bit_width) -> TvIndex*   // bit_width ∈ {2,3,4}
tv_index_calibrate(idx, sample, rows)      // representative sample,一次
tv_index_add(idx, vectors, rows)           // 可分批
tv_index_prepare(idx)                      // 最后一次 add 之后
tv_index_search(idx, queries, nq, k, &out) // out: scores/indices 各 nq*k
tv_index_to_bytes(idx, &out)               // 序列化大小
tv_index_len/dim/bit_width(idx)
配套 free:tv_index_free / tv_search_result_free / tv_bytes_free
错误:TvStatus 枚举,Ok==0;任何返回指针由对应 tv_*_free 释放
```

slice:ios-arm64(6.3MB)+ ios-arm64_x86_64-simulator。无 macOS slice,
数值验证只能在 iOS 真机/模拟器。

## 设计

### 新文件 `Examples/MLXSTTDemo/MLXSTTDemo/TurboVecBench.swift`

`final class TurboVecIndex` 封装 C ABI:

- `init?(dim: Int, bitWidth: Int = 4)` — tv_index_new,NULL → nil
- `calibrate(_ vectors: [Float], rows: Int) throws`
- `add(_ vectors: [Float], rows: Int) throws`
- `prepare() throws`
- `serializedSize() throws -> Int` — tv_index_to_bytes + tv_bytes_free
- `search(query: [Float], k: Int) throws -> (scores: [Float], indices: [Int])`
  — 单查询(nq=1),与真实使用形态一致
- `deinit { tv_index_free }`
- TvStatus != Ok → 抛 `TurboVecError(status:)`,带名称描述

### EmbeddingBench.run() 尾部改动

1. 暴力检索 `searchBench` 升级:除耗时外返回每个采样 query 的 top-10
   indices(topk 提取在计时区间外);采样 query 集合(stride 等距)提取为
   共享变量,两个 bench 用同一批。
2. turbovec 段(dim % 8 == 0 时执行,否则记日志跳过):
   - logMemory("before turbovec")
   - 分段计时:calibrate(全量向量做 sample)→ add(全量一批)→ prepare
   - serializedSize → 报索引 MB 及相对 fp32 的压缩比
   - 逐 query search(nq=1, k=10),报 avg/p50;每个 query 的 top-10 与暴力
     top-10 求交集 ÷10,平均得 `recall@10 vs brute`
   - logMemory("after turbovec search"),index 释放后再 logMemory
3. 日志新增段落示例:

```
turbovec: calibrate Xms, add Yms, prepare Zms, index 1.2MB (fp32 40.0MB, 33x)
turbovec search: 100 queries, avg 0.31ms, p50 0.30ms (brute avg 2.41ms → 7.8x)
turbovec recall@10 vs brute: 0.987
```

4. 错误处理:任何 turbovec 失败记日志并跳过该段,不影响 embedding/暴力
   结果。

注意:采样 query 本身是语料向量,暴力 top-1 必为自身;turbovec 因量化
不一定把自身排第一,recall@10 会受此轻微拉低。这是"近似 vs 精确一致度"
指标的固有特性,两维(1024/512)各自自比不受影响。

### project.yml

加 framework 依赖:

```yaml
- framework: ../../../../deep-dive-vector/on-device/turbovec-ios/dist/turbovec.xcframework
  embed: false
```

改完 `./generate.sh` 重新生成。Swift 侧 `import turbovec`。

## 验证

- xcodebuild 双端编译(iOS + iOS Simulator)
- 真机跑 benchmark,召回率数字本身是接线正确性检验(接错则 recall 异常低)

## 非目标

- 不做 bit_width 2/3 档对比
- 不做索引持久化到磁盘 / 加载路径(只测 to_bytes 大小)
- 不动 UI(复用现有"开始测试"按钮和维度 picker)
