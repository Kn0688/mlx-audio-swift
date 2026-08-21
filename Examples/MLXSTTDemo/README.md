# MLXSTTDemo

最小 iOS 真机 STT 验证工程:参照 SenseTranscription 的核心链路
(录音/导入 → 16kHz 转换 → VAD 切分 → 逐段解码),推理引擎从
onnxruntime/sherpa-onnx 换成本仓库的 MLX 实现。非必要功能(历史记录、
播放器、Widget、分享扩展、标点模型等)全部去掉。

## 功能

- 两个模型,运行时首次使用从 HuggingFace 下载(HubCache 缓存;
  通过 `HF_ENDPOINT=https://hf-mirror.com` 走镜像,见
  `MLXSTTDemoApp.init`):
  - **FireRedASR2 中文**:`Kn90688/mlx-fireredasr`,beam size 可调(默认 3)
  - **Parakeet English**:`Kn90688/mlx-parakeet`(8bit 量化)
- 录音(AVAudioRecorder,AAC 44.1kHz)或 `.fileImporter` 导入音视频
  文件(视频自动用 AVAssetExportSession 提取音轨转 m4a)
- 识别结果**实时追加写入** `Documents/transcript_*.txt`(文件 App →
  我的 iPhone → MLXSTTDemo 可见),中途被杀不丢已识别部分;也可通过
  系统分享面板导出,末尾附模型、beam、耗时统计
- ≤30s 整段解码;>30s 走长音频管线(峰值内存与时长解耦,详见
  `OPTIMIZATION_NOTES.md` §13):
  - 音频流式解码到临时 PCM 文件(120s/块,vDSP 降混 + 增量重采样),
    不在内存持有整段波形
  - Silero VAD 内置在 bundle(`Models/silero-vad/`,~2MB,无网络依赖),
    按 10 分钟切片读回 PCM 切分(阈值 0.5 / 最短语音 250ms / 最短静音
    500ms / 最长段 20s),段就绪立即解码并释放
- `Memory.cacheLimit = 512MB`:防止变长输入导致 MLX GPU buffer cache
  无限增长被 jetsam(真机实测 ~14MB/段不设限)
- 屏幕常亮 + 后台任务,长音频转写不被挂起
- 全路径落盘日志(`Documents/mlxsttdemo.log`,含设备状态/内存曲线/
  每段 sched+infer+return 分解计时),面板为手动刷新快照
- 显示进度、段数、推理耗时、RTF;支持卸载模型释放内存

## 构建运行

需要 XcodeGen 生成工程,然后用 Xcode 打开,选真机运行(MLX 需要真机
GPU,模拟器不可用):

```bash
cd Examples/MLXSTTDemo
./generate.sh   # xcodegen + 剥离多余 folder 引用 + 种 Package.resolved
open MLXSTTDemo.xcodeproj
```

注意:改 `project.yml` 后重跑 `./generate.sh`(不要单独跑
`xcodegen generate`,否则 folder 引用会导致 PACKAGE GUID 重复错误)。

首次运行前在 Xcode 里把 Signing 的 Team 改成你自己的
(target → Signing & Capabilities)。

要求:iOS 17+ 真机(Apple Silicon),Xcode 16.4+。模型在首次使用时
联网下载(FireRedASR2 bf16 约 1.1GB,Parakeet 8bit 约 600MB),请在
Wi-Fi 下进行。

## 已知限制

- FireRedASR2 bf16 模型较大,老设备(内存 < 4GB)可能吃紧;可换 int8
  量化版本(参考 `tools/firered-export`)。
- 模型缓存在内存中常驻,点"释放模型内存"可卸载。
- 后台/锁屏续录、长音频边录边转等没有实现——这是验证管线用的最小
  demo,不是完整产品。
