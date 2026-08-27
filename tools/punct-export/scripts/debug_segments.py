#!/usr/bin/env python3
"""逐段复现 sherpa-onnx OfflinePunctuationCtTransformerImpl::AddPunctuation,
直接跑 onnxruntime,打印每段的 start/end/len/dot_index 与 argmax 序列。

usage: debug_segments.py <onnx_model_dir> <text...>
"""
import math
import sys
from pathlib import Path

import numpy as np
import onnxruntime as ort

PUNC_LIST = ["<unk>", "_", "，", "。", "？", "、"]
DOT, QUEST, COMMA, PAUSE, UNDER = 3, 4, 2, 5, 1


def split_utf8(text: str):
    # 对齐 sherpa-onnx SplitUtf8:多字节字符独立成词,ASCII 字母数字合并,
    # ASCII 标点独立,空白丢弃(与 Swift PuncTokenizer.split 同逻辑)。
    ans, pending = [], ""

    def flush():
        nonlocal pending
        if pending:
            ans.append(pending)
            pending = ""

    for ch in text:
        b = ch.encode("utf-8")
        n = len(b)
        if n >= 3 or (n == 1 and (ispunct(b[0]) or isspace(b[0]))):
            flush()
            if not (n == 1 and isspace(b[0])):
                ans.append(ch)
        elif n == 1:
            pending += ch
        else:
            pending += ch  # 2-byte: 简化,样例里没有
    flush()
    return ans


def ispunct(c):
    return c != 0x27 and (0x21 <= c <= 0x2F or 0x3A <= c <= 0x40
                          or 0x5B <= c <= 0x60 or 0x7B <= c <= 0x7E)


def isspace(c):
    return c == 0x20 or 0x09 <= c <= 0x0D


def main():
    model_dir = Path(sys.argv[1])
    tokens = __import__("json").loads((model_dir / "tokens.json").read_text())
    token2id = {t: i for i, t in enumerate(tokens)}
    unk = token2id.get("<unk>", 0)

    sess = ort.InferenceSession(str(model_dir / "model.onnx"))

    for text in sys.argv[2:]:
        words = split_utf8(text)
        ids = [token2id.get(w.lower(), unk) for w in words]
        n = len(ids)
        seg, max_len = 20, 200
        num_segments = math.ceil((n + seg - 1) / seg)
        puncts, last = [], -1
        print(f"=== n={n} num_segments={num_segments}")
        for i in range(num_segments):
            this_start = i * seg
            this_end = min(this_start + seg, n)
            if last != -1:
                this_start = last
            x = np.array([ids[this_start:this_end]], dtype=np.int32)
            length = x.shape[1]
            out = sess.run(None, {"inputs": x, "text_lengths": np.array([length], dtype=np.int32)})[0]
            this_p = out[0].argmax(-1).tolist()
            dot_index, comma_index = -1, -1
            for m in range(len(this_p) - 2, 0, -1):
                p = this_p[m]
                if p in (DOT, QUEST):
                    dot_index = m
                    break
                if comma_index == -1 and p == COMMA:
                    comma_index = m
            if dot_index == -1 and length >= max_len and comma_index != -1:
                dot_index = comma_index
                this_p[dot_index] = DOT
            if dot_index == -1:
                if last == -1:
                    last = this_start
                if i == num_segments - 1:
                    dot_index = len(this_p) - 1
            else:
                last = this_start + dot_index + 1
            if dot_index != -1:
                puncts.extend(this_p[: dot_index + 1])
            print(f"seg{i}: [{this_start},{this_end}) len={length} "
                  f"dot={dot_index} comma={comma_index} last={last} "
                  f"ids={ids[this_start:this_end]}")
        pieces = []
        for i, p in enumerate(puncts):
            if i >= len(words):
                break
            w = words[i]
            if i > 0 and ord(pieces[-1][0]) < 0x80 and ord(w[0]) < 0x80:
                pieces.append(" ")
            pieces.append(w)
            if p != UNDER:
                pieces.append(PUNC_LIST[p])
        if pieces[-1] in (PUNC_LIST[COMMA], PUNC_LIST[PAUSE]):
            pieces[-1] = PUNC_LIST[DOT]
        if pieces[-1] not in (PUNC_LIST[DOT], PUNC_LIST[QUEST]):
            pieces.append(PUNC_LIST[DOT])
        print("  ->", "".join(pieces))


if __name__ == "__main__":
    main()
