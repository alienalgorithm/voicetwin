"""音质排查：并行 A/B 对比定位 V5 合成里「机器人/电音感」的真正来源。

复用训练实测 49050009684 的 models-warm（不重新训练），用老师第一段国考讲稿的前两句，
同时对比 12 组：音色 LoRA 轮数（0/1/2/8）、cfg_rate（0.7/1.0/1.3）、参考录音（0007 旧课 vs 1.wav 新棚录）
以及非扩散架构 v2ProPlus 底模 + 老师练好的 20 轮语气 GPT。
同时输出 4-10 kHz 频段能量差、声纹「像你本人 %」与识别校验，并打包真实音频供盲听。
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import soundfile as sf

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "research" / "训练实测"))
sys.path.insert(0, str(ROOT / "research" / "GitHub生成"))

SENTENCES = [
    ("在今年的国考中，至少百分之九十八点七的人会落榜。", 20973704),
    ("那为什么，总共二百七十万人，为什么还要挤进今年的国考？", 20876894),
]

VARIANTS = [
    {"id": "01_s8_c13_oldref", "ver": "v5dev", "lora": 8, "gpt": 20, "cfg": 1.3, "steps": 32, "ref": "old", "desc": "现用对照：s8-g20, cfg=1.3, 旧参考 0007"},
    {"id": "02_base_c13_oldref", "ver": "v5dev", "lora": 0, "gpt": 20, "cfg": 1.3, "steps": 32, "ref": "old", "desc": "0轮LoRA(纯V5底模)+g20, cfg=1.3, 旧参考"},
    {"id": "03_base_c10_oldref", "ver": "v5dev", "lora": 0, "gpt": 20, "cfg": 1.0, "steps": 32, "ref": "old", "desc": "0轮LoRA(纯V5底模)+g20, cfg=1.0, 旧参考"},
    {"id": "04_base_c07_oldref", "ver": "v5dev", "lora": 0, "gpt": 20, "cfg": 0.7, "steps": 32, "ref": "old", "desc": "0轮LoRA(纯V5底模)+g20, cfg=0.7, 旧参考"},
    {"id": "05_s1_c13_oldref", "ver": "v5dev", "lora": 1, "gpt": 20, "cfg": 1.3, "steps": 32, "ref": "old", "desc": "1轮LoRA+g20, cfg=1.3, 旧参考"},
    {"id": "06_s1_c10_oldref", "ver": "v5dev", "lora": 1, "gpt": 20, "cfg": 1.0, "steps": 32, "ref": "old", "desc": "1轮LoRA+g20, cfg=1.0, 旧参考"},
    {"id": "07_s2_c13_oldref", "ver": "v5dev", "lora": 2, "gpt": 20, "cfg": 1.3, "steps": 32, "ref": "old", "desc": "2轮LoRA(官方默认)+g20, cfg=1.3, 旧参考"},
    {"id": "08_s2_c10_oldref", "ver": "v5dev", "lora": 2, "gpt": 20, "cfg": 1.0, "steps": 32, "ref": "old", "desc": "2轮LoRA(官方默认)+g20, cfg=1.0, 旧参考"},
    {"id": "09_s8_c07_oldref", "ver": "v5dev", "lora": 8, "gpt": 20, "cfg": 0.7, "steps": 32, "ref": "old", "desc": "8轮LoRA+g20, 低cfg=0.7, 旧参考"},
    {"id": "10_s2_c10_newref", "ver": "v5dev", "lora": 2, "gpt": 20, "cfg": 1.0, "steps": 32, "ref": "new", "desc": "2轮LoRA+g20, cfg=1.0, 新棚录 1.wav 参考"},
    {"id": "11_base_c10_newref", "ver": "v5dev", "lora": 0, "gpt": 20, "cfg": 1.0, "steps": 32, "ref": "new", "desc": "0轮LoRA(纯V5底模)+g20, cfg=1.0, 新棚录 1.wav 参考"},
    {"id": "12_v2pp_base_newref", "ver": "v2ProPlus", "lora": 0, "gpt": 20, "cfg": None, "steps": 32, "ref": "new", "desc": "v2ProPlus(非扩散VITS底模)+g20, 新棚录 1.wav 参考"},
]


def band_profile(wav: np.ndarray, sr: int) -> Dict[str, float]:
    frame, hop = 2048, 512
    if len(wav) < frame * 2:
        return {}
    frames = np.lib.stride_tricks.sliding_window_view(wav.astype(np.float32), frame)[::hop]
    rms = np.sqrt(np.mean(frames ** 2, axis=1) + 1e-12)
    thr = max(float(np.percentile(rms, 60)) * 0.5, 0.005)
    active = frames[rms > thr]
    if len(active) < 4:
        active = frames
    active = active / (np.sqrt(np.mean(active ** 2, axis=1, keepdims=True)) + 1e-12)
    win = np.hanning(frame)
    spec = np.abs(np.fft.rfft(active * win, axis=1))
    freqs = np.fft.rfftfreq(frame, 1.0 / sr)
    pwr = spec ** 2
    mean_db = 10.0 * np.log10(np.mean(pwr, axis=0) + 1e-15)

    def b(lo: float, hi: float) -> float:
        m = (freqs >= lo) & (freqs < hi)
        return round(float(np.mean(mean_db[m])), 2) if np.any(m) else 0.0

    return {
        "0_1k": b(0, 1000),
        "1_4k": b(1000, 4000),
        "4_10k": b(4000, 10000),
        "5_7k": b(5000, 7000),
        "10_16k": b(10000, 16000),
        "sr": int(sr),
    }


def pick_ref(project: Any, mode: str) -> Dict[str, Any]:
    bank_path = project.root / "refs_bank.json"
    entries = json.loads(bank_path.read_text(encoding="utf-8")).get("entries", [])
    if mode == "old":
        for e in entries:
            if e.get("id") == "0007_4610d2_0117":
                return e
        for e in entries:
            if str(e.get("id", "")).startswith("0007_"):
                return e
    # mode == "new": pick a clean 5~8.5s pure/mostly-zh clip from 1.wav or 001.1.1.1.-.wav
    cands = [
        e for e in entries
        if (str(e.get("id", "")).startswith("1_") or str(e.get("id", "")).startswith("001_1_1_1"))
        and 4.5 <= float(e.get("dur") or 0) <= 8.5
        and not e.get("tail_bad")
        and float(e.get("en_ratio") or 0) <= 0.15
    ]
    cands.sort(key=lambda e: (-float(e.get("base") or 0), str(e.get("id"))))
    if cands:
        return cands[0]
    return entries[0]


def trim_silence(x: np.ndarray, sr: int) -> np.ndarray:
    hop = max(1, int(sr * 0.01))
    n = len(x) // hop
    if n < 3:
        return x
    rms = np.sqrt(np.mean(x[:n * hop].reshape(n, hop) ** 2, axis=1) + 1e-12)
    idx = np.flatnonzero(rms > 0.003)
    if idx.size == 0:
        return x
    s = max(0, int(idx[0]) * hop - int(0.03 * sr))
    e = min(len(x), int(idx[-1] + 1) * hop + int(0.05 * sr))
    return x[s:e]


def cmd_run(a: argparse.Namespace) -> int:
    import train_exp as te
    import gh_gen as gg
    from voicetwin.backends.base import SynthRequest, get_backend
    from voicetwin.backends.gptsovits import PRETRAINED_SOVITS, _epoch
    from voicetwin.config import load_config
    from voicetwin.eval.speaker import SimilarityJudge
    from voicetwin.utils.audio import load_audio, normalize_lufs
    from voicetwin import workflows as wf

    v = next(x for x in VARIANTS if x["id"] == a.variant)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)

    te.unpack(Path(a.restore), drop=True)
    layout = gg.gh_layout()
    gsv_root = Path(layout["gsv"])
    sv_dir = Path(layout["sv"])
    ws_dir = Path(layout["work"]) / "workspace"

    infer_cfg: Dict[str, Any] = {"sample_steps": v["steps"]}
    if v["cfg"] is not None:
        infer_cfg["cfg_rate"] = float(v["cfg"])
    else:
        infer_cfg["cfg_rate"] = "auto"

    cfg = load_config(
        overrides={
            "workspace": str(ws_dir),
            "backend": "gptsovits",
            "similarity": {"model_dir": str(sv_dir)},
            "backends": {
                "gptsovits": {
                    "root": str(gsv_root),
                    "python": sys.executable,
                    "port": 9880,
                    "is_half": False,
                    "startup_timeout": 900,
                    "version": v["ver"],
                    "infer": infer_cfg,
                }
            },
        },
        user_config=False,
    )
    project = wf.open_project(cfg, "老师", must_exist=True)
    backend = get_backend("gptsovits", cfg, project)
    judge = SimilarityJudge.for_project(cfg, project)

    # Save sources.json + reference audio spectral audit on runner 01
    audit: Dict[str, Any] = {}
    if v["id"] == "01_s8_c13_oldref":
        src_json = project.root / "sources.json"
        if src_json.exists():
            sdata = json.loads(src_json.read_text(encoding="utf-8"))
            audit["sources"] = {
                k: {kk: val for kk, val in info.items() if kk in ("file", "denoised", "denoise_reason", "snr_db", "sr", "done")}
                for k, info in sdata.items() if isinstance(info, dict)
            }
        for tag in ("old", "new"):
            re_entry = pick_ref(project, tag)
            rp = project.abspath(re_entry["path"])
            rx, rsr = load_audio(rp, target_sr=None)
            audit[f"ref_{tag}"] = {
                "id": re_entry["id"],
                "text": re_entry["text"],
                "dur": round(len(rx) / rsr, 2),
                "bands": band_profile(rx, rsr),
            }
            sf.write(out / f"ref_{tag}_{re_entry['id']}.wav", rx, rsr, subtype="PCM_16")

    exp = backend.exp_name
    gpt_files = [p for p in gsv_root.glob(f"GPT_weights_v5dev/{exp}-e*.ckpt") if _epoch(p) == v["gpt"]]
    if not gpt_files:
        raise SystemExit(f"找不到 GPT epoch {v['gpt']}")
    gpt_path = max(gpt_files, key=lambda p: p.stat().st_mtime)

    if v["ver"] == "v2ProPlus":
        sov_path = gsv_root / PRETRAINED_SOVITS["v2ProPlus"]
    elif v["lora"] == 0:
        sov_path = gsv_root / PRETRAINED_SOVITS["v5dev"]
    else:
        sov_files = [p for p in gsv_root.glob(f"SoVITS_weights_v5dev/{exp}_e*_s*.pth") if _epoch(p) == v["lora"]]
        if not sov_files:
            raise SystemExit(f"找不到 LoRA epoch {v['lora']}")
        sov_path = max(sov_files, key=lambda p: p.stat().st_mtime)

    ref_entry = pick_ref(project, v["ref"])
    ref_path = project.abspath(ref_entry["path"])
    ref_text = str(ref_entry["text"])
    print(f"[{v['id']}] sov={sov_path.name} gpt={gpt_path.name} ref={ref_entry['id']} cfg={v['cfg']} steps={v['steps']}", flush=True)

    backend.use_checkpoint({"id": v["id"], "sovits": str(sov_path), "gpt": str(gpt_path)})

    pieces: List[np.ndarray] = []
    out_sr = 0
    seg_info: List[Dict[str, Any]] = []
    t0 = time.time()
    try:
        for idx, (text, seed) in enumerate(SENTENCES, 1):
            wpath = out / f"seg{idx}.wav"
            req = SynthRequest(
                text=text,
                lang="zh",
                ref_audio=ref_path,
                ref_text=ref_text,
                ref_lang="zh",
                seed=seed,
                speed=1.0,
                cfg_rate=v["cfg"],
            )
            t1 = time.time()
            backend.synthesize(req, wpath)
            sec = round(time.time() - t1, 1)
            x, sr = load_audio(wpath, target_sr=None)
            x = trim_silence(x, sr)
            x = normalize_lufs(x, sr, -22.0)
            out_sr = sr
            pieces.append(x)
            sc = judge.score(x, sr) if judge and judge.available else None
            seg_info.append({
                "index": idx,
                "text": text,
                "sec": sec,
                "dur": round(len(x) / sr, 2),
                "pct": round(float(sc.percent), 1) if sc and sc.percent is not None else None,
                "sim": round(float(sc.similarity), 4) if sc and sc.similarity is not None else None,
                "bands": band_profile(x, sr),
            })
            wpath.unlink(missing_ok=True)
            print(f"  seg{idx}: {sec}s, dur={len(x)/sr:.2f}s, pct={seg_info[-1]['pct']}, bands={seg_info[-1]['bands']}", flush=True)
    finally:
        backend.stop()

    pad = np.zeros(int(0.30 * out_sr), dtype=np.float32)
    full = np.concatenate([pieces[0], pad, pieces[1]])
    wav_out = out / f"{v['id']}.wav"
    sf.write(wav_out, full, out_sr, subtype="PCM_16")

    res = {
        "id": v["id"],
        "desc": v["desc"],
        "ver": v["ver"],
        "lora": v["lora"],
        "gpt": v["gpt"],
        "cfg": v["cfg"],
        "steps": v["steps"],
        "ref_id": ref_entry["id"],
        "sov_file": sov_path.name,
        "gpt_file": gpt_path.name,
        "sr": out_sr,
        "total_sec": round(time.time() - t0, 1),
        "bands": band_profile(full, out_sr),
        "mean_pct": round(float(np.mean([s["pct"] for s in seg_info if s["pct"] is not None])), 1),
        "segments": seg_info,
        "audit": audit,
    }
    (out / f"{v['id']}.json").write_text(json.dumps(res, ensure_ascii=False, indent=2), encoding="utf-8")
    return 0


def cmd_collect(a: argparse.Namespace) -> int:
    src = Path(a.art)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    rows: List[Dict[str, Any]] = []
    audit: Dict[str, Any] = {}
    wavs: List[Path] = []
    for jf in sorted(src.rglob("*.json")):
        d = json.loads(jf.read_text(encoding="utf-8"))
        rows.append(d)
        if d.get("audit"):
            audit = d["audit"]
    for wf in sorted(src.rglob("*.wav")):
        dst = out / wf.name
        dst.write_bytes(wf.read_bytes())
        wavs.append(dst)

    rows.sort(key=lambda r: r["id"])
    ref_new_4_10 = ((audit.get("ref_new") or {}).get("bands") or {}).get("4_10k")
    ref_old_4_10 = ((audit.get("ref_old") or {}).get("bands") or {}).get("4_10k")

    lines = [
        "# 音质排查 A/B 实测报告（定位「电音/机器人感」来源）",
        "",
        f"- 参考录音 4–10 kHz 基准：新棚录 `1.wav` = `{ref_new_4_10}` dB；旧课 `0007` = `{ref_old_4_10}` dB",
        "",
        "| 编号 | 说明 | 像你本人 | 采样率 | 4–10kHz (dB) | 5–7kHz (dB) | 10–16kHz (dB) | 相比新棚录 4–10k 差值 |",
        "|---|---|---:|---:|---:|---:|---:|---:|",
    ]
    for r in rows:
        b = r.get("bands") or {}
        diff = f"{b.get('4_10k', 0) - ref_new_4_10:+.1f}" if ref_new_4_10 is not None and "4_10k" in b else "—"
        lines.append(
            f"| `{r['id']}` | {r['desc']} | {r.get('mean_pct')}% | {r.get('sr')} | "
            f"{b.get('4_10k')} | {b.get('5_7k')} | {b.get('10_16k')} | {diff} |"
        )
    if audit:
        lines += ["", "## 参考录音与预处理核查", "", "```json", json.dumps(audit, ensure_ascii=False, indent=2), "```"]
    (out / "summary.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    (out / "all_results.json").write_text(json.dumps({"rows": rows, "audit": audit}, ensure_ascii=False, indent=2), encoding="utf-8")
    print("\n".join(lines), flush=True)
    return 0


def main() -> int:
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    p1 = sub.add_parser("run")
    p1.add_argument("--variant", required=True)
    p1.add_argument("--restore", required=True)
    p1.add_argument("--out", required=True)
    p2 = sub.add_parser("collect")
    p2.add_argument("--art", required=True)
    p2.add_argument("--out", required=True)
    a = ap.parse_args()
    return cmd_run(a) if a.cmd == "run" else cmd_collect(a)


if __name__ == "__main__":
    raise SystemExit(main())
