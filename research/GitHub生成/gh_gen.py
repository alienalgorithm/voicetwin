"""在 GitHub 的机器上用老师训练好的声音生成讲课音频（老师 2026-12-11：自己电脑上什么都不装，只在 GitHub 上生成；
训练好的模型可以公开放，不用加密；主打中文，不需要补录英文）。

两个工作流（都由本脚本的 workflow 子命令生成，不要手改）：
  .github/workflows/voice-publish.yml  训练实测（train-real.yml）做完以后跑一次：
                                       prepare（下载 models-warm、按中文第一或综合排名选好模型、先做轻度美化校准和临时声音包、
                                       列出「一模一样」完整校准的全部任务）→ calib1 / calib-plan2 / calib2（最多 20 台并行，
                                       在真实训练好的模型上做完验证集多版本测速、排序权重校准和 24 条参考录音试听）
                                       → publish（合并核对全部校准结果，不启动合成引擎，写入完整 calibrated identical 块、
                                       打成最终声音包并还原自检、发布成 Release voice-model-<n>、更新 声音模型/当前模型.json）。
                                       触发：把 train-real 那一次运行的编号写进 声音模型/发布.txt 并提交（可另写 候选：中文第一 或 跳过校准）。
  .github/workflows/narrate.yml        把讲稿放进 讲稿/（txt / md / docx / srt）并提交：
                                       plan（用程序自己的讲稿解析切句、分给几台机器）→ synth1（几台同时生成，各自做分到的句子，
                                       结果就是程序自己的逐句缓存 cache/segments）→ plan2 + synth2（第一轮时间不够没做完的句子再分一次）
                                       → assemble（把各台的缓存合在一起，调用和网页、命令行一样的 run_narrate：每句都是生成好的，
                                       只做整篇再挑一遍、停顿、绝对静音、音量、未去杂音 / 去杂音 / 轻度美化版本、字幕和报告）
                                       → 发布成 Release，再把中文的结果小结提交到 生成结果/。

为什么分句以后合起来和一台机器从头做的结果一样：每句的缓存键（engine.py 的 _plan_identical：模型文件、文字、参考录音库的指纹、
怎么找的设置、每句至少 / 最多试几个、语速、种子……）只和「声音包 + 设置 + 这一句在整篇里的位置」有关；每台机器都还原同一个
声音包（同样的绝对路径、文件修改时间精确到纳秒）、用同样的设置、解析同一份讲稿（整篇，不是只解析自己的几句），所以算出来的键
一模一样；种子也只和句子编号有关（search.py：base_seed + 第几句 × 7919）。合的时候还逐句核对各台机器记下的键和这台算出来的
键一样（不一样就停下说清楚，不会悄悄重新生成）。

子命令：publish-request / fetch-run / rank-zh / calib-plan / calib-run / calib-leftover / publish-finalize / publish / release-pack
（发布声音包与并行校准）；plan / synth / leftover / assemble / release（生成讲课音频）；restore / check（还原声音包、检查）；workflow（打印工作流）。
本机检查（不用真的 GPT-SoVITS）见 tests/test_gh_gen.py。
"""

from __future__ import annotations

import argparse
import hashlib
import importlib.util
import io
import json
import os
import re
import shutil
import statistics
import subprocess
import sys
import tarfile
import threading
import time
import traceback
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

VOICE = "老师"
SCRIPTS_DIR = "讲稿"
RESULTS_DIR = "生成结果"
MODEL_DIR = "声音模型"
PUBLISH_FILE = f"{MODEL_DIR}/发布.txt"
CURRENT_FILE = f"{MODEL_DIR}/当前模型.json"
SETTINGS_FILE = HERE / "设置.yaml"
#: 讲稿/ 里这些文件不是讲稿（说明文字）
IGNORED_SCRIPTS = ("说明.md", "README.md", "readme.md")

# 声音包
PACK_JSON = "voice-pack.json"
PART_PREFIX = "voice.tar."
PART_BYTES = 1_900_000_000          # GitHub 的 Release 每个文件最大 2 GiB
TAG_PREFIX = "voice-model-"
PACK_FORMAT = 1
#: 声音文件夹里生成用不到、不放进声音包的（相对于 workspace/<声音>/）：逐句缓存、临时文件、挑模型的缓存、输出、日志、
#: 导出给训练用的列表、引擎的工作文件夹（tts_infer.yaml 每次启动时重写）
WS_EXCLUDE_DIRS = ("cache/segments", "cache/tmp", "cache/select", "cache/select_deep", "outputs", "logs", "exports", "models")
WS_EXCLUDE_SUFFIX = (".bad", ".part")
WS_EXCLUDE_PREFIX = ("transcripts_备份_",)

# GitHub 上的位置（和训练实测 train_exp.py 一样，生成时每台机器都一样：缓存键里有模型文件的绝对路径）
GH_WORK = "/mnt/w/vt"
GH_SV = "/mnt/w/sv"

DEFAULT_SETTINGS = {"max_candidates": 12, "min_candidates": 6, "max_jobs": 20, "synth_budget_min": 300, "beautify": True}
SETTING_NAMES = {"每句最多试几个版本": "max_candidates", "每句至少试几个版本": "min_candidates",
                 "最多同时用几台机器": "max_jobs", "每台机器最多用多少分钟": "synth_budget_min"}
BOOL_SETTING_NAMES = {"同时生成轻度美化版本": "beautify"}
ZH_ALIASES = ("中文第一", "中文", "auto-zh", "zh", "zh-first")
#: 程序「一模一样」按显卡分的几档（GitHub 的机器没有显卡，是 none；几档都写上，免得哪天认成别的档）
TIERS = ("high", "mid", "low", "none")


def log(msg: str) -> None:
    print(time.strftime("%H:%M:%S"), msg, flush=True)


def gh_output(key: str, value: str) -> None:
    path = os.environ.get("GITHUB_OUTPUT")
    if path:
        with open(path, "a", encoding="utf-8") as f:
            f.write(f"{key}={value}\n")
    log(f"输出 {key}={value}")


def read_json(path: Path, default: Any = None) -> Any:
    try:
        return json.loads(Path(path).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return default


def write_json(path: Path, data: Any) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(json.dumps(data, ensure_ascii=False, indent=1, default=str), encoding="utf-8")
    os.replace(tmp, path)


def file_sha256(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


_TE = None


def train_exp() -> Any:
    """训练实测的脚本（只读着用：打包格式、核对、还原、候选的写法；不改它——改了会让 2 天的训练从头开始）。"""
    global _TE
    if _TE is None:
        spec = importlib.util.spec_from_file_location("train_exp_for_gh", ROOT / "research" / "训练实测" / "train_exp.py")
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        _TE = mod
    return _TE


# ============================================================================ 设置
def _parse_bool(v: Any) -> Optional[bool]:
    if isinstance(v, bool):
        return v
    if isinstance(v, (int, float)) and v in (0, 1):
        return bool(v)
    if isinstance(v, str):
        s = v.strip().lower()
        if s in ("true", "yes", "on", "1", "开", "是", "开启"):
            return True
        if s in ("false", "no", "off", "0", "关", "否", "关闭"):
            return False
    return None


def load_settings(path: Optional[Path] = None) -> Dict[str, Any]:
    """research/GitHub生成/设置.yaml（中文的名字）→ 内部的设置。没写、写错的用默认值。"""
    import yaml

    out = dict(DEFAULT_SETTINGS)
    p = Path(path) if path else SETTINGS_FILE
    try:
        data = yaml.safe_load(p.read_text(encoding="utf-8")) or {}
    except (OSError, ValueError, yaml.YAMLError):
        data = {}
    for zh, key in SETTING_NAMES.items():
        try:
            v = int(data.get(zh)) if data.get(zh) is not None else None
        except (TypeError, ValueError):
            v = None
        if v is not None and v > 0:
            out[key] = v
    for zh, key in BOOL_SETTING_NAMES.items():
        if zh in data:
            b = _parse_bool(data.get(zh))
            if b is not None:
                out[key] = b
    out["max_jobs"] = min(int(out["max_jobs"]), 20)       # 免费账号最多同时 20 台
    out["synth_budget_min"] = min(int(out["synth_budget_min"]), 330)
    out["min_candidates"] = min(int(out["min_candidates"]), int(out["max_candidates"]))
    return out


def job_cfg(ws: Path, gsv: Optional[Path], sv: Path, pack: Dict[str, Any], settings: Dict[str, Any],
            port: int = 9880) -> Any:
    """生成用的设置：和训练实测一样的整合包设置 + 选定的 cfg_rate + 「一模一样」每句至少 / 最多试几个（GitHub 的机器
    没有显卡，按设置.yaml）+ 可选的轻度美化版本 C。每台机器都用这同一份（缓存键里有搜索设置）。"""
    from voicetwin.config import deep_merge, load_config

    cfg_rate = pack.get("cfg_rate")
    gcfg = {"root": str(gsv) if gsv else "", "python": sys.executable, "port": int(port), "is_half": False,
            "startup_timeout": 900, "version": str(pack.get("version") or "v5dev"),
            "infer": {"cfg_rate": "auto" if cfg_rate is None else float(cfg_rate)}}
    over = {"workspace": str(ws), "backend": "gptsovits",
            "prepare": {"asr": {"engine": "none"}, "proofcheck": "off"},
            "similarity": {"model_dir": str(sv)},
            "backends": {"gptsovits": gcfg},
            "synth": {"quality": "identical",
                      "beautify": {"enabled": bool(settings.get("beautify", True))},
                      "tiers": {"identical": {
                          "max_candidates": {t: int(settings["max_candidates"]) for t in TIERS},
                          "min_candidates": {t: int(settings["min_candidates"]) for t in TIERS}}}}}
    extra = pack.get("extra_config") or {}
    if extra:
        over = deep_merge(over, extra)
    return load_config(overrides=over, user_config=False)


def open_voice(cfg: Any) -> Tuple[Any, Any]:
    from voicetwin import workflows as wf
    from voicetwin.backends.base import get_backend

    project = wf.open_project(cfg, VOICE, must_exist=True)
    return project, get_backend("gptsovits", cfg, project)


def release_logs() -> None:
    """关掉写进声音文件夹 logs/ 的日志文件（Windows 上开着的文件所在的文件夹挪不走、删不掉）。下次打开声音时会重新打开。"""
    import logging

    from voicetwin.utils import log as vlog

    logger = logging.getLogger("voicetwin")
    for h in list(logger.handlers):
        if getattr(h, "_voicetwin_logs_dir", None) is not None:
            logger.removeHandler(h)
            try:
                h.close()
            except Exception:  # noqa: BLE001
                pass
    if hasattr(vlog._tls, "logs_dir"):
        del vlog._tls.logs_dir


def split_jobs(costs: Sequence[float], max_jobs: int) -> List[int]:
    """几份讲稿一起分机器：每份至少 1 台，其余按长短（最大余数法）分，总数不超过 max_jobs（份数比机器还多时每份 1 台）。"""
    n = len(costs)
    if n == 0:
        return []
    if n >= max_jobs:
        return [1] * n
    total = float(sum(costs)) or 1.0
    want = [float(c) / total * max_jobs for c in costs]
    alloc = [1] * n
    for _ in range(max_jobs - n):
        k = max(range(n), key=lambda i: (want[i] - alloc[i], -i))
        alloc[k] += 1
    return alloc


# ============================================================================ 声音包：打包 / 核对 / 还原
class _SplitWriter(io.RawIOBase):
    """一直往后写，满了 limit 字节换下一个文件（voice.tar.000、001……）。"""

    def __init__(self, folder: Path, prefix: str, limit: int):
        super().__init__()
        self.folder, self.prefix, self.limit = Path(folder), prefix, int(limit)
        self.parts: List[Path] = []
        self._fh: Optional[Any] = None
        self._left = 0

    def writable(self) -> bool:
        return True

    def _roll(self) -> None:
        if self._fh is not None:
            self._fh.close()
        p = self.folder / f"{self.prefix}{len(self.parts):03d}"
        self.parts.append(p)
        self._fh = open(p, "wb")
        self._left = self.limit

    def write(self, b: Any) -> int:
        data = memoryview(b).cast("B")
        n = len(data)
        pos = 0
        while pos < n:
            if self._fh is None or self._left <= 0:
                self._roll()
            k = min(self._left, n - pos)
            self._fh.write(data[pos:pos + k])
            self._left -= k
            pos += k
        return n

    def close(self) -> None:
        if self._fh is not None:
            self._fh.close()
            self._fh = None
        super().close()


class _ConcatReader(io.RawIOBase):
    """把几个文件按顺序接起来读（还原时 tar 一份接一份地读，不用先拼成一个大文件）。"""

    def __init__(self, paths: Sequence[Path]):
        super().__init__()
        self.paths = list(paths)
        self._i = 0
        self._fh: Optional[Any] = None

    def readable(self) -> bool:
        return True

    def readinto(self, b: Any) -> int:
        while self._i < len(self.paths):
            if self._fh is None:
                self._fh = open(self.paths[self._i], "rb")
            n = self._fh.readinto(b)
            if n:
                return n
            self._fh.close()
            self._fh = None
            self._i += 1
        return 0

    def close(self) -> None:
        if self._fh is not None:
            self._fh.close()
            self._fh = None
        super().close()


def _excluded(rel: str) -> bool:
    if any(rel == d or rel.startswith(d + "/") for d in WS_EXCLUDE_DIRS):
        return True
    name = rel.rsplit("/", 1)[-1]
    return name.endswith(WS_EXCLUDE_SUFFIX) or name.startswith(WS_EXCLUDE_PREFIX) or ".tmp" in name


def pack_entries(ws_voice: Path, gsv: Optional[Path], model_files: Sequence[Path], sv: Optional[Path]) -> List[Tuple[str, Path]]:
    """声音包里放什么：[(包里的名字, 文件)]。名字的第一段说明还原到哪里：ws/（声音文件夹）、gsv/（整合包里的模型文件）、
    sv/（声纹模型）。

    声音文件夹几乎整个放进去：生成时程序会核对好几样东西的指纹，指纹对不上就会重新整理 / 重新量，而且是在每台机器上各做一遍：
    - 说话习惯（twin_profile.json）的指纹里有 raw/ 下每个原始录音的「大小 + 修改时间」（twin_profile.twin_signature）；
    - 参考录音库（refs_bank.json）的指纹里有每个能当参考的片段（clips/）的「大小 + 修改时间」（references.eligible_signature），
      库里的参考录音第一次用到时才从片段里截出来（references.bank_wav）；
    - 声纹校准（speaker_calibration.json）、平均声纹按片段 id 记。
    所以 raw/、clips/ 要原样带上（修改时间还原到纳秒）。只去掉生成用不到的（WS_EXCLUDE_DIRS 等）。"""
    out: List[Tuple[str, Path]] = []
    ws_voice = Path(ws_voice)
    for dp, dn, fn in os.walk(ws_voice):
        dn.sort()
        for f in sorted(fn):
            p = Path(dp) / f
            rel = p.relative_to(ws_voice).as_posix()
            if not _excluded(rel):
                out.append((f"ws/{rel}", p))
    for m in model_files:
        m = Path(m)
        if gsv is None:
            raise SystemExit("不知道整合包在哪里，模型文件放不进声音包")
        out.append((f"gsv/{m.resolve().relative_to(Path(gsv).resolve()).as_posix()}", m))
    if sv is not None and Path(sv).is_dir():
        for dp, dn, fn in os.walk(sv):
            dn.sort()
            for f in sorted(fn):
                p = Path(dp) / f
                out.append((f"sv/{p.relative_to(sv).as_posix()}", p))
    return out


def build_pack(entries: Sequence[Tuple[str, Path]], out: Path, meta: Dict[str, Any], part_bytes: int = PART_BYTES) -> Dict[str, Any]:
    """tar（PAX）切成不超过 part_bytes 的几份 voice.tar.NNN，另外写 voice-pack.json：每个文件的修改时间（纳秒）和大小、
    每一份的名字、字节数、sha256（下载以后先核对，11-25 train-4 那种下载不全的情况能查出来）、选定的模型和设置。"""
    t0 = time.time()
    out = Path(out)
    if out.exists():
        shutil.rmtree(out)
    out.mkdir(parents=True)
    files: Dict[str, List[int]] = {}
    w = _SplitWriter(out, PART_PREFIX, part_bytes)
    with tarfile.open(fileobj=w, mode="w|", format=tarfile.PAX_FORMAT) as tf:
        for name, p in entries:
            st = p.stat()
            files[name] = [st.st_mtime_ns, st.st_size]
            ti = tarfile.TarInfo(name)
            ti.size = st.st_size
            ti.mtime = st.st_mtime
            ti.mode = 0o644
            with open(p, "rb") as fh:
                tf.addfile(ti, fh)
    w.close()
    parts = [{"name": p.name, "bytes": p.stat().st_size, "sha256": file_sha256(p)} for p in w.parts]
    manifest = dict(meta, format=PACK_FORMAT, made=time.strftime("%Y-%m-%d %H:%M:%S"), files=files, parts=parts,
                    bytes=sum(x["bytes"] for x in parts))
    write_json(out / PACK_JSON, manifest)
    (out / "SHA256SUMS.txt").write_text("".join(f"{x['sha256']}  {x['name']}\n" for x in parts), encoding="utf-8")
    log(f"声音包：{len(files)} 个文件，{manifest['bytes'] / 1e9:.2f} GB，{len(parts)} 份，{time.time() - t0:.0f} 秒")
    return manifest


def check_parts(folder: Path, check_sha: bool = True) -> Tuple[Dict[str, Any], List[Path], List[str]]:
    """下载下来的声音包全不全：(voice-pack.json, 按顺序的每一份, 问题)。问题是空的才能还原。"""
    folder = Path(folder)
    man_path = next(iter(sorted(folder.rglob(PACK_JSON))), None)
    man = read_json(man_path, None) if man_path else None
    if not isinstance(man, dict) or not man.get("parts"):
        return {}, [], [f"{folder} 里没有 {PACK_JSON}（声音包的清单）"]
    found = {p.name: p for p in folder.rglob(PART_PREFIX + "*")}
    parts, problems = [], []
    for w in man["parts"]:
        p = found.get(w["name"])
        if p is None:
            problems.append(f"少了 {w['name']}（一共 {len(man['parts'])} 份）")
            continue
        parts.append(p)
        if p.stat().st_size != int(w["bytes"]):
            problems.append(f"{w['name']}：{p.stat().st_size} 字节，清单上是 {w['bytes']} 字节")
        elif check_sha and file_sha256(p) != w["sha256"]:
            problems.append(f"{w['name']}：sha256 和清单上的不一样")
    extra = sorted(set(found) - {w["name"] for w in man["parts"]})
    if extra:
        problems.append(f"多出来的：{'、'.join(extra)}")
    return man, parts, problems


def restore_pack(folder: Path, roots: Dict[str, Path]) -> Dict[str, Any]:
    """还原声音包：先核对每一份，再一份接一份地解开（每个文件放到 roots[第一段名字] 下面），修改时间按纳秒改回去，核对大小。
    roots：{"ws": workspace/<声音>, "gsv": 整合包, "sv": 声纹模型文件夹}。"""
    t0 = time.time()
    man, parts, problems = check_parts(folder)
    if problems:
        raise SystemExit("声音包下载得不全，不能还原：\n" + "\n".join(problems))
    roots = {k: Path(v) for k, v in roots.items() if v}
    reader = io.BufferedReader(_ConcatReader(parts), buffer_size=1 << 20)
    n = 0
    with tarfile.open(fileobj=reader, mode="r|") as tf:
        for m in tf:
            role, _, rel = m.name.partition("/")
            if role not in roots:
                raise SystemExit(f"声音包里的 {m.name} 不知道放到哪里（没有给 {role} 的位置）")
            if not rel or rel.startswith("/") or any(x in ("..", "") for x in rel.split("/")) or ":" in rel.split("/")[0]:
                raise SystemExit(f"声音包里有不对的文件名：{m.name}")
            dst = roots[role].joinpath(*rel.split("/"))
            if m.isdir():
                dst.mkdir(parents=True, exist_ok=True)
                continue
            if not m.isfile():
                continue
            dst.parent.mkdir(parents=True, exist_ok=True)
            src = tf.extractfile(m)
            tmp = dst.with_name(dst.name + ".part")
            with open(tmp, "wb") as fo:
                shutil.copyfileobj(src, fo, 1 << 20)
            os.replace(tmp, dst)
            n += 1
    reader.close()
    bad = []
    for name, (ns, size) in (man.get("files") or {}).items():
        role, _, rel = name.partition("/")
        p = roots[role].joinpath(*rel.split("/"))
        try:
            if p.stat().st_size != size:
                bad.append(f"{name}：大小 {p.stat().st_size} ≠ {size}")
            os.utime(p, ns=(ns, ns))
        except OSError as exc:
            bad.append(f"{name}：{exc}")
    if bad:
        raise SystemExit("还原出来的文件不对：\n" + "\n".join(bad[:20]))
    log(f"还原声音包：{n} 个文件（{man.get('made')} 打包），{time.time() - t0:.0f} 秒")
    return man


# ============================================================================ 检查：还原以后能不能直接生成
def check_ready(cfg: Any, project: Any, backend: Any, judge: Any = None) -> List[str]:
    """还原的声音包能不能直接用来生成，不会在每台机器上各自重新整理 / 重新量 / 重新校准（那样又慢、各台的缓存键又会不一样）。
    只读、不改任何文件。返回问题（中文），空的就是可以。"""
    from voicetwin.data.references import eligible_signature, load_reference_bank
    from voicetwin.style.twin_profile import _kept, load_twin_profile, twin_signature
    from voicetwin.synth import select as SEL

    problems: List[str] = []
    missing = backend.missing_model_files()
    sel = backend.selected_checkpoint()
    if not sel:
        problems.append("models.json 里没有选定的模型")
    if missing:
        problems.append(f"找不到选定的模型文件：{'、'.join(missing)}")
    if sel and SEL.identical_stale(project, backend):
        problems.append("models.json 里「一模一样」的设置和选定的模型对不上（生成前会用没参加训练的录音重新做一次小校准，"
                        "在处理器上要十几个小时）")
    records = project.load_manifest()
    kept = sorted(_kept(records), key=lambda r: str(r["id"]))
    prof = load_twin_profile(project)
    if not prof or prof.get("signature") != twin_signature(project, kept):
        problems.append("说话习惯（twin_profile.json）和素材的指纹对不上（会重新量一遍：要用原始录音和全部片段）")
    bank = load_reference_bank(project)
    if bank is None:
        problems.append("没有参考录音库（refs_bank.json）")
    elif bank.get("eligible_sig") != eligible_signature(project, records):
        problems.append("参考录音库和片段的指纹对不上（会重新整理参考录音库）")
    elif judge is not None and getattr(judge, "available", False):
        models = sorted(judge.models)
        try:
            jsig = str(judge.signature())
        except Exception:  # noqa: BLE001
            jsig = ""
        if sorted(bank.get("judge_models") or []) != models or str(bank.get("judge_sig") or "") != jsig:
            problems.append("参考录音库是用别的声纹模型整理的（会重新整理参考录音库）")
    return problems


def make_narrator(cls: Any, cfg: Any, project: Any, backend: Any, progress: Any = None) -> Any:
    """和 workflows.run_narrate 一模一样的参数建 Narrator（网页「生成」、命令行 narrate 都走 run_narrate）。"""
    return cls(cfg, project, backend, quality=None, candidates=None, speed=None, reference="", asr_check=None,
               progress=progress, variants=None, beautify=None)


def prepare_plans(narrator: Any, segments: List[Any]) -> List[Any]:
    """和 Narrator.synthesize_all 开头一模一样的准备（段落开头是哪几句、「一模一样」的准备、参考录音库），再算每句的计划
    （缓存键、留下的版本放在哪）。tests/test_gh_gen.py 核对它算出来的键和真的生成时 synthesize_all 用的一样。"""
    narrator._redo_set = set()
    narrator._para_first = {s.index for k, s in enumerate(segments) if k == 0 or segments[k - 1].paragraph != s.paragraph}
    narrator._prepare_identical()
    narrator._identical = narrator._load_identical(report=True, quiet=True)
    configure = getattr(narrator._scorer, "configure", None)
    if callable(configure):
        configure(twin=narrator._identical.get("twin"), rank_weights=narrator._identical.get("weights"))
    return [narrator._plan(s) for s in segments]


def sentence_status(narrator: Any, plans: List[Any]) -> List[str]:
    """每句现在的情况：ready（生成好了）、rerank（只要从留下的版本里重新挑，只用处理器）、unchecked（生成好了，但当时没做成
    识别校验：识别校验能用时程序会重新生成这一句）、missing（还没生成）。"""
    out = []
    for p in plans:
        if p.cached:
            meta = read_json(p.meta_path, {}) or {}
            out.append("unchecked" if meta.get("asr_checked") is False else "ready")
        elif narrator._has_stored(p):
            out.append("rerank")
        else:
            out.append("missing")
    return out


def plan_files(cache_dir: Path, plan: Any) -> List[Path]:
    """一句话在程序缓存里的全部文件（都在 cache/segments 下面）：这句的声音和记录、去杂音版本、留下来的几个版本（.cands）。"""
    from voicetwin.synth.search import store_dir

    out = [p for p in (plan.wav_path, plan.meta_path) if p.exists()]
    out += sorted(plan.wav_path.parent.glob(plan.wav_path.stem + ".dn*.wav"))
    if plan.pool_key:
        d = store_dir(cache_dir, plan.pool_key)
        if d.is_dir():
            out += sorted(f for f in d.rglob("*") if f.is_file())
    return out


def copy_cache_tree(src_segments: Path, dst_segments: Path, overwrite: bool = False) -> int:
    """把一份逐句缓存（segments/…）合进另一份。返回复制了几个文件。"""
    n = 0
    src_segments = Path(src_segments)
    if not src_segments.is_dir():
        return 0
    for p in src_segments.rglob("*"):
        if not p.is_file() or p.name.endswith((".tmp", ".part")):
            continue
        dst = Path(dst_segments) / p.relative_to(src_segments)
        if dst.exists() and not overwrite:
            continue
        dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(p, dst)
        n += 1
    return n


# ============================================================================ 讲稿：切句、分给几台机器
def script_cost(text: str) -> float:
    """一句话大概要多久（只用来分配，越长越久）：音节数 + 5。"""
    from voicetwin.utils.textutil import syllable_count

    return float(syllable_count(text)) + 5.0


def assign_shards(texts: Sequence[str], n_jobs: int) -> List[List[int]]:
    """句子分给几台机器：一样的句子放在同一台（缓存键一样，第二次直接用第一次的，不重复生成）；按长短从长到短，每次给
    现在最空的那台（总的长短尽量平均）。每台里按句子顺序排。"""
    groups: Dict[str, List[int]] = {}
    for i, t in enumerate(texts):
        groups.setdefault(t, []).append(i)
    n = max(1, min(int(n_jobs), len(groups)))
    load = [0.0] * n
    shards: List[List[int]] = [[] for _ in range(n)]
    for t, idx in sorted(groups.items(), key=lambda kv: (-script_cost(kv[0]), kv[1][0])):
        k = min(range(n), key=lambda j: (load[j], j))
        shards[k] += idx
        load[k] += script_cost(t)
    return [sorted(s) for s in shards if s]


def changed_scripts(before: str = "", after: str = "", explicit: str = "") -> List[str]:
    """这次要生成哪些讲稿（相对于仓库根目录）：手动运行时写的文件名；推送时这次新加 / 改过的 讲稿/ 里的文件
    （git 里的中文文件名要 core.quotepath=false，不然是 \\350\\256\\262 这样的转义）；第一次推送这个分支时是全部。"""
    from voicetwin.synth.script import SCRIPT_EXTS

    base = ROOT / SCRIPTS_DIR
    names: List[str] = []
    if explicit.strip():
        for x in re.split(r"[,，\n]+", explicit):
            x = x.strip()
            if x:
                names.append(x if x.startswith(SCRIPTS_DIR + "/") else f"{SCRIPTS_DIR}/{x}")
    elif before and after and set(before) != {"0"}:
        out = subprocess.run(["git", "-c", "core.quotepath=false", "diff", "--name-only", "-z", "--diff-filter=AMR",
                              before, after, "--", SCRIPTS_DIR], cwd=str(ROOT), capture_output=True)
        if out.returncode == 0:
            names = [x for x in out.stdout.decode("utf-8", "replace").split("\0") if x]
        else:
            log(f"git diff 没成功（{out.stderr.decode('utf-8', 'replace')[:300]}），按 讲稿/ 里的全部文件")
            names = [p.relative_to(ROOT).as_posix() for p in sorted(base.rglob("*")) if p.is_file()]
    else:
        names = [p.relative_to(ROOT).as_posix() for p in sorted(base.rglob("*")) if p.is_file()] if base.is_dir() else []
    keep = []
    for n in dict.fromkeys(names):
        p = ROOT / n
        if p.is_file() and p.suffix.lower() in SCRIPT_EXTS and p.name not in IGNORED_SCRIPTS:
            keep.append(n)
    return keep


def parse_with_pack(pack: Dict[str, Any], settings: Dict[str, Any], script: Path, tmp: Path) -> List[Any]:
    """用程序自己的讲稿解析切句（和生成时 Narrator._segments 一样：同一个读音词典 lexicon.txt、同样的设置）。
    这一步只要声音包的清单（里面有读音词典），不用下载整个声音包。"""
    from voicetwin.project import Project
    from voicetwin.synth.engine import parse_for_narration

    cfg = job_cfg(tmp / "workspace", None, tmp / "sv", pack, settings)
    project = Project(cfg, VOICE)
    project.root.mkdir(parents=True, exist_ok=True)
    project.lexicon_path.write_text(str(pack.get("lexicon") or ""), encoding="utf-8")
    return parse_for_narration(dict(cfg.get("synth", {}) or {}), project, script)


# ============================================================================ GitHub 的命令行工具
def _gh(args: List[str], check: bool = True) -> subprocess.CompletedProcess:
    log("gh " + " ".join(args))
    r = subprocess.run(["gh", *args], capture_output=True, text=True)
    if r.stdout.strip():
        print(r.stdout[-3000:], flush=True)
    if r.returncode != 0 and r.stderr.strip():
        print(r.stderr[-3000:], flush=True)
    if check and r.returncode != 0:
        raise SystemExit(f"gh 出错了（退出码 {r.returncode}）：{' '.join(args)}")
    return r


def _repo() -> str:
    return os.environ.get("GITHUB_REPOSITORY", "alienalgorithm/voicetwin")


def fetch_voice_pack(tag: str, dest: Path, tries: int = 4) -> Dict[str, Any]:
    """从 Release 下载声音包并核对每一份的字节数和 sha256；不全就重新下载（大文件下载得不全却不报错的事出过）。"""
    dest = Path(dest)
    for i in range(tries):
        if dest.exists():
            shutil.rmtree(dest)
        dest.mkdir(parents=True)
        r = _gh(["release", "download", tag, "-R", _repo(), "-D", str(dest), "-p", f"{PART_PREFIX}*", "-p", PACK_JSON],
                check=False)
        if r.returncode == 0:
            man, _parts, problems = check_parts(dest)
            if not problems:
                return man
            log("声音包下载得不全：" + "；".join(problems))
        time.sleep(20 * (i + 1))
    raise SystemExit(f"声音包 {tag} 下载了 {tries} 次还是不全（可以在 GitHub 上「重新运行」）")


def current_tag() -> str:
    cur = read_json(ROOT / CURRENT_FILE, {}) or {}
    tag = str(cur.get("tag") or "")
    if not tag:
        raise SystemExit(f"还没有发布声音模型（没有 {CURRENT_FILE}）：训练实测做完以后，先把那一次运行的编号写进 "
                         f"{PUBLISH_FILE} 并提交（见 research/GitHub生成/说明.md）")
    return tag


def fetch_pack_json(tag: str, dest: Path) -> Dict[str, Any]:
    dest = Path(dest)
    dest.mkdir(parents=True, exist_ok=True)
    for i in range(4):
        r = _gh(["release", "download", tag, "-R", _repo(), "-D", str(dest), "-p", PACK_JSON, "--clobber"], check=False)
        man = read_json(dest / PACK_JSON, None)
        if r.returncode == 0 and isinstance(man, dict) and man.get("parts"):
            return man
        time.sleep(15 * (i + 1))
    raise SystemExit(f"下载不了声音包 {tag} 的清单 {PACK_JSON}")


def fetch_run_pack(name: str, dest: Path, tries: int = 4) -> Dict[str, Any]:
    """核对这次运行里下载下来的声音包（base-pack）每一份的字节数和 sha256；不全就用 gh 重新下载。"""
    dest = Path(dest)
    man, _parts, problems = check_parts(dest)
    if not problems:
        return man
    run = os.environ.get("GITHUB_RUN_ID")
    if not run:
        raise SystemExit("声音包不全（没有 GITHUB_RUN_ID 没法补下）：\n" + "\n".join(problems))
    for i in range(tries):
        log(f"{name} 下载得不全（{problems[0]}），第 {i + 1} 次用 gh 重新下载")
        shutil.rmtree(dest, ignore_errors=True)
        dest.mkdir(parents=True)
        r = _gh(["run", "download", run, "-R", _repo(), "-n", name, "-D", str(dest)], check=False)
        if r.returncode == 0:
            man, _parts, problems = check_parts(dest)
            if not problems:
                return man
        time.sleep(20 * (i + 1))
    raise SystemExit(f"{name} 重新下载了 {tries} 次还是不全：\n" + "\n".join(problems))


def gh_layout() -> Dict[str, Path]:
    import glob

    gsv = os.environ.get("GSV") or next(iter(sorted(glob.glob("/mnt/w/g/GPT-SoVITS-*"))), "")
    return {"work": Path(GH_WORK), "gsv": Path(gsv) if gsv else None, "sv": Path(GH_SV)}


def layout_roots(layout: Dict[str, Any]) -> Dict[str, Path]:
    return {"ws": Path(layout["work"]) / "workspace" / VOICE, "gsv": layout["gsv"], "sv": Path(layout["sv"])}


# ============================================================================ 发布声音包与中文优先排名
def _cand_from_row(row: Dict[str, Any]) -> Any:
    te = train_exp()
    cid = str(row.get("候选") or "")
    base = str(row.get("音色LoRA轮数")) == "底模"
    cfg = row.get("cfg_rate")
    spec = ("base" if base else f"s{int(row['音色LoRA轮数'])}") + f"-g{int(row['语气GPT轮数'])}"
    if cfg not in (None, "auto"):
        spec += f"@{float(cfg):g}"
    c = te.Cand(spec)
    if cid and c.id != cid:
        raise SystemExit(f"候选 {cid} 换算出来是 {c.id}，对不上")
    return c


def _is_zh_alias(text: str) -> bool:
    return text.strip().lower() in ZH_ALIASES


def rank_zh(results: Dict[str, Any], cand_dir: Optional[Path] = None,
            groups: Sequence[str] = ("zh",)) -> Dict[str, Any]:
    """按中文句子给训练实测的所有合格候选排名（老师 12-11：以后主打中文，不管英文）。

    有 逐个候选/<cid>.json 时，严格取所有候选共同的中文验证句（group 在 groups 里；若纯中文 0 句则退到 zh+mixed），
    按时长加权算中文「像你本人 %」、中文错字率（沿用 select.py 的 CER_GATE = 1% 配对重抽样把关）、中文声纹相似度、
    音调走向和综合分 S；没有逐句明细时退回到 结果.json 的 分组像你本人%.zh。"""
    import math
    from voicetwin.synth import select as SEL

    rows = [r for r in (results.get("rows") or []) if r.get("状态") in (None, "ok")]
    row_by_id = {str(r.get("候选")): r for r in rows if r.get("候选")}
    detail: Dict[str, Dict[str, Any]] = {}
    if cand_dir is not None and Path(cand_dir).is_dir():
        for cid in row_by_id:
            d = read_json(Path(cand_dir) / f"{cid}.json", None)
            if isinstance(d, dict) and d.get("status") == "ok" and isinstance((d.get("result") or {}).get("per_item"), dict):
                detail[cid] = d["result"]["per_item"]
    if detail:
        used_groups = tuple(groups)
        common_all = set.intersection(*(set(pi.keys()) for pi in detail.values()))
        keys = sorted(k for k in common_all if next(iter(detail.values()))[k].get("group") in used_groups)
        if not keys and used_groups == ("zh",):
            used_groups = ("zh", "mixed")
            keys = sorted(k for k in common_all if next(iter(detail.values()))[k].get("group") in used_groups)
        if keys:
            stats_list: List[Dict[str, Any]] = []
            for cid, pi in detail.items():
                w_pcts = [(float(pi[k]["pct"]), float(pi[k].get("w") or 1.0)) for k in keys if pi[k].get("pct") is not None]
                pct = (sum(p * w for p, w in w_pcts) / sum(w for _, w in w_pcts)) if w_pcts else None
                ss = [float(pi[k]["S"]) for k in keys if pi[k].get("S") is not None]
                cers = [float(pi[k]["cer"]) for k in keys if pi[k].get("cer") is not None]
                ms = [pi[k].get("m") or {} for k in keys]
                tr = [float(m["to_real"]) for m in ms if isinstance(m.get("to_real"), (int, float))]
                rf = [float(m["r_f0"]) for m in ms if isinstance(m.get("r_f0"), (int, float))]
                dr = [float(m["dur_ratio"]) for m in ms if isinstance(m.get("dur_ratio"), (int, float)) and m["dur_ratio"] > 0]
                stats_list.append({
                    "id": cid, "pct": round(pct, 2) if pct is not None else None,
                    "S": round(statistics.mean(ss), 4) if ss else float(SEL.FAIL_S),
                    "cer": round(statistics.mean(cers), 4) if cers else None,
                    "to_real": round(statistics.mean(tr), 4) if tr else None,
                    "r_f0": round(statistics.mean(rf), 3) if rf else None,
                    "rhythm_dev": round(statistics.mean(abs(math.log(x)) for x in dr), 4) if dr else None,
                    "overall_rank": row_by_id[cid].get("名次"),
                    "overall_pct": row_by_id[cid].get("像你本人%"),
                    "per_item": {k: pi[k] for k in keys},
                })
            gated: Dict[str, str] = {}
            with_cer = [x for x in stats_list if x["cer"] is not None]
            if len(with_cer) > 1:
                best_c = min(with_cer, key=lambda x: (float(x["cer"]), -float(x["S"])))
                for x in with_cer:
                    if x is best_c or float(x["cer"]) - float(best_c["cer"]) <= SEL.CER_GATE:
                        continue
                    ck = [k for k in keys if x["per_item"][k].get("cer") is not None and best_c["per_item"][k].get("cer") is not None]
                    if ck:
                        lo, _ = SEL._paired_ci([float(x["per_item"][k]["cer"]) for k in ck],
                                               [float(best_c["per_item"][k]["cer"]) for k in ck])
                        if lo > 0:
                            gated[x["id"]] = (f"{x['id']} 中文错字率明显高于 {best_c['id']}"
                                              f"（{100 * float(x['cer']):.1f}% 对 {100 * float(best_c['cer']):.1f}%，超出误差范围）")
            has_pct = any(x["pct"] is not None for x in stats_list)
            ordered = sorted(
                stats_list,
                key=lambda x: (x["id"] not in gated, float(x["pct"]) if (has_pct and x["pct"] is not None) else -1e9, float(x["S"])),
                reverse=True,
            )
            tie, ci_p = False, None
            if len(ordered) >= 2:
                a, b = ordered[0], ordered[1]
                if has_pct and all(a["per_item"][k].get("pct") is not None and b["per_item"][k].get("pct") is not None for k in keys):
                    ci_p = SEL._paired_bootstrap([float(a["per_item"][k]["pct"]) for k in keys],
                                                 [float(b["per_item"][k]["pct"]) for k in keys])
                else:
                    ci_p = SEL._paired_bootstrap([float(a["per_item"][k]["S"]) for k in keys],
                                                 [float(b["per_item"][k]["S"]) for k in keys])
                tie = ci_p < SEL.TIE_P
            clean_rows = [{k: v for k, v in x.items() if k != "per_item"} for x in ordered]
            return {"groups": list(used_groups), "n_items": len(keys), "order": [x["id"] for x in ordered],
                    "rows": clean_rows, "gated": gated, "tie": tie, "ci_p": round(ci_p, 4) if ci_p is not None else None,
                    "source": "per_item"}
    # 退回：只看 结果.json 汇总行
    scored = []
    for r in rows:
        gmap = r.get("分组像你本人%") or {}
        zh_pct = gmap.get("zh") if gmap.get("zh") is not None else gmap.get("mixed")
        if zh_pct is None:
            zh_pct = r.get("像你本人%")
        scored.append({"id": str(r["候选"]), "pct": zh_pct, "S": r.get("综合分S"), "cer": r.get("错字率"),
                       "to_real": r.get("to_real"), "r_f0": r.get("r_f0"), "rhythm_dev": r.get("rhythm_dev"),
                       "overall_rank": r.get("名次"), "overall_pct": r.get("像你本人%")})
    scored.sort(key=lambda x: (float(x["pct"]) if x["pct"] is not None else -1e9,
                               float(x["S"]) if x["S"] is not None else -1e9), reverse=True)
    return {"groups": list(groups), "n_items": None, "order": [x["id"] for x in scored], "rows": scored,
            "gated": {}, "tie": None, "ci_p": None, "source": "summary_rows"}


def rank_zh_markdown(results: Dict[str, Any], cand_dir: Optional[Path] = None) -> str:
    """打印纯中文（zh）和中英含中文（zh+mixed）与综合排名的对比表。"""
    rk_zh = rank_zh(results, cand_dir=cand_dir, groups=("zh",))
    rk_zm = rank_zh(results, cand_dir=cand_dir, groups=("zh", "mixed"))
    overall_top = ((results.get("ranking") or {}).get("order") or ["—"])[0]
    zh_top = (rk_zh.get("order") or ["—"])[0]
    zm_top = (rk_zm.get("order") or ["—"])[0]
    L = ["# 中文优先候选对比", "",
         f"- 综合排名第 1：`{overall_top}`",
         f"- 纯中文（`{'+'.join(rk_zh['groups'])}`，{rk_zh['n_items'] or '汇总'} 句）第 1：`{zh_top}`"
         + (f"（相对第 2 名更优概率 {rk_zh['ci_p']:.1%}，{'误差范围内接近' if rk_zh['tie'] else '明显领先'}）"
            if rk_zh.get("ci_p") is not None else ""),
         f"- 中文+中英混合（{rk_zm['n_items'] or '汇总'} 句）第 1：`{zm_top}`", "",
         "## 纯中文排名（前 10）", "",
         "| 中文名次 | 候选 | 综合名次 | 中文像你本人% | 综合像你本人% | 中文错字率 | 声纹相似度 | 音调走向 | 综合分S | 备注 |",
         "|---|---|---|---|---|---|---|---|---|---|"]
    for i, x in enumerate(rk_zh["rows"][:10], 1):
        pct_s = "—" if x["pct"] is None else f"{float(x['pct']):.2f}%"
        ov_s = "—" if x.get("overall_pct") is None else f"{float(x['overall_pct']):.1f}%"
        cer_s = "—" if x.get("cer") is None else f"{100 * float(x['cer']):.1f}%"
        tr_s = "—" if x.get("to_real") is None else f"{float(x['to_real']):.3f}"
        rf_s = "—" if x.get("r_f0") is None else f"{float(x['r_f0']):.2f}"
        s_s = "—" if x.get("S") is None else f"{float(x['S']):.3f}"
        note = rk_zh["gated"].get(x["id"], "")
        L.append(f"| {i} | {x['id']} | {x.get('overall_rank') or '—'} | {pct_s} | {ov_s} | {cer_s} | {tr_s} | {rf_s} | {s_s} | {note} |")
    return "\n".join(L) + "\n"


def pick_candidate(results: Dict[str, Any], override: str = "",
                   cand_dir: Optional[Path] = None) -> Tuple[Any, Optional[Dict[str, Any]]]:
    """挑选要发布的候选：
    - override 是具体候选（例：s8-g20@1.6）：直接用它；
    - override 是「中文第一」/ auto-zh / zh：按 rank_zh 的中文实测第 1 挑；
    - 空：用 结果.json 的综合排名第 1（ranking.order[0]）。"""
    te = train_exp()
    rows = results.get("rows") or []
    if override and _is_zh_alias(override):
        rk = rank_zh(results, cand_dir=cand_dir, groups=("zh",))
        order = rk.get("order") or []
        if not order:
            raise SystemExit("结果.json 里还没有可以按中文排名的候选（训练实测还没做完？）")
        cid = order[0]
        row = next((r for r in rows if r.get("候选") == cid), None)
        if row is None:
            raise SystemExit(f"结果.json 里找不到中文排名第 1 的 {cid}")
        return _cand_from_row(row), row
    if override:
        c = te.Cand(override)
        row = next((r for r in rows if r.get("候选") == c.id), None)
        return c, row
    order = (results.get("ranking") or {}).get("order") or []
    if not order:
        raise SystemExit("结果.json 里还没有排名（训练实测还没做完？）")
    cid = order[0]
    row = next((r for r in rows if r.get("候选") == cid), None)
    if row is None:
        raise SystemExit(f"结果.json 里找不到排名第 1 的 {cid}")
    return _cand_from_row(row), row


def measured_speed(cand_result: Optional[Dict[str, Any]]) -> Tuple[Dict[str, float], Dict[str, Any]]:
    """语速：和程序挑模型时一样的算法（select._DeepSelect.speed：没参加训练的录音，生成的说话时长 / 你本人说这句的时长，
    每种语言至少 8 句才调），用训练实测里这个候选逐句实测的结果。量不出来的语言不写（生成时照旧）。"""
    from voicetwin.synth import select as SEL

    if not isinstance(cand_result, dict) or not cand_result.get("per_item"):
        return {}, {"note": "训练实测里没有这个候选逐句的结果，语速不调"}
    sel = object.__new__(SEL._DeepSelect)
    speed, info = SEL._DeepSelect.speed(sel, cand_result)
    speed = {lang: v for lang, v in speed.items() if lang in (info.get("median") or {})}
    return speed, dict(info, applied=dict(speed))


def apply_selection(project: Any, backend: Any, cand: Any, row: Optional[Dict[str, Any]], cand_result: Optional[Dict[str, Any]],
                    source: Dict[str, Any]) -> Dict[str, Any]:
    """在 models.json 里选定这个模型（和网页上挑完模型一样写 selected），先写一份初始「一模一样」设置（语速用训练实测的结果）。
    如果随后跑并行校准（voice-publish 默认开启），finalize_publish_core 会把它升级成带实测排序权重 + 24 条参考录音试听先验的完整版。"""
    from voicetwin.synth import select as SEL

    te = train_exp()
    ck = te.resolve(None, backend, cand)
    if ck is None:
        raise SystemExit(f"找不到候选 {cand.spec} 的模型文件（音色第 {cand.lora} 轮 / 语气第 {cand.gpt} 轮）")
    want = (row or {}).get("模型文件") or {}
    for kind in ("sovits", "gpt"):
        if want.get(kind) and Path(ck[kind]).name != want[kind]:
            raise SystemExit(f"结果.json 里 {cand.id} 用的是 {want[kind]}，这次下载的训练结果里是 {Path(ck[kind]).name}："
                             "结果.json 和这一次运行可能不是同一次训练")
    sel = {"id": cand.pair, "sovits": str(ck["sovits"]), "gpt": str(ck["gpt"])}
    if cand.base:
        sel.update(base=True, label=ck.get("label"))
    project.update_models(backend.name, {"selected": sel})
    speed, speed_info = measured_speed(cand_result)
    block = {"version": SEL.IDENTICAL_VERSION, "run_stamp": SEL.run_stamp(project, backend),
             "selected_stamp": SEL.selected_stamp(backend, sel), "ckpts": [sel], "ranking": [cand.pair], "ci_p": None,
             "speed": speed, "speed_info": speed_info, "weights": {}, "weights_version": "default",
             "ref_prior": None, "ref_prior_version": "", "evaluated_at": time.strftime("%Y-%m-%d %H:%M"),
             "note_bias": SEL.NOTE_BIAS, "mini": False, "model_ids": [SEL._weights_sig(backend, sel)],
             "v4": {"trained": False},
             "seeds": {"base": SEL.SEED_BASE, "item_step": SEL.ITEM_SEED_STEP, "ref_step": SEL.REF_SEED_STEP},
             "note": "GitHub 上发布声音包时写的初始设置（未跑完整校准时：语速用训练实测结果，排序权重默认，无参考试听先验）",
             "github": dict(source, candidate=cand.spec)}
    project.update_models(backend.name, {"identical": block})
    if SEL.identical_stale(project, backend):
        raise SystemExit("写好以后程序还是认为「一模一样」的设置是旧的（程序的判断改过？），停下")
    return {"selected": sel, "block": block}


def _calibration_summary(project: Any, backend: Any) -> Dict[str, Any]:
    """提炼写进 voice-pack.json / Release 说明 / 当前模型.json 的校准摘要（都是实测值）。"""
    from voicetwin.synth import beautify as BT
    from voicetwin.synth import select as SEL

    block = SEL.identical_block(project, backend)
    cal = block.get("calibration") or {}
    aud = block.get("audition") or {}
    bt = BT.load_calibration(project.root) or {}
    return {
        "calibrated": bool(block.get("calibrated_on_github") or block.get("mini")),
        "speed": block.get("speed") or {},
        "weights_adopted": bool(cal.get("adopted")),
        "weights_version": str(block.get("weights_version") or "default"),
        "weights_gain": cal.get("gain"),
        "audition_refs": int(aud.get("n_refs") or 0),
        "audition_items": int(aud.get("n_items") or 0),
        "ref_prior_version": str(block.get("ref_prior_version") or ""),
        "beautify_s_star": bt.get("s_star"),
    }


def _pack_and_self_check(cfg: Any, project: Any, backend: Any, judge: Any, cand: Any, row: Optional[Dict[str, Any]],
                         out: Path, layout: Dict[str, Any], source: Dict[str, Any],
                         extra_config: Optional[Dict[str, Any]] = None, part_bytes: int = PART_BYTES,
                         self_check: bool = True) -> Dict[str, Any]:
    """检查能直接用 → 打包声音包 → 可选地挪开原目录、还原回来再检查一遍。"""
    from voicetwin.synth import select as SEL

    problems = check_ready(cfg, project, backend, judge)
    if problems:
        raise SystemExit("声音包还不能直接用：\n" + "\n".join(problems))
    sel = backend.selected_checkpoint()
    if not sel:
        raise SystemExit("models.json 里没有选定的模型")
    model_files = [] if cand.base else [Path(sel["sovits"])]
    model_files.append(Path(sel["gpt"]))
    roots = layout_roots(layout)
    entries = pack_entries(roots["ws"], layout.get("gsv"), model_files, roots["sv"])
    block = SEL.identical_block(project, backend)
    cal_sum = _calibration_summary(project, backend)
    meta = {"voice": VOICE, "version": backend.main_version, "selected": sel, "candidate": cand.spec,
            "cfg_rate": cand.cfg, "lexicon": project.lexicon_path.read_text(encoding="utf-8")
            if project.lexicon_path.exists() else "",
            "layout": {k: str(v) if v else "" for k, v in layout.items()}, "extra_config": extra_config or {},
            "speed": block.get("speed"), "calibration": cal_sum, "source": source, "row": row}
    man = build_pack(entries, out, meta, part_bytes=part_bytes)
    if self_check:
        try:
            backend.stop()
        except Exception:  # noqa: BLE001
            pass
        release_logs()
        moved = []
        for key in ("ws", "sv"):
            p = roots[key]
            if p.exists():
                q = p.with_name(p.name + ".发布前")
                shutil.rmtree(q, ignore_errors=True)
                os.replace(p, q)
                moved.append(q)
        for m in model_files:
            m.unlink()
        restore_pack(out, roots)
        project, backend = open_voice(cfg)
        problems = check_ready(cfg, project, backend, judge)
        if problems:
            raise SystemExit("从声音包还原以后不能直接用：\n" + "\n".join(problems))
        for q in moved:
            shutil.rmtree(q, ignore_errors=True)
        log("自检：从声音包还原到同样的位置以后可以直接生成")
    return man


def publish_core(cfg: Any, cand: Any, row: Optional[Dict[str, Any]], cand_result: Optional[Dict[str, Any]],
                 out: Path, layout: Dict[str, Any], settings: Dict[str, Any], source: Dict[str, Any],
                 extra_config: Optional[Dict[str, Any]] = None, part_bytes: int = PART_BYTES,
                 self_check: bool = True) -> Dict[str, Any]:
    """选定模型 → 用程序自己的「一模一样」准备把要准备的都准备好（含轻度美化一次性校准）→ 检查 → 打成声音包 →
    （self_check）把原来的挪开、从声音包还原到同样的位置，再检查一遍能直接用。"""
    from voicetwin.eval.speaker import SimilarityJudge
    from voicetwin.synth import select as SEL

    project, backend = open_voice(cfg)
    apply_selection(project, backend, cand, row, cand_result, source)
    judge = None
    try:
        judge = SimilarityJudge.for_project(cfg, project)
    except Exception as exc:  # noqa: BLE001
        log(f"声纹打分不可用：{exc}")
    if judge is not None and not getattr(judge, "available", False):
        judge = None
    # 和生成前一样的准备（说话习惯、参考录音库、轻度美化一次性校准）：要准备的在这里做一次，放进声音包
    SEL.prepare_identical(cfg, project, backend, judge=judge, use_asr=False, beautify=True)
    return _pack_and_self_check(cfg, project, backend, judge, cand, row, out, layout, source,
                                extra_config=extra_config, part_bytes=part_bytes, self_check=self_check)


def parse_publish_options(text: str) -> Dict[str, Any]:
    """解析 声音模型/发布.txt：
    - 训练实测的运行编号（网址里 /runs/ 后面的数字，或纯数字 / 运行编号：...）；
    - 可选候选：具体候选（例 s8-g20@1.6）或「中文第一」/ auto-zh / zh；不写就用综合排名第 1；
    - 可选「跳过校准」/「不校准」：跳过 20 台并行「一模一样」完整校准（默认做完整校准）。"""
    run, cand, skip_calib = "", "", False
    te = train_exp()
    for line in text.splitlines():
        s = line.strip()
        if not s or s.startswith("#"):
            continue
        if any(k in s for k in ("跳过校准", "不校准", "校准：跳过", "校准:跳过", "校准：关", "校准:关")):
            skip_calib = True
            continue
        m = re.search(r"/runs/(\d+)", s) or re.fullmatch(r"(?:运行编号[:：]?\s*)?(\d{6,})", s)
        if m and not run:
            run = m.group(1)
            continue
        tok = s.split("：")[-1].split(":")[-1].strip()
        if _is_zh_alias(tok) and not cand:
            cand = "auto-zh"
        elif te.SPEC.match(tok) and not cand:
            cand = tok
    return {"run": run, "cand": cand, "skip_calib": skip_calib}


def parse_publish_request(text: str) -> Tuple[str, str]:
    """兼容接口：返回 (运行编号, 候选)。"""
    opt = parse_publish_options(text)
    return opt["run"], opt["cand"]


# ============================================================================ 发布前并行校准（20 台分片做完 _mini_calibration）
class _CachedAsrSentinel:
    """只从 select_deep 缓存读取结果时用的占位符（让 job.asr == True 且不必加载 Whisper）。"""


def calib_enumerate_jobs(sel: Any, sel_ck: Dict[str, Any]) -> Tuple[Dict[str, Any], List[Dict[str, Any]]]:
    """按 select._DeepSelect.final + audition 一模一样的规则列出全部校准任务，返回 ({key: _Job}, [任务清单])。"""
    from voicetwin.eval.speaker import spread_sample
    from voicetwin.synth import search as S
    from voicetwin.synth import select as SEL
    from voicetwin.utils.textutil import normalize_for_cer

    by_key: Dict[str, Any] = {}
    specs: List[Dict[str, Any]] = []

    def add(j: Any) -> None:
        if j.key in by_key:
            return
        by_key[j.key] = j
        specs.append({"key": j.key, "stage": j.stage, "item_key": j.item.key, "text": j.item.text,
                      "ref_id": str(j.ref.get("id") or ""), "ref_j": int(j.ref_j), "n": int(j.n),
                      "asr": bool(j.asr)})

    # 1) final：每句验证集 × 2 条参考 × 每条 4 个版本（语速 + 排序权重校准）
    per_ref = max(1, sel.final_n // SEL.FINAL_REFS)
    for it in sel.items:
        for ref_j in range(min(SEL.FINAL_REFS, len(it.refs))):
            add(sel.job("C", sel_ck, it, ref_j, per_ref))

    # 2) audition：前 24 条干净参考录音（每视频最多 3 条）× 6 句验证集 × 每条 4 个版本（参考试听先验）
    val = [it for it in sel.items if it.kind == "val" and it.real is not None]
    if len(val) >= SEL.AUDITION_ITEMS:
        bank = [e for e in sel.pool if e.get("_bank")] or list(sel.pool)
        refs: List[Dict[str, Any]] = []
        per_src: Dict[str, int] = {}
        for e in sorted(bank, key=lambda e: (bool(e.get("tail_bad")), -float(e.get("base") or 0.0), str(e["id"]))):
            src = str(e.get("source") or "")
            if per_src.get(src, 0) >= SEL.AUDITION_PER_SOURCE:
                continue
            refs.append(e)
            per_src[src] = per_src.get(src, 0) + 1
            if len(refs) >= SEL.AUDITION_REFS:
                break
        aud_items = spread_sample(val, SEL.AUDITION_ITEMS)
        base_prior = S.prior_scores(sel.pool, None)
        n_aux = 3 if getattr(sel.backend, "supports_aux_refs", False) else 0
        for r_i, ref in enumerate(refs):
            aux = S.aux_set(ref, sel.pool, base_prior, n_aux)
            for it in aud_items:
                if str(ref["id"]) == it.id or normalize_for_cer(str(ref.get("text") or "")) == normalize_for_cer(it.text):
                    continue
                add(sel.job("AU", sel_ck, it, r_i, SEL.AUDITION_B, ref=ref, aux=aux))
    return by_key, specs


def assign_calib_shards(jobs: Sequence[Dict[str, Any]], max_jobs: int) -> List[List[str]]:
    """校准任务分给多台机器：同一个参考录音的任务尽量放在同一台（引擎复用参考特征），按总工作量平均分。"""
    if not jobs:
        return []
    groups: Dict[Tuple[str, str], List[Dict[str, Any]]] = {}
    for j in jobs:
        groups.setdefault((str(j["stage"]), str(j["ref_id"])), []).append(j)
    # 组数太少（例如只有几条参考）时退化为按单条任务切，保证并行度
    units: List[List[Dict[str, Any]]] = list(groups.values())
    if len(units) < min(int(max_jobs), len(jobs)):
        units = [[j] for j in jobs]
    n = max(1, min(int(max_jobs), len(units)))
    loads = [0.0] * n
    buckets: List[List[Dict[str, Any]]] = [[] for _ in range(n)]

    def u_cost(u: List[Dict[str, Any]]) -> float:
        return sum(float(j.get("n") or 1) * script_cost(str(j.get("text") or "")) for j in u)

    for u in sorted(units, key=lambda x: (-u_cost(x), x[0]["key"])):
        k = min(range(n), key=lambda i: (loads[i], i))
        buckets[k].extend(u)
        loads[k] += u_cost(u)
    out: List[List[str]] = []
    for b in buckets:
        if not b:
            continue
        b.sort(key=lambda j: (0 if j["stage"] == "C" else 1, str(j["ref_id"]), str(j["item_key"]), str(j["key"])))
        out.append([str(j["key"]) for j in b])
    return out


def calib_plan_core(cfg: Any, cand: Any, row: Optional[Dict[str, Any]], cand_result: Optional[Dict[str, Any]],
                    pack_out: Path, plan_out: Path, layout: Dict[str, Any], settings: Dict[str, Any],
                    source: Dict[str, Any], skip_calib: bool = False, extra_config: Optional[Dict[str, Any]] = None,
                    part_bytes: int = PART_BYTES, use_asr: Optional[bool] = None) -> Dict[str, Any]:
    """prepare 阶段：选定模型 → 做说话习惯 / 参考录音库 / 轻度美化一次性校准 → 打临时声音包 base-pack →
    枚举全部「一模一样」校准任务并分给最多 20 台机器。"""
    from voicetwin.eval.speaker import SimilarityJudge
    from voicetwin.synth import select as SEL

    project, backend = open_voice(cfg)
    info = apply_selection(project, backend, cand, row, cand_result, source)
    judge = None
    try:
        judge = SimilarityJudge.for_project(cfg, project)
    except Exception as exc:  # noqa: BLE001
        log(f"声纹打分不可用：{exc}")
    if judge is not None and not getattr(judge, "available", False):
        judge = None
    SEL.prepare_identical(cfg, project, backend, judge=judge, use_asr=False, beautify=True)
    # 打包 base-pack（不做破坏性 self_check，后面直接算计划）
    man = _pack_and_self_check(cfg, project, backend, judge, cand, row, pack_out, layout, source,
                               extra_config=extra_config, part_bytes=part_bytes, self_check=False)
    sel_ck = info["selected"]
    base_speed = dict((info.get("block") or {}).get("speed") or {})
    plan: Dict[str, Any] = {
        "kind": "gh_calib_plan", "made": time.strftime("%Y-%m-%d %H:%M:%S"),
        "candidate": cand.spec, "cand_id": cand.id, "cfg_rate": cand.cfg, "base": bool(cand.base),
        "selected": sel_ck, "row": row, "source": source, "base_speed": base_speed,
        "extra_config": extra_config or {}, "has_calib": False, "jobs": [], "shards": [],
    }
    if not skip_calib:
        ds = SEL._DeepSelect(cfg, project, backend, use_asr=use_asr, judge=judge)
        ds.load(with_tests=False, group_calib=False)
        if ds.items:
            _by_key, specs = calib_enumerate_jobs(ds, sel_ck)
            shards = assign_calib_shards(specs, int(settings.get("max_jobs") or 20))
            w_sig = SEL._weights_sig(backend, sel_ck)
            ckey = hashlib.sha1(f"{source.get('train_run', '')}|{cand.id}|{w_sig}|{ds.judge_sig}|{ds.twin_sig}".encode("utf-8")).hexdigest()[:16]
            plan.update(has_calib=bool(specs), weights_sig=w_sig, judge_sig=ds.judge_sig, twin_sig=ds.twin_sig,
                        asr=bool(ds.checker is not None), jobs=specs, shards=shards, ckey=ckey,
                        n_final=sum(1 for j in specs if j["stage"] == "C"),
                        n_audition=sum(1 for j in specs if j["stage"] == "AU"))
            log(f"校准计划：{cand.spec} 共 {len(specs)} 项任务（验证集 {plan['n_final']} + 参考试听 {plan['n_audition']}），"
                f"分给 {len(shards)} 台机器，asr={plan['asr']}")
        else:
            log("没有验证集录音，跳过「一模一样」校准")
    else:
        log("发布请求指定跳过校准，直接发布声音包")
    plan_out = Path(plan_out)
    plan_out.mkdir(parents=True, exist_ok=True)
    write_json(plan_out / "calib-plan.json", plan)
    return {"pack": man, "plan": plan}


def _copy_select_deep(src: Path, dst: Path) -> int:
    """把 select_deep 缓存目录里的 *.json 复制到目标位置（跳过临时文件）。"""
    src, dst = Path(src), Path(dst)
    if not src.is_dir():
        return 0
    n = 0
    for p in src.rglob("*.json"):
        if not p.is_file() or p.name.endswith((".tmp", ".part")) or p.name == "last_report.json":
            continue
        rel = p.relative_to(src)
        target = dst / rel
        if target.exists():
            continue
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(p, target)
        n += 1
    return n


def run_calib_shard(cfg: Any, plan: Dict[str, Any], shard_keys: Sequence[str], out: Path, deadline: float,
                    info: Dict[str, Any], old_cache: Optional[Path] = None) -> Dict[str, Any]:
    """一台校准机器：还原旧缓存 → 核对指纹和任务键与 plan 一致 → 只跑分到本台的 _DeepSelect 任务 → 每做完一项立即存盘。"""
    from voicetwin.synth import select as SEL
    from voicetwin.utils.log import setup_logging
    from voicetwin.utils.progress import TaskCancelled, clear_cancel

    setup_logging()
    project, backend = open_voice(cfg)
    if old_cache:
        n = _copy_select_deep(Path(old_cache) / "select_deep", project.cache_dir / "select_deep")
        log(f"以前的校准缓存：{n} 个文件")
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    info.update(planned=list(shard_keys), done=[], skipped=[], files={}, fresh_seconds={},
                started=time.strftime("%Y-%m-%d %H:%M:%S"))
    write_json(out / "calib_done.json", info)
    sel_ck = backend.selected_checkpoint()
    if not sel_ck:
        raise SystemExit("base-pack 里没有选定的模型")
    want_asr = bool(plan.get("asr"))
    ds = SEL._DeepSelect(cfg, project, backend, use_asr=None if want_asr else False)
    ds.load(with_tests=False, group_calib=False)
    got_sig = SEL._weights_sig(backend, sel_ck)
    if plan.get("weights_sig") and got_sig != plan["weights_sig"]:
        raise SystemExit(f"校准机器的模型指纹对不上（{got_sig} ≠ {plan['weights_sig']}），停下")
    if plan.get("judge_sig") and ds.judge_sig != plan["judge_sig"]:
        raise SystemExit(f"校准机器的声纹打分指纹对不上（{ds.judge_sig} ≠ {plan['judge_sig']}），停下")
    if plan.get("twin_sig") and ds.twin_sig != plan["twin_sig"]:
        raise SystemExit(f"校准机器的说话习惯指纹对不上（{ds.twin_sig} ≠ {plan['twin_sig']}），停下")
    if bool(ds.checker is not None) != want_asr:
        raise SystemExit(f"校准机器的识别校验状态和计划不一致（这台 asr={ds.checker is not None}，计划 asr={want_asr}），停下")
    by_key, _specs = calib_enumerate_jobs(ds, sel_ck)
    missing_keys = [k for k in shard_keys if k not in by_key]
    if missing_keys:
        raise SystemExit(f"校准任务键对不上（计划里有 {len(missing_keys)} 项本台没生成出来，如 {missing_keys[0]}），停下")

    def export_one(key: str, secs: Optional[float]) -> None:
        src = ds._cache_path(key)
        if not src.is_file():
            return
        rel = src.relative_to(ds.cache_dir).as_posix()
        dst = out / "select_deep" / rel
        dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(src, dst)
        info["files"][rel] = [dst.stat().st_size, file_sha256(dst)]
        if key not in info["done"]:
            info["done"].append(key)
        if secs is not None:
            info["fresh_seconds"][key] = round(secs, 1)
        write_json(out / "calib_done.json", info)

    todo_jobs = []
    for k in shard_keys:
        j = by_key[k]
        if ds._cache_get(j.key, j.asr) is not None:
            export_one(j.key, None)
        else:
            todo_jobs.append(j)
    if not todo_jobs:
        log(f"分到这台机器的 {len(shard_keys)} 项校准任务全都已经在缓存里，不用启动合成引擎")
        info["stopped"] = ""
        info["finished"] = time.strftime("%Y-%m-%d %H:%M:%S")
        write_json(out / "calib_done.json", info)
        return info
    if time.time() >= deadline:
        for j in todo_jobs:
            info["skipped"].append({"key": j.key, "why": "这台机器的时间到了"})
        info["stopped"] = "这台机器的时间到了"
        info["finished"] = time.strftime("%Y-%m-%d %H:%M:%S")
        write_json(out / "calib_done.json", info)
        return info

    guard = _Watchdog(deadline)
    clear_cancel()
    guard.start()
    job_secs: List[float] = []
    try:
        backend.start()
        for j in todo_jobs:
            now = time.time()
            if now >= deadline:
                info["skipped"].append({"key": j.key, "why": "这台机器的时间到了"})
                continue
            if job_secs and now + 1.15 * statistics.median(job_secs) > deadline:
                est = statistics.median(job_secs) / 60.0
                info["skipped"].append({"key": j.key, "why": f"按实测每项约 {est:.0f} 分钟，剩下的时间不够"})
                continue
            t0 = time.time()
            try:
                ds.run_jobs([j], 0.0, 1.0, f"校准 {j.stage}")
            except TaskCancelled:
                info["stopped"] = "时间到了，正在做的这项校准停下"
                break
            dt = time.time() - t0
            if ds._cache_get(j.key, j.asr) is not None:
                job_secs.append(dt)
                export_one(j.key, dt)
            else:
                info["skipped"].append({"key": j.key, "why": "这项没能生成有效结果"})
                write_json(out / "calib_done.json", info)
        else:
            info["stopped"] = ""
    finally:
        guard.halt.set()
        clear_cancel()
        try:
            backend.stop()
        except Exception:  # noqa: BLE001
            pass
        info["finished"] = time.strftime("%Y-%m-%d %H:%M:%S")
        write_json(out / "calib_done.json", info)
    return info


def load_calib_outputs(art: Path) -> List[Tuple[Path, Dict[str, Any]]]:
    out = []
    for p in sorted(Path(art).rglob("calib_done.json")):
        d = read_json(p, None)
        if isinstance(d, dict) and d.get("kind") == "gh_calib":
            out.append((p.parent, d))
    return out


def verify_calib_dir(folder: Path, info: Dict[str, Any]) -> List[str]:
    problems = []
    for rel, (size, sha) in (info.get("files") or {}).items():
        p = Path(folder) / "select_deep" / rel
        if not p.is_file():
            problems.append(f"少了 {rel}")
        elif p.stat().st_size != int(size):
            problems.append(f"{rel}：字节数不对")
        elif file_sha256(p) != sha:
            problems.append(f"{rel}：sha256 不对")
    return problems


def ensure_expected_calib_artifacts(art: Path, expected: Sequence[str], refetch: bool = True) -> None:
    if not refetch or not expected:
        return
    have = {info.get("artifact") for _f, info in load_calib_outputs(art) if info.get("artifact")}
    for name in expected:
        if name and name not in have:
            log(f"没找到校准分片 {name}（可能下载漏了），用 gh 补下一次")
            refetch_artifact(name, Path(art) / name)


def _valid_cached_keys(cache_root: Path, want_asr: bool) -> set:
    from voicetwin.synth import select as SEL

    found: set = set()
    sd = Path(cache_root) / "select_deep"
    if not sd.is_dir():
        return found
    for p in sd.rglob("*.json"):
        if not p.is_file() or p.name == "last_report.json":
            continue
        d = read_json(p, None)
        if isinstance(d, dict) and d.get("version") == SEL.DEEP_VERSION and d.get("rows") and d.get("asr") is bool(want_asr):
            found.add(p.stem)
    return found


def calib_leftovers(plan: Dict[str, Any], shards: List[Tuple[Path, Dict[str, Any]]], max_jobs: int,
                    old_cache: Optional[Path] = None) -> Dict[str, Any]:
    done: set = set()
    for _f, info in shards:
        done.update(str(k) for k in (info.get("done") or []))
    if old_cache and Path(old_cache).is_dir():
        done.update(_valid_cached_keys(Path(old_cache), bool(plan.get("asr"))))
    todo = [j for j in (plan.get("jobs") or []) if str(j["key"]) not in done]
    sub = assign_calib_shards(todo, max_jobs)
    return {"kind": "gh_calib_leftover", "todo": [str(j["key"]) for j in todo], "shards": sub}


def finalize_publish_core(cfg: Any, plan: Dict[str, Any], art: Optional[Path], out: Path, layout: Dict[str, Any],
                          settings: Dict[str, Any], deadline: float, old_cache: Optional[Path] = None,
                          save_cache: Optional[Path] = None, refetch: bool = True, self_check: bool = True,
                          expected_artifacts: Sequence[str] = (), extra_config: Optional[Dict[str, Any]] = None,
                          part_bytes: int = PART_BYTES) -> Dict[str, Any]:
    """publish 阶段：合并全部校准分片 → 核对字节数和 sha256 → 用 _DeepSelect 计算完整 calibrated identical
    （全部命中缓存时绝不启动合成引擎）→ 打包最终声音包并还原自检。"""
    from voicetwin.eval.speaker import SimilarityJudge
    from voicetwin.synth import select as SEL
    from voicetwin.utils.log import setup_logging
    from voicetwin.utils.progress import TaskCancelled, clear_cancel

    setup_logging()
    te = train_exp()
    project, backend = open_voice(cfg)
    cand = te.Cand(str(plan["candidate"]))
    row = plan.get("row")
    source = dict(plan.get("source") or {})
    judge = None
    try:
        judge = SimilarityJudge.for_project(cfg, project)
    except Exception as exc:  # noqa: BLE001
        log(f"声纹打分不可用：{exc}")
    if judge is not None and not getattr(judge, "available", False):
        judge = None

    if old_cache and Path(old_cache).is_dir():
        _copy_select_deep(Path(old_cache) / "select_deep", project.cache_dir / "select_deep")
    shards: List[Tuple[Path, Dict[str, Any]]] = []
    if plan.get("has_calib") and art is not None and Path(art).is_dir():
        ensure_expected_calib_artifacts(Path(art), expected_artifacts, refetch=refetch)
        shards = load_calib_outputs(Path(art))
        for i, (folder, info) in enumerate(shards):
            problems = verify_calib_dir(folder, info)
            if problems and refetch and info.get("artifact"):
                log(f"校准分片 {info['artifact']} 下载得不全（{problems[0]}），重新下载")
                for _ in range(3):
                    if refetch_artifact(info["artifact"], folder):
                        info2 = read_json(folder / "calib_done.json", info) or info
                        problems = verify_calib_dir(folder, info2)
                        if not problems:
                            shards[i] = (folder, info2)
                            break
            if problems:
                raise SystemExit(f"校准分片 {folder.name} 文件不全：" + "；".join(problems[:5]))
            _copy_select_deep(folder / "select_deep", project.cache_dir / "select_deep")
    if save_cache:
        _copy_select_deep(project.cache_dir / "select_deep", Path(save_cache) / "select_deep")

    if plan.get("has_calib"):
        sel_ck = backend.selected_checkpoint()
        if not sel_ck:
            raise SystemExit("base-pack 里没有选定的模型")
        want_asr = bool(plan.get("asr"))
        planned_keys = [str(j["key"]) for j in (plan.get("jobs") or [])]
        have_keys = _valid_cached_keys(project.cache_dir, want_asr)
        missing = [k for k in planned_keys if k not in have_keys]
        secs = [float(v) for _f, info in shards for v in (info.get("fresh_seconds") or {}).values()]
        per = statistics.median(secs) if secs else 20 * 60.0
        if missing:
            left = deadline - time.time() - 30 * 60.0
            need = per * len(missing)
            log(f"校准还有 {len(missing)}/{len(planned_keys)} 项未完成，每项约 {per / 60:.0f} 分钟")
            if need > left:
                raise SystemExit(f"校准还有 {len(missing)}/{len(planned_keys)} 项没做完，这台机器剩下的时间不够（约需 {need / 60:.0f} 分钟）。"
                                 "已经完成的校准已存入 GitHub 缓存：在 Actions 里点 Re-run failed jobs 就会接着补做剩下的任务")
            ds = SEL._DeepSelect(cfg, project, backend, use_asr=None if want_asr else False, judge=judge)
            ds.load(with_tests=False, group_calib=False)
            by_key, _ = calib_enumerate_jobs(ds, sel_ck)
            guard = _Watchdog(deadline)
            clear_cancel()
            guard.start()
            try:
                backend.start()
                ds.run_jobs([by_key[k] for k in missing if k in by_key], 0.0, 1.0, "补齐校准")
            except TaskCancelled:
                if save_cache:
                    _copy_select_deep(project.cache_dir / "select_deep", Path(save_cache) / "select_deep")
                raise SystemExit("补齐剩余校准任务时时间到了。已完成部分已存进 GitHub 缓存，点 Re-run failed jobs 接着做")
            finally:
                guard.halt.set()
                clear_cancel()
                try:
                    backend.stop()
                except Exception:  # noqa: BLE001
                    pass
                if save_cache:
                    _copy_select_deep(project.cache_dir / "select_deep", Path(save_cache) / "select_deep")
        else:
            checker = _CachedAsrSentinel() if want_asr else None
            ds = SEL._DeepSelect(cfg, project, backend, use_asr=None if want_asr else False, judge=judge, checker=checker)
            ds.load(with_tests=False, group_calib=False)

        # 全部任务都在 cache/select_deep 里：直接算出完整 speed / weights / ref_prior（不启动合成引擎）
        results = ds.final([sel_ck], 0.0, 0.5, "合并验证集校准")
        r = results[0]
        if r["n_items"] and r["failed"] >= r["n_items"]:
            raise SystemExit("校准汇总时验证集没有有效结果，停下")
        speed, speed_info = ds.speed(r)
        speed = {lang: v for lang, v in speed.items() if lang in (speed_info.get("median") or {})}
        base_speed = dict(plan.get("base_speed") or {})
        merged_speed = dict(base_speed)
        merged_speed.update(speed)
        speed_info = dict(speed_info, applied=dict(merged_speed))
        cal = ds.calibration(results)
        aud = ds.audition(sel_ck, 0.5, 1.0, "合并参考录音试听先验")
        if aud.get("failed"):
            raise SystemExit("参考录音试听没有任何有效结果，停下")
        block: Dict[str, Any] = {
            "version": SEL.IDENTICAL_VERSION, "run_stamp": SEL.run_stamp(project, backend),
            "selected_stamp": SEL.selected_stamp(backend, sel_ck), "ckpts": [sel_ck],
            "ranking": [SEL._cid(sel_ck)], "ci_p": None,
            "speed": merged_speed, "speed_info": speed_info,
            "weights": cal.get("weights") or {}, "weights_version": cal.get("version") or "default",
            "calibration": {k: cal.get(k) for k in ("gain", "adopted", "loo", "default_score", "n_groups", "n_items", "why")},
            "ref_prior": aud.get("prior"), "ref_prior_version": aud.get("version") or "",
            "audition": {k: aud.get(k) for k in ("n_refs", "n_items", "requests", "skipped", "failed", "unmeasured_refs")},
            "bank_sig": ds.bank_sig, "items": {"val": len(ds.items), "test": 0},
            "result": {k: v for k, v in r.items() if k not in ("ckpt", "per_item")},
            "evaluated_at": time.strftime("%Y-%m-%d %H:%M"), "note_bias": SEL.NOTE_BIAS,
            "mini": True, "calibrated_on_github": True,
            "model_ids": [SEL._weights_sig(backend, sel_ck)], "v4": {"trained": False},
            "seeds": {"base": SEL.SEED_BASE, "item_step": SEL.ITEM_SEED_STEP, "ref_step": SEL.REF_SEED_STEP},
            "note": f"GitHub 20 机并行完整校准：{SEL._cal_note(cal)}；试听参考 {aud.get('n_refs', 0)} 条",
            "github": dict(source, candidate=cand.spec),
        }
        project.update_models(backend.name, {"identical": block})
        if SEL.identical_stale(project, backend):
            raise SystemExit("写入完整校准以后程序仍然判定 identical 是旧的，停下")
        log(f"完整校准汇总完成：语速 {merged_speed}；{SEL._cal_note(cal)}；试听参考 {aud.get('n_refs', 0)} 条")

    # 确认说话习惯、参考录音库、轻度美化一次性校准都齐备（prepare 已做好时会立刻返回）
    SEL.prepare_identical(cfg, project, backend, judge=judge, use_asr=False, beautify=True)
    return _pack_and_self_check(cfg, project, backend, judge, cand, row, out, layout, source,
                                extra_config=extra_config if extra_config is not None else plan.get("extra_config"),
                                part_bytes=part_bytes, self_check=self_check)


# ============================================================================ 生成：一台机器做分到的几句
class _Book:
    """这台机器做了哪几句、每句用了多久；每做完一句就把这句的缓存文件复制出来、写 done.json（中途被停也不白做）。"""

    def __init__(self, out: Path, info: Dict[str, Any], cache_dir: Path, deadline: float, texts: Sequence[str]):
        self.out, self.info, self.cache_dir, self.deadline, self.texts = Path(out), info, Path(cache_dir), deadline, texts
        self.info.setdefault("done", [])
        self.info.setdefault("skipped", [])
        self.info.setdefault("keys", {})
        self.info.setdefault("files", {})
        self.info.setdefault("fresh_seconds", {})
        self.rates: List[float] = []
        self.save()

    def save(self) -> None:
        write_json(self.out / "done.json", self.info)

    def should_skip(self, i: int) -> str:
        """这一句开始以前：时间到了，或者按这台机器实测的速度这句做不完，就不做了（留给第二轮 / 合成那台）。"""
        from voicetwin.utils.textutil import syllable_count

        now = time.time()
        if now >= self.deadline:
            return "这台机器的时间到了"
        if self.rates:
            est = statistics.median(self.rates) * (syllable_count(self.texts[i]) + 5)
            if now + 1.15 * est > self.deadline:
                return f"按这台机器实测的速度，这句大约要 {est / 60:.0f} 分钟，剩下的时间不够"
        return ""

    def skip(self, i: int, why: str) -> None:
        self.info["skipped"].append({"i": i, "why": why})
        log(f"第 {i + 1} 句先不做：{why}")
        self.save()

    def finished(self, i: int, plan: Any, res: Any, seconds: float, fresh: bool) -> None:
        from voicetwin.utils.textutil import syllable_count

        seg_root = self.cache_dir / "segments"
        for f in plan_files(self.cache_dir, plan):
            rel = f.relative_to(seg_root).as_posix()
            dst = self.out / "segments" / rel
            dst.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(f, dst)
            self.info["files"][rel] = [dst.stat().st_size, file_sha256(dst)]
        self.info["done"].append(i)
        self.info["keys"][str(i)] = plan.key
        if fresh:
            self.info["fresh_seconds"][str(i)] = round(seconds, 1)
            self.rates.append(seconds / (syllable_count(self.texts[i]) + 5))
        self.info.setdefault("tries", {})[str(i)] = int(getattr(res, "tries", 0) or 0)
        self.info.setdefault("pct", {})[str(i)] = getattr(res, "pct", None)
        self.save()


def _is_seg_ready(narrator: Any, plan: Any) -> bool:
    """这句话是不是不用重新生成（已经有缓存且不需要重做识别校验，或者有留下的版本可以只重排）。"""
    if plan.cached:
        meta = read_json(plan.meta_path, {}) or {}
        if meta.get("asr_checked") is False and narrator._asr_usable():
            return False
        return True
    return bool(narrator._has_stored(plan))


def _shard_class() -> Any:
    import numpy as np

    from voicetwin.synth.engine import Narrator, SegmentResult

    class ShardNarrator(Narrator):
        """只做分到这台机器的那几句，别的句子跳过（但整篇照样解析、照样算每句的计划：段落开头、参考录音这些和整篇有关，
        缓存键要和合成那台机器算的一样）。"""

        mine: set = set()
        book: Optional[_Book] = None

        def synthesize_segment(self, seg: Any, force: bool = False) -> Any:
            if seg.index not in self.mine:
                return SegmentResult(seg, np.zeros(0, dtype=np.float32), 32000, {}, "", True, 0)
            plan = self._plans[seg.index]
            ready = _is_seg_ready(self, plan)
            if not ready:
                why = self.book.should_skip(seg.index)
                if why:
                    self.book.skip(seg.index, why)
                    return SegmentResult(seg, np.zeros(0, dtype=np.float32), 32000, {}, "", True, 0)
            t = time.time()
            res = super().synthesize_segment(seg, force)
            self.book.finished(seg.index, plan, res, time.time() - t, fresh=not res.cached)
            return res

    return ShardNarrator


class _Watchdog(threading.Thread):
    """到了这台机器最晚要停的时间，正在生成的这句也停下（和网页的停止按钮同一个办法），做完的照样交出去。"""

    def __init__(self, deadline: float):
        super().__init__(name="gh-gen-watchdog", daemon=True)
        self.deadline = deadline
        self.halt = threading.Event()
        self.fired = False

    def run(self) -> None:
        from voicetwin.utils.progress import request_cancel

        while not self.halt.wait(5.0):
            if time.time() >= self.deadline:
                self.fired = True
                log("⏹ 这台机器的时间到了，正在生成的这句停下（做完的句子照样交出去）")
                request_cancel()
                return


def run_shard(cfg: Any, script: Path, indices: Sequence[int], texts: Sequence[str], out: Path, deadline: float,
              info: Dict[str, Any], old_cache: Optional[Path] = None) -> Dict[str, Any]:
    """一台机器：检查声音包能直接用 → 整篇解析（核对和 plan 切的句子一样）→ 只生成分到的句子（程序自己的逐句缓存）。"""
    from voicetwin.utils.log import setup_logging
    from voicetwin.utils.progress import TaskCancelled, clear_cancel

    setup_logging()
    project, backend = open_voice(cfg)
    if old_cache:
        n = copy_cache_tree(Path(old_cache) / "segments", project.cache_dir / "segments")
        log(f"以前生成过的缓存：{n} 个文件")
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    info.update(indices=list(indices), started=time.strftime("%Y-%m-%d %H:%M:%S"))
    book = _Book(out, info, project.cache_dir, deadline, texts)
    cls = _shard_class()
    narrator = make_narrator(cls, cfg, project, backend, progress=_progress_logger())
    narrator.mine = set(indices)
    narrator.book = book
    guard = _Watchdog(deadline)
    try:
        problems = check_ready(cfg, project, backend, narrator.judge)
        if problems:
            info["problems"] = problems
            book.save()
            raise SystemExit("声音包还原以后不能直接用：\n" + "\n".join(problems))
        segments = narrator._segments(script)
        got = [s.text for s in segments]
        if got != list(texts):
            info["problems"] = ["这台机器切出来的句子和 plan 不一样"]
            book.save()
            raise SystemExit(f"这台机器切出来的句子（{len(got)} 句）和 plan 切的（{len(texts)} 句）不一样，停下")
        info["asr_requested"] = bool(narrator.use_asr)
        # 以前生成好的缓存（old_cache）里分到这台机器的句子全都已经好了：不用启动合成引擎，直接交出去
        plans = prepare_plans(narrator, segments)
        if indices and all(sentence_status(narrator, [plans[i]])[0] == "ready" for i in indices):
            log(f"分到这台机器的 {len(indices)} 句在以前的缓存里全都好了，不用启动合成引擎")
            for i in indices:
                meta = read_json(plans[i].meta_path, {}) or {}
                stub = type("R", (), {"tries": int(meta.get("tries", 0) or 0),
                                      "pct": (meta.get("score") or {}).get("pct")})()
                book.finished(i, plans[i], stub, 0.0, fresh=False)
            info["stopped"] = ""
        else:
            clear_cancel()
            guard.start()
            try:
                narrator.synthesize_all(segments)
                info["stopped"] = ""
            except TaskCancelled:
                info["stopped"] = "时间到了，正在生成的那句没做完"
        info["asr_ok"] = bool(narrator.use_asr) and bool(getattr(narrator._checker, "available", True))
        info["judge"] = narrator._judge_sig()
        info["model_id"] = backend.model_id()
        info["warnings"] = list(narrator.warnings)[-50:]
    finally:
        guard.halt.set()
        clear_cancel()
        try:
            backend.stop()
        except Exception:  # noqa: BLE001
            pass
        info["finished"] = time.strftime("%Y-%m-%d %H:%M:%S")
        book.save()
    return info


def _progress_logger() -> Any:
    last = {"t": 0.0, "msg": ""}

    def progress(frac: float, msg: str = "") -> None:
        now = time.time()
        if msg and msg != last["msg"] and (now - last["t"] >= 60 or msg.startswith("[")):
            last.update(t=now, msg=msg)
            log(f"  {frac:5.1%} {msg}")

    return progress


# ============================================================================ 合成那台机器：合并、核对、调用 run_narrate
def load_shard_outputs(art: Path) -> List[Tuple[Path, Dict[str, Any]]]:
    """各台机器交上来的结果（每个 done.json 一份）。"""
    out = []
    for p in sorted(Path(art).rglob("done.json")):
        d = read_json(p, None)
        if isinstance(d, dict) and d.get("kind") == "gh_synth":
            out.append((p.parent, d))
    return out


def verify_shard_dir(folder: Path, info: Dict[str, Any]) -> List[str]:
    """一台机器交上来的文件全不全（done.json 里记了每个文件的字节数和 sha256）。"""
    problems = []
    for rel, (size, sha) in (info.get("files") or {}).items():
        p = Path(folder) / "segments" / rel
        if not p.is_file():
            problems.append(f"少了 {rel}")
        elif p.stat().st_size != int(size):
            problems.append(f"{rel}：字节数不对")
        elif file_sha256(p) != sha:
            problems.append(f"{rel}：sha256 不对")
    return problems


def merge_shards(shards: List[Tuple[Path, Dict[str, Any]]], cache_dir: Path) -> Dict[str, Any]:
    """把各台机器的逐句缓存合进这台的 cache/segments（同一个文件两台都有时，先到的为准）。"""
    n = 0
    keys: Dict[int, str] = {}
    for folder, info in shards:
        n += copy_cache_tree(folder / "segments", Path(cache_dir) / "segments")
        for i, k in (info.get("keys") or {}).items():
            keys[int(i)] = k
    return {"files": n, "keys": keys}


def refetch_artifact(name: str, dest: Path) -> bool:
    """一台机器的结果下载得不全：用 gh 重新下载这一个（和训练实测的 ci.sh fetch 一样的办法）。"""
    run = os.environ.get("GITHUB_RUN_ID")
    if not run:
        return False
    shutil.rmtree(dest, ignore_errors=True)
    Path(dest).mkdir(parents=True, exist_ok=True)
    return _gh(["run", "download", run, "-R", _repo(), "-n", name, "-D", str(dest)], check=False).returncode == 0


def collect_used_cache(cache_dir: Path, plans: Sequence[Any], dst: Path) -> int:
    """这篇讲稿用到的逐句缓存（存进 GitHub 的缓存：下次同一份讲稿改了几句再生成、或者这次没做完重新提交时，做好的句子直接用）。"""
    seg_root = Path(cache_dir) / "segments"
    n = 0
    for p in plans:
        for f in plan_files(cache_dir, p):
            d = Path(dst) / "segments" / f.relative_to(seg_root)
            d.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(f, d)
            n += 1
    return n


def summary_markdown(stem: str, script_rel: str, res: Any, report: Dict[str, Any], stats: Dict[str, Any],
                     links: Dict[str, str]) -> str:
    """生成结果的中文小结（提交进仓库的 生成结果/<讲稿名>_<日期>.md，也当 Release 的说明）。数字都来自这次的报告。"""
    from voicetwin import workflows as wf
    from voicetwin.eval.speaker import HONEST_NOTE

    L = [f"# 讲课音频：{stem}", "",
         f"- 讲稿：`{script_rel}`；生成于 {time.strftime('%Y-%m-%d %H:%M')}（世界时），GitHub 上的机器生成（只有处理器，没有显卡）",
         f"- 时长 {res.duration / 60:.1f} 分钟，{len(res.segments)} 句；整篇像你本人 "
         + (f"{res.overall_pct:.1f}%" if res.overall_pct is not None else "（量不出来）"),
         f"- 质量「一模一样」，GitHub 上的设置：每句至少试 {stats['settings']['min_candidates']} 个、最多 "
         f"{stats['settings']['max_candidates']} 个版本（老师电脑上有显卡时每句试 40~64 个）"]
    if stats.get("machines"):
        L.append(f"- 用了 {stats['machines']} 台机器同时生成；新生成 {stats.get('fresh', 0)} 句，平均每句 "
                 f"{stats.get('minutes_per_sentence') or '—'} 分钟（实测）")
    if links:
        L += ["", "## 下载", ""] + [f"- [{k}]({v})" for k, v in links.items()]
    if res.variants:
        L += ["", f"## 输出版本（共 {len(res.variants)} 个）", ""]
        for v in res.variants:
            pct = v.get("pct")
            tag_note = "（推荐，最终版本就是它）" if v.get("final") else ("（可选润色，不替换原声）" if v.get("beauty") else "")
            L.append(f"- {v.get('name')}：像你本人 {'—' if pct is None else f'{pct:.1f}%'}{tag_note}")
    head, rows = wf.narration_table(res.segments)
    L += ["", "## 每一句", "", "| " + " | ".join(head) + " |", "|" + "---|" * len(head)]
    for r in rows:
        L.append("| " + " | ".join(str(x).replace("|", "／").replace("\n", " ") for x in r) + " |")
    if res.notes:
        L += ["", "## 小结", ""] + [f"- {n}" for n in res.notes[:30]]
    if res.warnings:
        L += ["", "## 提醒", ""] + [f"- {w}" for w in res.warnings[:50]]
    L += ["", f"> {HONEST_NOTE}", ""]
    return "\n".join(L)


def ensure_expected_artifacts(art: Path, expected: Sequence[str], refetch: bool = True) -> None:
    """下载下来的分片里有没有整份没下来的（actions/download-artifact 有时会静默漏掉）：漏了的按名字用 gh 补下一次。"""
    if not refetch or not expected:
        return
    have = {info.get("artifact") for _f, info in load_shard_outputs(art) if info.get("artifact")}
    for name in expected:
        if name and name not in have:
            log(f"没找到 {name}（可能下载漏了），用 gh 补下一次")
            refetch_artifact(name, Path(art) / name)


def run_assemble(cfg: Any, script: Path, script_rel: str, texts: Sequence[str], art: Path, deadline: float,
                 settings: Dict[str, Any], old_cache: Optional[Path] = None, save_cache: Optional[Path] = None,
                 refetch: bool = True, reserve_min: float = 30.0,
                 expected_artifacts: Sequence[str] = ()) -> Dict[str, Any]:
    """合成那台机器：合并各台的缓存（核对全不全、键对不对）→ 还没生成的句子时间够就自己生成，不够就停下说清楚 →
    调用 workflows.run_narrate（和网页、命令行完全一样）→ 报告。"""
    from voicetwin import workflows as wf
    from voicetwin.synth.engine import Narrator
    from voicetwin.utils.log import setup_logging
    from voicetwin.utils.progress import TaskCancelled, clear_cancel

    setup_logging()
    project, backend = open_voice(cfg)
    out: Dict[str, Any] = {"ok": False}
    if old_cache:
        out["old_cache_files"] = copy_cache_tree(Path(old_cache) / "segments", project.cache_dir / "segments")
    ensure_expected_artifacts(art, expected_artifacts, refetch=refetch)
    shards = load_shard_outputs(art)
    for i, (folder, info) in enumerate(shards):
        problems = verify_shard_dir(folder, info)
        if problems and refetch and info.get("artifact"):
            log(f"{info['artifact']} 下载得不全（{problems[0]}），重新下载")
            for _ in range(3):
                if refetch_artifact(info["artifact"], folder):
                    info2 = read_json(folder / "done.json", info) or info
                    problems = verify_shard_dir(folder, info2)
                    if not problems:
                        shards[i] = (folder, info2)
                        break
        if problems:
            raise SystemExit(f"{folder.name} 交上来的文件不全：" + "；".join(problems[:5]))
    merged = merge_shards(shards, project.cache_dir)
    out["merged_files"] = merged["files"]
    narrator = make_narrator(Narrator, cfg, project, backend)
    problems = check_ready(cfg, project, backend, narrator.judge)
    if problems:
        raise SystemExit("声音包还原以后不能直接用：\n" + "\n".join(problems))
    segments = narrator._segments(script)
    if [s.text for s in segments] != list(texts):
        raise SystemExit("合成这台机器切出来的句子和 plan 不一样，停下")
    plans = prepare_plans(narrator, segments)
    bad_keys = [i for i, k in merged["keys"].items() if i < len(plans) and plans[i].key != k]
    if bad_keys:
        raise SystemExit(f"第 {'、'.join(str(i + 1) for i in bad_keys[:10])} 句：生成那台机器算的缓存键和这台算的不一样"
                         "（声音包、设置或程序不一样？），不能直接用，停下")
    status = sentence_status(narrator, plans)
    todo = [i for i, s in enumerate(status) if s in ("missing", "unchecked")]
    out["status"] = {k: status.count(k) for k in ("ready", "rerank", "unchecked", "missing")}
    secs = [float(v) for _f, info in shards for v in (info.get("fresh_seconds") or {}).values()]
    per = statistics.median(secs) if secs else 30 * 60.0
    out["seconds_per_sentence"] = round(per, 1) if secs else None
    if save_cache:
        collect_used_cache(project.cache_dir, plans, save_cache)
    try:
        backend.stop()
    except Exception:  # noqa: BLE001
        pass
    if todo:
        need = per * len(todo)
        left = deadline - time.time() - reserve_min * 60
        log(f"还有 {len(todo)} 句没生成好（第 {'、'.join(str(i + 1) for i in todo[:20])} 句），每句实测大约 {per / 60:.0f} 分钟")
        if need > left:
            out["missing"] = todo
            raise SystemExit(f"还有 {len(todo)} 句没生成好，这台机器剩下的时间不够（大约要 {need / 60:.0f} 分钟）。"
                             "做好的句子已经存进 GitHub 的缓存：在讲稿最后加一个空行再提交，就会接着生成剩下的句子")
    t0 = time.time()
    guard = _Watchdog(deadline) if todo else None
    clear_cancel()
    if guard is not None:
        guard.start()
    try:
        res = wf.run_narrate(cfg, VOICE, str(script), progress=_progress_logger())
    except TaskCancelled:
        if save_cache:
            collect_used_cache(project.cache_dir, plans, save_cache)
        raise SystemExit("合成这台机器补生成剩下的句子时时间到了。做好的句子已经存进 GitHub 的缓存："
                         "在讲稿最后加一个空行再提交，就会接着生成剩下的句子")
    finally:
        if guard is not None:
            guard.halt.set()
        clear_cancel()
    out["narrate_seconds"] = round(time.time() - t0, 1)
    report = read_json(res.report_path, {}) or {}
    if save_cache:   # 整篇再挑一遍换过的句子写回了同一个缓存文件；去杂音版本也在旁边：再存一遍
        collect_used_cache(project.cache_dir, plans, save_cache)
    fresh = [float(v) for _f, info in shards for v in (info.get("fresh_seconds") or {}).values()]
    stats = {"settings": settings, "machines": len({(i.get("wave"), i.get("shard")) for _f, i in shards}),
             "fresh": len(fresh), "minutes_per_sentence": round(statistics.mean(fresh) / 60, 1) if fresh else None}
    out.update(ok=True, result=res, report=report, stats=stats, generated_here=len(todo))
    return out


# ============================================================================ 命令行
def cmd_publish_request(a: argparse.Namespace) -> int:
    p = ROOT / PUBLISH_FILE
    opt = parse_publish_options(p.read_text(encoding="utf-8") if p.exists() else "")
    if not opt["run"]:
        log(f"{PUBLISH_FILE} 里没有训练实测那一次运行的编号，这次什么都不做")
    gh_output("run", opt["run"])
    gh_output("cand", opt["cand"])
    gh_output("skip_calib", "true" if opt["skip_calib"] else "false")
    return 0


def cmd_rank_zh(a: argparse.Namespace) -> int:
    results = read_json(Path(a.results), None)
    if not isinstance(results, dict):
        raise SystemExit(f"读不了训练实测的结果 {a.results}")
    cand_dir = Path(a.results).parent / "逐个候选"
    sys.stdout.write(rank_zh_markdown(results, cand_dir=cand_dir))
    return 0


def cmd_fetch_run(a: argparse.Namespace) -> int:
    """下载 train-real 那一次运行打包好的模型（models-warm）并核对；不全就重新下载。"""
    te = train_exp()
    dest = Path(a.dir)
    for i in range(4):
        shutil.rmtree(dest, ignore_errors=True)
        dest.mkdir(parents=True)
        r = _gh(["run", "download", str(a.run), "-R", _repo(), "-n", a.name, "-D", str(dest)], check=False)
        if r.returncode == 0:
            _parts, _man, problems = te.verify_pack(dest)
            if not problems:
                log(f"{a.name} 下载完整")
                return 0
            log(f"{a.name} 下载得不全：" + "；".join(problems))
        time.sleep(30 * (i + 1))
    raise SystemExit(f"{a.name} 下载了 4 次还是不全（Artifacts 只保留 10 天：过期了要重新跑训练实测的打分）")


def cmd_calib_plan(a: argparse.Namespace) -> int:
    te = train_exp()
    if a.restore:
        te.unpack(Path(a.restore), drop=True)
    layout = gh_layout() if not a.work else {"work": Path(a.work), "gsv": Path(a.gsv) if a.gsv else None, "sv": Path(a.sv_dir)}
    results_path = Path(a.results)
    results = read_json(results_path, None)
    if not isinstance(results, dict):
        raise SystemExit(f"读不了训练实测的结果 {results_path}")
    cand_dir = results_path.parent / "逐个候选"
    cand, row = pick_candidate(results, a.cand, cand_dir=cand_dir)
    cand_result = (read_json(cand_dir / f"{cand.id}.json", {}) or {}).get("result")
    settings = load_settings()
    extra = json.loads(a.extra_config) if a.extra_config else {}
    cfg = job_cfg(layout["work"] / "workspace", layout["gsv"], layout["sv"], {"cfg_rate": cand.cfg, "extra_config": extra},
                  settings, port=a.port)
    source = {"train_run": a.run, "results_made": results.get("made"), "rank_notes": (results.get("ranking") or {}).get("notes"),
              "row_pct": (row or {}).get("像你本人%"), "select_mode": "zh" if _is_zh_alias(a.cand or "") else ("override" if a.cand else "overall")}
    skip = str(a.skip_calib).strip().lower() in ("true", "1", "yes", "on")
    got = calib_plan_core(cfg, cand, row, cand_result, Path(a.pack_out), Path(a.plan_out), layout, settings, source,
                          skip_calib=skip, extra_config=extra)
    plan = got["plan"]
    matrix = [{"shard": k, "n": len(s)} for k, s in enumerate(plan.get("shards") or [])]
    gh_output("has_calib", "true" if plan.get("has_calib") and matrix else "false")
    gh_output("matrix", json.dumps({"include": matrix}, ensure_ascii=False))
    gh_output("ckey", str(plan.get("ckey") or ""))
    return 0


def cmd_calib_run(a: argparse.Namespace) -> int:
    plan = read_json(Path(a.plan), {}) or {}
    settings = load_settings()
    if a.wave == 1:
        keys = (plan.get("shards") or [])[a.shard]
    else:
        left = read_json(Path(a.leftover), {}) or {}
        keys = (left.get("shards") or [])[a.shard]
    since = float(a.since or time.time())
    budget = float(a.budget_min) if a.budget_min else float(settings.get("synth_budget_min") or 300)
    deadline = since + budget * 60.0
    layout = gh_layout() if not a.work else {"work": Path(a.work), "gsv": Path(a.gsv) if a.gsv else None, "sv": Path(a.sv_dir)}
    pack_dir = Path(a.pack_dir)
    if not a.no_restore:
        man = fetch_run_pack("base-pack", pack_dir)
        restore_pack(pack_dir, layout_roots(layout))
    else:
        man = read_json(pack_dir / PACK_JSON, {}) or {}
    cfg = job_cfg(layout["work"] / "workspace", layout["gsv"], layout["sv"], man, settings, port=a.port)
    info: Dict[str, Any] = {"kind": "gh_calib", "shard": a.shard, "wave": a.wave,
                            "artifact": f"cshard{a.wave}-{a.shard}", "setup_seconds": round(time.time() - since, 1)}
    run_calib_shard(cfg, plan, keys, Path(a.out), deadline, info,
                    old_cache=Path(a.old_cache) if a.old_cache and Path(a.old_cache).is_dir() else None)
    log(f"校准分片 {info['artifact']} 完成 {len(info['done'])}/{len(keys)} 项"
        + (f"；跳过 {len(info['skipped'])} 项" if info["skipped"] else ""))
    return 0


def cmd_calib_leftover(a: argparse.Namespace) -> int:
    plan = read_json(Path(a.plan), {}) or {}
    expected = [f"cshard1-{k}" for k in range(len(plan.get("shards") or []))]
    ensure_expected_calib_artifacts(Path(a.art), expected, refetch=True)
    shards = load_calib_outputs(Path(a.art))
    valid_shards: List[Tuple[Path, Dict[str, Any]]] = []
    for folder, info in shards:
        problems = verify_calib_dir(folder, info)
        if problems and info.get("artifact"):
            log(f"校准分片 {info['artifact']} 下载得不全（{problems[0]}），重新下载")
            for _ in range(3):
                if refetch_artifact(info["artifact"], folder):
                    info2 = read_json(folder / "calib_done.json", info) or info
                    problems = verify_calib_dir(folder, info2)
                    if not problems:
                        info = info2
                        break
        if not problems:
            valid_shards.append((folder, info))
        else:
            log(f"校准分片 {folder.name} 核对未通过（{problems[0]}），它负责的任务放进第二轮重做")
    settings = load_settings()
    left = calib_leftovers(plan, valid_shards, int(settings.get("max_jobs") or 20),
                           old_cache=Path(a.old_cache) if a.old_cache and Path(a.old_cache).is_dir() else None)
    write_json(Path(a.out) / "calib-leftover.json", left)
    matrix = [{"shard": k, "n": len(s)} for k, s in enumerate(left.get("shards") or [])]
    if left.get("todo"):
        log(f"第一轮校准后还剩 {len(left['todo'])} 项，第二轮分给 {len(matrix)} 台机器")
    else:
        log("第一轮校准已全部完成，不需要第二轮")
    gh_output("matrix", json.dumps({"include": matrix}, ensure_ascii=False))
    gh_output("has", "true" if matrix else "false")
    return 0


def cmd_publish_finalize(a: argparse.Namespace) -> int:
    plan = read_json(Path(a.plan), {}) or {}
    settings = load_settings()
    since = float(a.since or time.time())
    deadline = since + float(a.budget_min or 300) * 60.0
    layout = gh_layout() if not a.work else {"work": Path(a.work), "gsv": Path(a.gsv) if a.gsv else None, "sv": Path(a.sv_dir)}
    pack_dir = Path(a.pack_dir)
    if not a.no_restore:
        man = fetch_run_pack("base-pack", pack_dir)
        restore_pack(pack_dir, layout_roots(layout))
    else:
        man = read_json(pack_dir / PACK_JSON, {}) or {}
    cfg = job_cfg(layout["work"] / "workspace", layout["gsv"], layout["sv"], man, settings, port=a.port)
    expected = [f"cshard1-{k}" for k in range(len(plan.get("shards") or []))]
    if a.leftover and Path(a.leftover).is_file():
        left = read_json(Path(a.leftover), {}) or {}
        expected += [f"cshard2-{k}" for k in range(len(left.get("shards") or []))]
    final_man = finalize_publish_core(
        cfg, plan, Path(a.art) if a.art else None, Path(a.out), layout, settings, deadline,
        old_cache=Path(a.old_cache) if a.old_cache and Path(a.old_cache).is_dir() else None,
        save_cache=Path(a.save_cache) if a.save_cache else None,
        self_check=not a.no_self_check, expected_artifacts=expected,
    )
    log(f"最终声音包完成：{final_man.get('candidate')}，{final_man['bytes'] / 1e9:.2f} GB，校准={final_man.get('calibration')}")
    return 0


def cmd_publish(a: argparse.Namespace) -> int:
    te = train_exp()
    if a.restore:
        te.unpack(Path(a.restore), drop=True)
    layout = gh_layout() if not a.work else {"work": Path(a.work), "gsv": Path(a.gsv) if a.gsv else None, "sv": Path(a.sv_dir)}
    results_path = Path(a.results)
    results = read_json(results_path, None)
    if not isinstance(results, dict):
        raise SystemExit(f"读不了训练实测的结果 {results_path}")
    cand_dir = results_path.parent / "逐个候选"
    cand, row = pick_candidate(results, a.cand, cand_dir=cand_dir)
    cand_result = (read_json(cand_dir / f"{cand.id}.json", {}) or {}).get("result")
    settings = load_settings()
    extra = json.loads(a.extra_config) if a.extra_config else {}
    cfg = job_cfg(layout["work"] / "workspace", layout["gsv"], layout["sv"], {"cfg_rate": cand.cfg, "extra_config": extra},
                  settings, port=a.port)
    source = {"train_run": a.run, "results_made": results.get("made"), "rank_notes": (results.get("ranking") or {}).get("notes"),
              "row_pct": (row or {}).get("像你本人%")}
    man = publish_core(cfg, cand, row, cand_result, Path(a.out), layout, settings, source, extra_config=extra,
                       self_check=not a.no_self_check)
    log(f"选定：{cand.spec}，声音包 {man['bytes'] / 1e9:.2f} GB")
    return 0


def cmd_release_pack(a: argparse.Namespace) -> int:
    """把声音包发布成 Release（voice-model-<n>，第一个还没用过的号码：不覆盖、不删除已经发布的），记下现在用哪个。"""
    folder = Path(a.pack)
    man, parts, problems = check_parts(folder)
    if problems:
        raise SystemExit("声音包不全：" + "；".join(problems))
    n = 1
    while _gh(["release", "view", f"{TAG_PREFIX}{n}", "-R", _repo()], check=False).returncode == 0:
        n += 1
    tag = f"{TAG_PREFIX}{n}"
    notes = folder / "notes.md"
    sel = man.get("selected") or {}
    cal = man.get("calibration") or {}
    cal_lines = []
    if cal.get("calibrated"):
        cal_lines.append(
            f"- 「一模一样」完整校准（GitHub 并行实测）：语速 {cal.get('speed') or '不调'}；"
            f"排序权重 {'已采用实测校准（' + str(cal.get('weights_version')) + '）' if cal.get('weights_adopted') else '保持默认'}；"
            f"已试听参考录音 {cal.get('audition_refs', 0)} 条（版本 {cal.get('ref_prior_version') or '—'}）"
        )
    else:
        cal_lines.append(f"- 语速：{man.get('speed') or '不调'}（本次跳过了参考录音试听与排序权重校准）")
    if cal.get("beautify_s_star") is not None:
        cal_lines.append(f"- 轻度美化一次性校准：s* = {cal.get('beautify_s_star')}")
    notes.write_text("\n".join([
        f"# 老师的声音模型（GitHub 上生成讲课音频用）：{tag}", "",
        "老师决定：训练好的声音模型可以公开放在这里，不加密（2026-12-11）。",
        f"- 选定的模型：{man.get('candidate')}（音色 {Path(str(sel.get('sovits'))).name}，语气 {Path(str(sel.get('gpt'))).name}），"
        f"cfg_rate {'auto（官方默认）' if man.get('cfg_rate') is None else man.get('cfg_rate')}；"
        f"来自训练实测第 {((man.get('source') or {}).get('train_run'))} 次运行的实测排名",
        *cal_lines,
        f"- 一共 {len(parts)} 份、{man.get('bytes', 0) / 1e9:.2f} GB；每一份的 sha256 在 SHA256SUMS.txt 和 {PACK_JSON} 里",
        "- 里面是：声音分身这个声音的文件夹（素材片段、原始录音、参考录音库、说话习惯、声纹校准、轻度美化校准、models.json）、"
        "选定的两个模型文件、打分用的声纹模型",
        "- 用法：见仓库里的 research/GitHub生成/说明.md（把讲稿放进 讲稿/ 文件夹提交，GitHub 会自动生成）", ""]),
        encoding="utf-8")
    files = [str(p) for p in parts] + [str(folder / PACK_JSON), str(folder / "SHA256SUMS.txt")]
    ok = False
    for i in range(3):
        if _gh(["release", "view", tag, "-R", _repo()], check=False).returncode == 0:
            r = _gh(["release", "upload", tag, *files, "-R", _repo(), "--clobber"], check=False)
        else:
            r = _gh(["release", "create", tag, *files, "-R", _repo(), "--title", f"老师的声音模型 {tag}",
                     "--notes-file", str(notes), "--prerelease", "--target", os.environ.get("GITHUB_SHA", "HEAD")],
                    check=False)
        if r.returncode == 0:
            ok = True
            break
        time.sleep(20 * (i + 1))
    if not ok:
        raise SystemExit(f"发布声音模型 Release（{tag}）试了 3 次还是没成功")
    write_json(ROOT / CURRENT_FILE, {"tag": tag, "made": man.get("made"), "candidate": man.get("candidate"),
                                     "cfg_rate": man.get("cfg_rate"), "bytes": man.get("bytes"), "parts": len(parts),
                                     "train_run": (man.get("source") or {}).get("train_run"),
                                     "calibration": cal})
    gh_output("tag", tag)
    return 0


def cmd_restore(a: argparse.Namespace) -> int:
    layout = gh_layout()
    folder = Path(a.pack_dir)
    if a.tag:
        fetch_voice_pack(a.tag, folder)
    restore_pack(folder, layout_roots(layout))
    return 0


def cmd_plan(a: argparse.Namespace) -> int:
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    scripts = changed_scripts(os.environ.get("BEFORE", ""), os.environ.get("AFTER", ""), os.environ.get("SCRIPTS", a.scripts))
    settings = load_settings()
    plan: Dict[str, Any] = {"kind": "gh_plan", "made": time.strftime("%Y-%m-%d %H:%M:%S"), "settings": settings, "scripts": {}}
    matrix, scripts_m = [], []
    if not scripts:
        log("这次没有要生成的讲稿（讲稿/ 里没有新加或改过的 txt / md / docx / srt）")
    else:
        tag = a.tag or current_tag()
        pack = fetch_pack_json(tag, out / "pack")
        plan["tag"] = tag
        sids = []
        for k, rel in enumerate(scripts, 1):
            segs = parse_with_pack(pack, settings, ROOT / rel, out / f"tmp{k}")
            if not segs:
                log(f"{rel}：没有可以朗读的内容，跳过")
                continue
            sid = f"s{k}"
            texts = [s.text for s in segs]
            sids.append((sid, rel, texts))
        alloc = split_jobs([sum(script_cost(t) for t in texts) for _, _, texts in sids], settings["max_jobs"])
        for (sid, rel, texts), n_jobs in zip(sids, alloc):
            shards = assign_shards(texts, n_jobs)
            ckey = hashlib.sha1(f"{tag}|{rel}".encode("utf-8")).hexdigest()[:16]
            plan["scripts"][sid] = {"path": rel, "texts": texts, "shards": shards, "ckey": ckey}
            for k, idx in enumerate(shards):
                matrix.append({"sid": sid, "shard": k, "ckey": ckey, "n": len(idx)})
            scripts_m.append({"sid": sid, "ckey": ckey})
            est = estimate_minutes(texts, settings, len(shards))
            plan["scripts"][sid]["estimate"] = est
            log(f"{rel}：{len(texts)} 句，分给 {len(shards)} 台机器；估计（还没实测）每台生成 {est['per_machine_min'][0]}~"
                f"{est['per_machine_min'][1]} 分钟")
    write_json(out / "plan.json", plan)
    gh_output("matrix", json.dumps({"include": matrix}, ensure_ascii=False))
    gh_output("scripts", json.dumps({"include": scripts_m}, ensure_ascii=False))
    gh_output("has", "true" if matrix else "false")
    return 0


#: 估计用（还没实测）：GitHub 的处理器上 V5 生成一个版本，每个音节大约 6~15 秒，每个版本另外约 20 秒（打分、识别校验）。
#: 依据：research/gsv_v4_v5/真实V5实测（快速档，每句 1 个版本）17 个字的句子约 6 分钟（含第一次加载）、40 个字约 10 分钟、
#: 短英文句子约 2 分钟；挑模型试听时每句约 5~6 分钟。第一次真的生成以后，结果里写实测的速度。
EST_SEC_PER_SYL = (6.0, 15.0)
EST_SEC_PER_VERSION = 20.0


def estimate_minutes(texts: Sequence[str], settings: Dict[str, Any], machines: int) -> Dict[str, Any]:
    from voicetwin.utils.textutil import syllable_count

    syl = sum(syllable_count(t) for t in texts)
    lo = (syl * EST_SEC_PER_SYL[0] + EST_SEC_PER_VERSION * len(texts)) * settings["min_candidates"] / 60.0
    hi = (syl * EST_SEC_PER_SYL[1] + EST_SEC_PER_VERSION * len(texts)) * settings["max_candidates"] / 60.0
    m = max(1, machines)
    return {"syllables": syl, "machine_min": [round(lo), round(hi)],
            "per_machine_min": [round(lo / m), round(hi / m)], "machines": m, "measured": False}


def _plan_entry(plan: Dict[str, Any], sid: str) -> Dict[str, Any]:
    ent = (plan.get("scripts") or {}).get(sid)
    if not ent:
        raise SystemExit(f"plan 里没有 {sid}")
    return ent


def _pack_and_cfg(a: argparse.Namespace, settings: Dict[str, Any]) -> Tuple[Dict[str, Any], Any]:
    layout = gh_layout() if not a.work else {"work": Path(a.work), "gsv": Path(a.gsv) if a.gsv else None, "sv": Path(a.sv_dir)}
    if a.pack_dir and not a.no_restore:
        man = fetch_voice_pack(a.tag, Path(a.pack_dir)) if a.tag else check_parts(Path(a.pack_dir))[0]
        restore_pack(Path(a.pack_dir), layout_roots(layout))
    else:
        man = read_json(Path(a.pack_dir) / PACK_JSON, {}) if a.pack_dir else {}
    return man, job_cfg(layout["work"] / "workspace", layout["gsv"], layout["sv"], man, settings, port=a.port)


def cmd_synth(a: argparse.Namespace) -> int:
    plan = read_json(Path(a.plan), {}) or {}
    ent = _plan_entry(plan, a.sid)
    settings = plan.get("settings") or load_settings()
    if a.wave == 1:
        indices = ent["shards"][a.shard]
    else:
        left = read_json(Path(a.leftover), {}) or {}
        indices = ((left.get("scripts") or {}).get(a.sid) or {}).get("shards", [])[a.shard]
    since = float(a.since or time.time())
    budget = float(a.budget_min) if a.budget_min else float(settings.get("synth_budget_min") or 300)
    deadline = since + budget * 60.0
    out = Path(a.out)
    info: Dict[str, Any] = {"kind": "gh_synth", "sid": a.sid, "shard": a.shard, "wave": a.wave,
                            "artifact": f"synth{a.wave}-{a.sid}-{a.shard}", "setup_seconds": round(time.time() - since, 1)}
    if not a.tag:
        a.tag = plan.get("tag", "")
    _man, cfg = _pack_and_cfg(a, settings)
    info["restored_at"] = round(time.time() - since, 1)
    run_shard(cfg, ROOT / ent["path"], indices, ent["texts"], out, deadline, info,
              old_cache=Path(a.old_cache) if a.old_cache and Path(a.old_cache).is_dir() else None)
    log(f"这台机器做完了 {len(info['done'])}/{len(indices)} 句" + (f"；没做的：{len(info['skipped'])} 句" if info["skipped"] else ""))
    return 0


def leftovers(plan: Dict[str, Any], shards: List[Tuple[Path, Dict[str, Any]]], max_jobs: int) -> Dict[str, Any]:
    """第一轮没做完的句子（没交结果的机器按一句都没做算），重新分给几台机器。"""
    done: Dict[str, set] = {}
    for _f, info in shards:
        done.setdefault(str(info.get("sid")), set()).update(int(i) for i in info.get("done") or [])
    out: Dict[str, Any] = {"kind": "gh_leftover", "scripts": {}}
    todo = {sid: [i for i in range(len(ent["texts"])) if i not in done.get(sid, set())]
            for sid, ent in (plan.get("scripts") or {}).items()}
    todo = {sid: idx for sid, idx in todo.items() if idx}
    alloc = split_jobs([sum(script_cost(plan["scripts"][sid]["texts"][i]) for i in idx) for sid, idx in todo.items()],
                       max_jobs)
    for (sid, idx), n in zip(todo.items(), alloc):
        texts = plan["scripts"][sid]["texts"]
        sub = assign_shards([texts[i] for i in idx], n)
        out["scripts"][sid] = {"shards": [[idx[j] for j in s] for s in sub], "todo": idx}
    return out


def cmd_leftover(a: argparse.Namespace) -> int:
    plan = read_json(Path(a.plan), {}) or {}
    expected = [f"synth1-{sid}-{k}" for sid, ent in (plan.get("scripts") or {}).items()
                for k in range(len(ent.get("shards") or []))]
    ensure_expected_artifacts(Path(a.art), expected, refetch=True)
    shards = load_shard_outputs(Path(a.art))
    left = leftovers(plan, shards, int((plan.get("settings") or {}).get("max_jobs") or 20))
    write_json(Path(a.out) / "leftover.json", left)
    matrix = [{"sid": sid, "shard": k, "ckey": plan["scripts"][sid]["ckey"], "n": len(s)}
              for sid, ent in left["scripts"].items() for k, s in enumerate(ent["shards"])]
    for sid, ent in left["scripts"].items():
        log(f"{sid}：第一轮还有 {len(ent['todo'])} 句没做完，第二轮分给 {len(ent['shards'])} 台机器")
    gh_output("matrix", json.dumps({"include": matrix}, ensure_ascii=False))
    gh_output("has", "true" if matrix else "false")
    return 0


def cmd_assemble(a: argparse.Namespace) -> int:
    plan = read_json(Path(a.plan), {}) or {}
    ent = _plan_entry(plan, a.sid)
    settings = plan.get("settings") or load_settings()
    since = float(a.since or time.time())
    deadline = since + float(a.budget_min or 320) * 60.0
    if not a.tag:
        a.tag = plan.get("tag", "")
    _man, cfg = _pack_and_cfg(a, settings)
    script = ROOT / ent["path"]
    stem = script.stem
    stamp = time.strftime("%Y%m%d_%H%M")
    res_dir = Path(a.out)
    res_dir.mkdir(parents=True, exist_ok=True)
    md_path = ROOT / RESULTS_DIR / f"{stem}_{stamp}.md"
    meta = {"sid": a.sid, "script": ent["path"], "stem": stem, "stamp": stamp, "summary": str(md_path)}
    expected = [f"synth1-{a.sid}-{k}" for k in range(len(ent.get("shards") or []))]
    if a.leftover and Path(a.leftover).is_file():
        left = read_json(Path(a.leftover), {}) or {}
        l_shards = ((left.get("scripts") or {}).get(a.sid) or {}).get("shards") or []
        expected += [f"synth2-{a.sid}-{k}" for k in range(len(l_shards))]
    try:
        got = run_assemble(cfg, script, ent["path"], ent["texts"], Path(a.art), deadline, settings,
                           old_cache=Path(a.old_cache) if a.old_cache and Path(a.old_cache).is_dir() else None,
                           save_cache=Path(a.save_cache) if a.save_cache else None,
                           expected_artifacts=expected)
    except BaseException as exc:  # noqa: B036 - 写一份中文的失败小结再报错
        why = str(exc) if isinstance(exc, SystemExit) else f"{type(exc).__name__}: {exc}"
        md_path.parent.mkdir(parents=True, exist_ok=True)
        md_path.write_text(f"# 讲课音频：{stem}（没有生成成功）\n\n- 讲稿：`{ent['path']}`\n- 原因：{why}\n"
                           f"- 详细过程在 GitHub 上这次运行的记录里（assemble 那一步）\n", encoding="utf-8")
        write_json(res_dir / "result.json", dict(meta, ok=False, why=why, trace=traceback.format_exc()[-4000:]))
        raise
    res = got["result"]
    files = {"final": res.audio_path, "srt": res.srt_path, "report": res.report_path}
    for v in res.variants or []:
        files["version-" + ("A" if v.get("name") == "未去杂音" else "B" if v.get("name") == "去杂音" else "C")] = Path(v["path"])
    copied: Dict[str, str] = {}
    for key, p in files.items():
        if p and Path(p).exists():
            dst = res_dir / "files" / Path(p).name
            dst.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(p, dst)
            copied[key] = dst.name
    repo = _repo()
    tag = f"narration-{stamp.replace('_', '-')}-{os.environ.get('GITHUB_RUN_ID', 'local')}-{a.sid}"
    assets = asset_names(copied)
    base = f"https://github.com/{repo}/releases/download/{tag}"
    links = {label: f"{base}/{assets[key]}" for key, label in ASSET_LABELS.items() if key in assets}
    links["全部文件（原来的中文文件名，zip）"] = f"{base}/all-files.zip"
    md = summary_markdown(stem, ent["path"], res, got["report"], got["stats"], links)
    md_path.parent.mkdir(parents=True, exist_ok=True)
    md_path.write_text(md, encoding="utf-8")
    shutil.copy2(md_path, res_dir / "summary.md")
    write_json(res_dir / "result.json", dict(meta, ok=True, tag=tag, files=copied, assets=assets, links=links,
                                             overall_pct=res.overall_pct, duration=res.duration,
                                             status=got.get("status"), generated_here=got.get("generated_here"),
                                             stats=got["stats"]))
    log(f"生成好了：{res.audio_path.name}，{res.duration / 60:.1f} 分钟，像你本人 {res.overall_pct}")
    return 0


#: Release 上的文件名只用英文字母（GitHub 会把中文文件名改掉）；原来的中文文件名在 all-files.zip 里
ASSET_LABELS = {"final": "讲课音频（最终版本，wav）", "srt": "字幕（srt）", "version-A": "版本 A：未去杂音（wav）",
                "version-B": "版本 B：去杂音（wav）", "version-C": "版本 C：轻度美化（wav）", "report": "逐句结果报告（json）"}
_ASSET_FILE = {"final": "lecture.wav", "srt": "lecture.srt", "version-A": "lecture-A-raw.wav",
               "version-B": "lecture-B-denoised.wav", "version-C": "lecture-C-beautified.wav", "report": "report.json"}


def asset_names(copied: Dict[str, str]) -> Dict[str, str]:
    return {k: _ASSET_FILE[k] for k in copied if k in _ASSET_FILE}


def cmd_release(a: argparse.Namespace) -> int:
    """生成好的讲课音频发布成 Release（预发布，不会变成程序的「最新版本」）。"""
    import zipfile

    res_dir = Path(a.result)
    meta = read_json(res_dir / "result.json", {}) or {}
    if not meta.get("ok"):
        log("这次没有生成成功，不发布")
        return 0
    up = res_dir / "upload"
    shutil.rmtree(up, ignore_errors=True)
    up.mkdir(parents=True)
    for key, name in (meta.get("files") or {}).items():
        if key in _ASSET_FILE:
            shutil.copy2(res_dir / "files" / name, up / _ASSET_FILE[key])
    with zipfile.ZipFile(up / "all-files.zip", "w", compression=zipfile.ZIP_STORED) as z:
        for p in sorted((res_dir / "files").iterdir()):
            z.write(p, p.name)
        z.write(res_dir / "summary.md", f"{meta['stem']}_结果小结.md")
    shutil.copy2(res_dir / "summary.md", up / "summary.md")
    notes = (res_dir / "summary.md").read_text(encoding="utf-8")[:120000]
    (res_dir / "notes.md").write_text(notes, encoding="utf-8")
    files = [str(p) for p in sorted(up.iterdir())]
    ok = False
    for i in range(3):
        if _gh(["release", "view", meta["tag"], "-R", _repo()], check=False).returncode == 0:
            r = _gh(["release", "upload", meta["tag"], *files, "-R", _repo(), "--clobber"], check=False)
        else:
            r = _gh(["release", "create", meta["tag"], *files, "-R", _repo(),
                     "--title", f"讲课音频：{meta['stem']}（{meta['stamp']}）", "--notes-file", str(res_dir / "notes.md"),
                     "--prerelease", "--target", os.environ.get("GITHUB_SHA", "HEAD")], check=False)
        if r.returncode == 0:
            ok = True
            break
        time.sleep(20 * (i + 1))
    if not ok:
        md_path = Path(meta.get("summary") or "")
        if md_path.is_file():
            note = (f"\n> ⚠️ 这次发布到 Release（`{meta['tag']}`）没成功，上面的下载链接暂时打不开；"
                    f"生成好的音频在 GitHub 运行记录的 Artifacts（`result-{meta.get('sid', 's1')}`，保留 30 天）里。\n")
            md_path.write_text(md_path.read_text(encoding="utf-8") + note, encoding="utf-8")
        raise SystemExit(f"发布讲课音频到 Release（{meta['tag']}）试了 3 次还是没成功")
    return 0


def cmd_check(a: argparse.Namespace) -> int:
    settings = load_settings()
    _man, cfg = _pack_and_cfg(a, settings)
    project, backend = open_voice(cfg)
    problems = check_ready(cfg, project, backend)
    for p in problems:
        log("问题：" + p)
    log("可以直接生成" if not problems else "不能直接生成")
    return 1 if problems else 0


# ============================================================================ 工作流（生成 YAML）
def _setup(env: str, depth0: bool = False, docx: bool = False) -> List[str]:
    out = ["    steps:", "      - run: echo \"T0=$(date +%s)\" >> \"$GITHUB_ENV\"", "      - uses: actions/checkout@v4"]
    if depth0:
        out += ["        with:", "          fetch-depth: 0"]
    out += ["      - uses: actions/setup-python@v5", "        with:", "          python-version: \"3.12\"",
            f"      - run: bash \"$CI_SH\" {env}"]
    if docx:
        # 讲稿支持 .docx（ci.sh 不装 python-docx，这里补装；gsv-env 带上整合包的版本限制，不改原有依赖）
        con = "-c tests/constraints-gsv-v5.txt " if env.startswith("gsv-env") else ""
        out.append(f"      - run: python -m pip install -q {con}python-docx")
    return out


def _upload(name: str, path: str, cond: str = "always()", days: int = 7) -> List[str]:
    out = ["      - uses: actions/upload-artifact@v4"]
    if cond:
        out.append(f"        if: {cond}")
    return out + ["        with:", f"          name: {name}", f"          path: {path}", f"          retention-days: {days}",
                  "          overwrite: true", "          if-no-files-found: ignore"]


def _download(name: str = "", pattern: str = "", path: str = "") -> List[str]:
    out = ["      - uses: actions/download-artifact@v4", "        continue-on-error: true", "        with:"]
    out += [f"          name: {name}"] if name else [f"          pattern: {pattern}"]
    return out + [f"          path: {path}"]


def _restore_cache() -> List[str]:
    # 同一份讲稿以前生成过的逐句缓存（GitHub 的缓存，最多 10 GB、7 天不用会被删）：改了几句再生成时，没改的句子直接用
    return ["      - uses: actions/cache/restore@v4", "        continue-on-error: true", "        with:",
            "          path: /mnt/w/oldcache", "          key: narr-${{ matrix.ckey }}-none",
            "          restore-keys: narr-${{ matrix.ckey }}-"]


def _synth_job(wave: int) -> List[str]:
    src = "needs.plan.outputs" if wave == 1 else "needs.plan2.outputs"
    L = [f"  synth{wave}:", "    needs: plan" if wave == 1 else "    needs: [plan, plan2]",
         f"    if: ${{{{ !cancelled() && {src}.has == 'true' }}}}",
         "    runs-on: ubuntu-latest", "    timeout-minutes: 355", "    strategy:", "      fail-fast: false",
         "      max-parallel: 20", f"      matrix: ${{{{ fromJSON({src}.matrix) }}}}"]
    L += _setup("gsv-env eval", docx=True) + _download(name="plan", path="/mnt/w/plan")
    if wave == 2:
        L += _download(name="plan2", path="/mnt/w/plan2")
    L += _restore_cache()
    extra = " --leftover /mnt/w/plan2/leftover.json" if wave == 2 else ""
    L += [f"      - run: python \"$GEN\" synth --plan /mnt/w/plan/plan.json --sid ${{{{ matrix.sid }}}} "
          f"--shard ${{{{ matrix.shard }}}} --wave {wave}{extra} --pack-dir /mnt/w/vp --old-cache /mnt/w/oldcache "
          "--out /mnt/w/out --since \"$T0\""]
    L += _upload(f"synth{wave}-${{{{ matrix.sid }}}}-${{{{ matrix.shard }}}}", "/mnt/w/out") + [""]
    return L


NARRATE_HEAD = """name: narrate

# 由 research/GitHub生成/gh_gen.py workflow narrate 生成（改那里，再运行
#   python research/GitHub生成/gh_gen.py workflow narrate > .github/workflows/narrate.yml），不要直接改这个文件。
#
# 用老师训练好的声音在 GitHub 的机器上生成讲课音频：把讲稿（txt / md / docx / srt）放进 讲稿/ 文件夹提交就开始。
# plan（切句、分给几台机器）→ synth1（最多 20 台同时生成，每台做分到的句子）→ plan2 + synth2（第一轮时间不够没做完的再分一次）
# → assemble（合并各台的逐句缓存，和网页、命令行一样调用 run_narrate 拼成整篇）→ 发布成 Release、结果小结提交到 生成结果/。
# 声音模型从 Release 下载（声音模型/当前模型.json 写着用哪个，由 voice-publish.yml 发布）。说明：research/GitHub生成/说明.md
on:
  push:
    paths:
      - "讲稿/**"
      - "!讲稿/说明.md"
  workflow_dispatch:
    inputs:
      scripts:
        description: "要生成的讲稿（讲稿/ 里的文件名，多个用逗号分开；空着 = 讲稿/ 里全部）"
        default: ""

permissions:
  contents: write
  actions: read

env:
  GEN: research/GitHub生成/gh_gen.py
  CI_SH: research/训练实测/ci.sh
  GH_TOKEN: ${{ github.token }}
  BEFORE: ${{ github.event.before }}
  AFTER: ${{ github.sha }}
  SCRIPTS: ${{ inputs.scripts }}

jobs:
"""


def narrate_yaml() -> str:
    L: List[str] = ["  plan:", "    runs-on: ubuntu-latest", "    timeout-minutes: 30", "    outputs:",
                    "      matrix: ${{ steps.plan.outputs.matrix }}", "      scripts: ${{ steps.plan.outputs.scripts }}",
                    "      has: ${{ steps.plan.outputs.has }}"]
    L += _setup("light-env", depth0=True, docx=True) + ["      - id: plan", "        run: python \"$GEN\" plan --out /mnt/w/plan"]
    L += _upload("plan", "/mnt/w/plan", cond="") + [""]
    L += _synth_job(1)
    L += ["  plan2:", "    needs: [plan, synth1]", "    if: ${{ !cancelled() && needs.plan.outputs.has == 'true' }}",
          "    runs-on: ubuntu-latest", "    timeout-minutes: 30", "    outputs:",
          "      matrix: ${{ steps.left.outputs.matrix }}", "      has: ${{ steps.left.outputs.has }}"]
    L += _setup("light-env") + _download(name="plan", path="/mnt/w/plan") + \
        _download(pattern="synth1-*", path="/mnt/w/art")
    L += ["      - id: left", "        run: python \"$GEN\" leftover --plan /mnt/w/plan/plan.json --art /mnt/w/art --out /mnt/w/plan2"]
    L += _upload("plan2", "/mnt/w/plan2", cond="") + [""]
    L += _synth_job(2)
    L += ["  assemble:", "    needs: [plan, synth1, plan2, synth2]",
          "    if: ${{ !cancelled() && needs.plan.outputs.has == 'true' }}",
          "    runs-on: ubuntu-latest", "    timeout-minutes: 355", "    strategy:", "      fail-fast: false",
          "      matrix: ${{ fromJSON(needs.plan.outputs.scripts) }}"]
    L += _setup("gsv-env eval", docx=True) + _download(name="plan", path="/mnt/w/plan") + \
        _download(name="plan2", path="/mnt/w/plan2") + _restore_cache()
    L += _download(pattern="synth*-${{ matrix.sid }}-*", path="/mnt/w/art")
    L += ["      - id: asm",
          "        run: python \"$GEN\" assemble --plan /mnt/w/plan/plan.json --leftover /mnt/w/plan2/leftover.json "
          "--sid ${{ matrix.sid }} --pack-dir /mnt/w/vp --art /mnt/w/art --old-cache /mnt/w/oldcache "
          "--save-cache /mnt/w/newcache --out /mnt/w/result --since \"$T0\" --budget-min 320",
          "      - uses: actions/cache/save@v4", "        if: always()", "        continue-on-error: true", "        with:",
          "          path: /mnt/w/newcache", "          key: narr-${{ matrix.ckey }}-${{ github.run_id }}-${{ github.run_attempt }}"]
    L += _upload("result-${{ matrix.sid }}", "/mnt/w/result", days=30)
    L += ["      - run: python \"$GEN\" release --result /mnt/w/result",
          "      - if: always()",
          "        run: bash \"$CI_SH\" commit \"记录：GitHub 生成讲课音频（自动运行）\" 生成结果"]
    return NARRATE_HEAD + "\n".join(L) + "\n"


PUBLISH_HEAD = """name: voice-publish

# 由 research/GitHub生成/gh_gen.py workflow publish 生成（改那里，再运行
#   python research/GitHub生成/gh_gen.py workflow publish > .github/workflows/voice-publish.yml），不要直接改这个文件。
#
# 训练实测（train-real.yml）做完以后跑一次：把那一次运行的编号写进 声音模型/发布.txt 并提交（可写 候选：中文第一 或 跳过校准）。
# prepare（先查编号再装环境 → 下载 models-warm → 选定模型、做轻度美化校准、打临时 base-pack、列出「一模一样」完整校准任务）
# → calib1 / calib-plan2 / calib2（最多 20 台并行，完成验证集测速 + 排序权重校准 + 24 条参考录音试听，带 GitHub 缓存续跑）
# → publish（合并核对全部校准结果，不启动合成引擎，写入完整 calibrated identical 块、打最终声音包自检、发布 voice-model-<n>、
#   提交 声音模型/当前模型.json）。老师决定：模型公开放、不加密。
on:
  push:
    paths:
      - "声音模型/发布.txt"

permissions:
  contents: write
  actions: read

concurrency:
  group: voice-publish-${{ github.ref }}
  cancel-in-progress: false

env:
  GEN: research/GitHub生成/gh_gen.py
  CI_SH: research/训练实测/ci.sh
  GH_TOKEN: ${{ github.token }}

jobs:
"""


def _restore_calib_cache(cond: str = "") -> List[str]:
    out = ["      - uses: actions/cache/restore@v4"]
    if cond:
        out.append(f"        if: {cond}")
    return out + ["        continue-on-error: true", "        with:",
                  "          path: /mnt/w/oldcal", "          key: vcal-${{ needs.prepare.outputs.ckey }}-none",
                  "          restore-keys: vcal-${{ needs.prepare.outputs.ckey }}-"]


def _calib_job(wave: int) -> List[str]:
    src = "needs.prepare.outputs" if wave == 1 else "needs.calib-plan2.outputs"
    cond = ("${{ !cancelled() && needs.prepare.result == 'success' && needs.prepare.outputs.has_calib == 'true' }}"
            if wave == 1 else
            "${{ !cancelled() && needs.calib-plan2.result == 'success' && needs.calib-plan2.outputs.has == 'true' }}")
    L = [f"  calib{wave}:", "    needs: prepare" if wave == 1 else "    needs: [prepare, calib-plan2]",
         f"    if: {cond}",
         "    runs-on: ubuntu-latest", "    timeout-minutes: 355", "    strategy:", "      fail-fast: false",
         "      max-parallel: 20", f"      matrix: ${{{{ fromJSON({src}.matrix) }}}}"]
    L += _setup("gsv-env eval") + _download(name="calib-plan", path="/mnt/w/cplan")
    if wave == 2:
        L += _download(name="calib-plan2", path="/mnt/w/cplan2")
    L += _download(name="base-pack", path="/mnt/w/basepack") + _restore_calib_cache()
    extra = " --leftover /mnt/w/cplan2/calib-leftover.json" if wave == 2 else ""
    L += [f"      - run: python \"$GEN\" calib-run --plan /mnt/w/cplan/calib-plan.json --pack-dir /mnt/w/basepack "
          f"--shard ${{{{ matrix.shard }}}} --wave {wave}{extra} --old-cache /mnt/w/oldcal --out /mnt/w/out --since \"$T0\""]
    L += _upload(f"cshard{wave}-${{{{ matrix.shard }}}}", "/mnt/w/out") + [""]
    return L


def publish_yaml() -> str:
    # 先读 声音模型/发布.txt（不用装环境）：里面没有运行编号就几秒钟结束，不白下载 6 GB 整合包
    L = ["  prepare:", "    runs-on: ubuntu-latest", "    timeout-minutes: 180", "    outputs:",
         "      run: ${{ steps.req.outputs.run }}", "      cand: ${{ steps.req.outputs.cand }}",
         "      has_calib: ${{ steps.cp.outputs.has_calib }}", "      matrix: ${{ steps.cp.outputs.matrix }}",
         "      ckey: ${{ steps.cp.outputs.ckey }}",
         "    steps:",
         "      - run: echo \"T0=$(date +%s)\" >> \"$GITHUB_ENV\"", "      - uses: actions/checkout@v4",
         "      - uses: actions/setup-python@v5", "        with:", "          python-version: \"3.12\"",
         "      - id: req", "        run: python \"$GEN\" publish-request",
         "      - if: steps.req.outputs.run != ''", "        run: bash \"$CI_SH\" gsv-env eval",
         "      - if: steps.req.outputs.run != ''",
         "        run: python \"$GEN\" fetch-run --run ${{ steps.req.outputs.run }} --name models-warm --dir /mnt/w/dl",
         "      - id: cp", "        if: steps.req.outputs.run != ''",
         "        run: python \"$GEN\" calib-plan --run ${{ steps.req.outputs.run }} --cand \"${{ steps.req.outputs.cand }}\" "
         "--skip-calib \"${{ steps.req.outputs.skip_calib }}\" --restore /mnt/w/dl "
         "--results research/训练实测/结果/结果.json --pack-out /mnt/w/basepack --plan-out /mnt/w/cplan"]
    L += _upload("base-pack", "/mnt/w/basepack", cond="steps.req.outputs.run != ''", days=2)
    L += _upload("calib-plan", "/mnt/w/cplan", cond="steps.req.outputs.run != ''", days=7) + [""]
    L += _calib_job(1)
    L += ["  calib-plan2:", "    needs: [prepare, calib1]",
          "    if: ${{ !cancelled() && needs.prepare.result == 'success' && needs.prepare.outputs.has_calib == 'true' }}",
          "    runs-on: ubuntu-latest", "    timeout-minutes: 30", "    outputs:",
          "      matrix: ${{ steps.left.outputs.matrix }}", "      has: ${{ steps.left.outputs.has }}"]
    L += _setup("light-env") + _download(name="calib-plan", path="/mnt/w/cplan") + \
        _download(pattern="cshard1-*", path="/mnt/w/art") + _restore_calib_cache()
    L += ["      - id: left",
          "        run: python \"$GEN\" calib-leftover --plan /mnt/w/cplan/calib-plan.json --art /mnt/w/art "
          "--old-cache /mnt/w/oldcal --out /mnt/w/cplan2"]
    L += _upload("calib-plan2", "/mnt/w/cplan2", cond="") + [""]
    L += _calib_job(2)
    L += ["  publish:", "    needs: [prepare, calib1, calib-plan2, calib2]",
          "    if: ${{ !cancelled() && needs.prepare.result == 'success' && needs.prepare.outputs.run != '' }}",
          "    runs-on: ubuntu-latest", "    timeout-minutes: 355"]
    L += _setup("gsv-env eval") + _download(name="calib-plan", path="/mnt/w/cplan") + \
        _download(name="calib-plan2", path="/mnt/w/cplan2") + _download(name="base-pack", path="/mnt/w/basepack") + \
        _download(pattern="cshard*-*", path="/mnt/w/art") + \
        _restore_calib_cache(cond="needs.prepare.outputs.ckey != ''")
    L += ["      - run: python \"$GEN\" publish-finalize --plan /mnt/w/cplan/calib-plan.json "
          "--leftover /mnt/w/cplan2/calib-leftover.json --pack-dir /mnt/w/basepack --art /mnt/w/art "
          "--old-cache /mnt/w/oldcal --save-cache /mnt/w/newcal --out /mnt/w/vp --since \"$T0\" --budget-min 300",
          "      - uses: actions/cache/save@v4", "        if: always() && needs.prepare.outputs.ckey != ''",
          "        continue-on-error: true", "        with:",
          "          path: /mnt/w/newcal", "          key: vcal-${{ needs.prepare.outputs.ckey }}-${{ github.run_id }}-${{ github.run_attempt }}",
          "      - run: python \"$GEN\" release-pack --pack /mnt/w/vp",
          "      - run: bash \"$CI_SH\" commit \"记录：发布老师的声音模型（GitHub 自动运行）\" 声音模型"]
    return PUBLISH_HEAD + "\n".join(L) + "\n"


def main(argv: Optional[List[str]] = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("cmd", choices=["publish-request", "fetch-run", "rank-zh", "calib-plan", "calib-run",
                                    "calib-leftover", "publish-finalize", "publish", "release-pack", "restore",
                                    "check", "plan", "synth", "leftover", "assemble", "release", "workflow"])
    ap.add_argument("what", nargs="?", default="", help="workflow：narrate 或 publish")
    ap.add_argument("--work", default="", help="（本机检查用）工作文件夹；不写就是 GitHub 上的 /mnt/w/vt")
    ap.add_argument("--gsv", default="", help="（本机检查用）整合包文件夹")
    ap.add_argument("--sv-dir", default=GH_SV)
    ap.add_argument("--port", type=int, default=9880)
    ap.add_argument("--extra-config", default="", help="（本机检查用）再合并进设置的 JSON")
    ap.add_argument("--run", default="", help="train-real 那一次运行的编号")
    ap.add_argument("--name", default="models-warm")
    ap.add_argument("--dir", default="/mnt/w/dl")
    ap.add_argument("--cand", default="", help="不用排名第 1、明确指定的候选（例：s8-g20@1.6 或 中文第一）")
    ap.add_argument("--skip-calib", default="false", help="true 时跳过 20 台并行「一模一样」完整校准")
    ap.add_argument("--restore", default="", help="publish / calib-plan：先还原训练实测打包好的模型（models-warm）")
    ap.add_argument("--results", default=str(ROOT / "research" / "训练实测" / "结果" / "结果.json"))
    ap.add_argument("--pack-out", default="/mnt/w/basepack")
    ap.add_argument("--plan-out", default="/mnt/w/cplan")
    ap.add_argument("--out", default="/mnt/w/out")
    ap.add_argument("--no-self-check", action="store_true")
    ap.add_argument("--pack", default="/mnt/w/vp")
    ap.add_argument("--pack-dir", default="", help="声音包下载到哪里（给了 --tag 就先下载）")
    ap.add_argument("--no-restore", action="store_true", help="（本机检查用）声音包已经还原好了")
    ap.add_argument("--tag", default="", help="声音包的 Release（不写就按 plan / 声音模型/当前模型.json）")
    ap.add_argument("--scripts", default="")
    ap.add_argument("--plan", default="/mnt/w/plan/plan.json")
    ap.add_argument("--leftover", default="/mnt/w/plan2/leftover.json")
    ap.add_argument("--sid", default="s1")
    ap.add_argument("--shard", type=int, default=0)
    ap.add_argument("--wave", type=int, default=1)
    ap.add_argument("--art", default="/mnt/w/art")
    ap.add_argument("--old-cache", default="")
    ap.add_argument("--save-cache", default="")
    ap.add_argument("--result", default="/mnt/w/result")
    ap.add_argument("--since", type=float, default=0.0, help="这台机器开始的时间（秒），时间预算从这里算")
    ap.add_argument("--budget-min", type=float, default=0.0,
                    help="最晚在开始以后多少分钟停（synth / calib-run 不写就按 设置.yaml；assemble 不写是 320）")
    a = ap.parse_args(argv)
    if a.cmd == "workflow":
        sys.stdout.write(publish_yaml() if a.what == "publish" else narrate_yaml())
        return 0
    return {"publish-request": cmd_publish_request, "fetch-run": cmd_fetch_run, "rank-zh": cmd_rank_zh,
            "calib-plan": cmd_calib_plan, "calib-run": cmd_calib_run, "calib-leftover": cmd_calib_leftover,
            "publish-finalize": cmd_publish_finalize, "publish": cmd_publish, "release-pack": cmd_release_pack,
            "restore": cmd_restore, "check": cmd_check, "plan": cmd_plan, "synth": cmd_synth,
            "leftover": cmd_leftover, "assemble": cmd_assemble, "release": cmd_release}[a.cmd](a)


if __name__ == "__main__":
    sys.exit(main())
