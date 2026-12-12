"""research/GitHub生成/gh_gen.py（在 GitHub 的机器上用老师的声音生成讲课音频）：
- 两个工作流就是脚本生成的那份；
- 声音包打包 → 核对（少一份、短了、内容不对都查得出来）→ 还原（修改时间精确到纳秒）；
- 发布：按训练实测排名第 1 的选模型（cfg_rate 也按它）、写「一模一样」要的设置，生成前不会再做很慢的小校准；
- 分句、分机器、第二轮补做；
- 整套流程（tests/fake_gptsovits.py 的替身，不联网）：几台「新机器」各自还原声音包、只生成分到的句子，合成那台合并以后
  调用 run_narrate，不启动合成引擎、不重新生成，拼出来的音频和一台机器从头做的一模一样。"""

import ast
import importlib.util
import inspect
import json
import os
import shutil
import sys
import time
import types
from pathlib import Path

import numpy as np
import pytest

from conftest import confirm_material, make_lecture  # noqa: F401
from fake_gptsovits import build_fake_root
from test_gptsovits_fake import needs_fake_python, no_users_pth  # noqa: F401  (pytest 夹具)

ROOT = Path(__file__).resolve().parents[1]
GEN_PATH = ROOT / "research" / "GitHub生成" / "gh_gen.py"


def _load():
    spec = importlib.util.spec_from_file_location("gh_gen", GEN_PATH)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


# ============================================================================ 工作流
def test_workflow_files_are_generated_by_the_script():
    import yaml

    g = _load()
    for name, text in (("narrate.yml", g.narrate_yaml()), ("voice-publish.yml", g.publish_yaml())):
        path = ROOT / ".github" / "workflows" / name
        assert path.read_text(encoding="utf-8") == text, \
            f"改了 gh_gen.py 的工作流：运行 python research/GitHub生成/gh_gen.py workflow ... > .github/workflows/{name}"
    wf = yaml.safe_load((ROOT / ".github" / "workflows" / "narrate.yml").read_text(encoding="utf-8"))
    on = wf[True] if True in wf else wf["on"]   # PyYAML 把 on 读成 True
    assert on["push"]["paths"] == ["讲稿/**", "!讲稿/说明.md"]
    assert wf["permissions"] == {"contents": "write", "actions": "read"}   # gh run download 要读 Artifacts
    jobs = wf["jobs"]
    assert list(jobs) == ["plan", "synth1", "plan2", "synth2", "assemble"]
    for name in ("synth1", "synth2", "assemble"):
        assert jobs[name]["timeout-minutes"] < 360
        steps = jobs[name]["steps"]
        assert any(s.get("run") == 'bash "$CI_SH" gsv-env eval' for s in steps)   # 官方 V5 整合包的环境（和训练实测一样）
    for name in ("synth1", "synth2"):
        assert jobs[name]["strategy"]["max-parallel"] <= 20 and jobs[name]["strategy"]["fail-fast"] is False
        up = [s for s in jobs[name]["steps"] if str(s.get("uses", "")).startswith("actions/upload-artifact")]
        assert up and up[0]["if"] == "always()"   # 时间到了被停下，做完的句子照样交出去
    asm = jobs["assemble"]
    assert "!cancelled()" in asm["if"] and set(asm["needs"]) == {"plan", "synth1", "plan2", "synth2"}
    assert any("cache/save" in str(s.get("uses", "")) for s in asm["steps"])
    commit = asm["steps"][-1]
    assert commit["if"] == "always()" and "commit" in commit["run"] and commit["run"].endswith("生成结果")
    pub = yaml.safe_load((ROOT / ".github" / "workflows" / "voice-publish.yml").read_text(encoding="utf-8"))
    on = pub[True] if True in pub else pub["on"]
    assert on["push"]["paths"] == ["声音模型/发布.txt"] and pub["permissions"]["actions"] == "read"
    pjobs = pub["jobs"]
    assert list(pjobs) == ["prepare", "calib1", "calib-plan2", "calib2", "publish"]
    # 先查 发布.txt 有没有运行编号，再装 6 GB 的整合包环境（没写编号就几秒钟结束）
    prep_steps = pjobs["prepare"]["steps"]
    i_req = next(k for k, s in enumerate(prep_steps) if "publish-request" in str(s.get("run", "")))
    i_env = next(k for k, s in enumerate(prep_steps) if "gsv-env eval" in str(s.get("run", "")))
    assert i_req < i_env and prep_steps[i_env].get("if") == "steps.req.outputs.run != ''"
    assert any("fetch-run" in str(s.get("run", "")) and "models-warm" in str(s.get("run", "")) for s in prep_steps)
    assert any("calib-plan" in str(s.get("run", "")) for s in prep_steps)
    for cname in ("calib1", "calib2"):
        assert pjobs[cname]["timeout-minutes"] < 360
        assert pjobs[cname]["strategy"]["max-parallel"] <= 20 and pjobs[cname]["strategy"]["fail-fast"] is False
        up = [s for s in pjobs[cname]["steps"] if str(s.get("uses", "")).startswith("actions/upload-artifact")]
        assert up and up[0]["if"] == "always()" and up[0]["with"]["name"].startswith("cshard")
    pub_job = pjobs["publish"]
    assert "!cancelled()" in pub_job["if"] and "needs.prepare.result == 'success'" in pub_job["if"]
    assert set(pub_job["needs"]) == {"prepare", "calib1", "calib-plan2", "calib2"}
    pub_runs = [s.get("run", "") for s in pub_job["steps"]]
    assert any("publish-finalize" in r for r in pub_runs) and any("release-pack" in r for r in pub_runs)
    assert any("cache/save" in str(s.get("uses", "")) for s in pub_job["steps"])
    # 讲稿支持 .docx（plan / synth / assemble 补装 python-docx）
    for name in ("plan", "synth1", "synth2", "assemble"):
        assert any("python-docx" in str(s.get("run", "")) for s in jobs[name]["steps"]), name
    assert any("--leftover /mnt/w/plan2/leftover.json" in str(s.get("run", "")) for s in asm["steps"])
    # 三个不能动的文件（动了会让 2 天的训练从头开始）不在这两个工作流的触发路径里
    for f in ("research/训练实测/train_exp.py", "research/训练实测/ci.sh", ".github/workflows/train-real.yml"):
        assert f not in json.dumps(on, ensure_ascii=False)


def test_no_name_shadowing():
    """12-11：工作流里新加的 _fetch 盖掉了下载录音的 _fetch。这里核对 gh_gen.py 里没有重名的函数 / 类，
    也没有改训练实测脚本里的函数。"""
    tree = ast.parse(GEN_PATH.read_text(encoding="utf-8"))
    names = [n.name for n in tree.body if isinstance(n, (ast.FunctionDef, ast.ClassDef))]
    assert len(names) == len(set(names)), [n for n in names if names.count(n) > 1]
    assigned = [t.id for n in tree.body if isinstance(n, ast.Assign) for t in n.targets if isinstance(t, ast.Name)]
    assert not set(assigned) & set(names)
    g = _load()
    te = g.train_exp()
    assert list(inspect.signature(te._fetch).parameters) == ["url", "dst"]
    assert list(inspect.signature(te._fetch_steps).parameters) == ["art"]
    assert list(inspect.signature(te.verify_pack).parameters)[:1] == ["src"]


# ============================================================================ 设置、分机器
def test_settings_and_sharding(tmp_path):
    g = _load()
    p = tmp_path / "设置.yaml"
    p.write_text("每句最多试几个版本: 12\n每句至少试几个版本: 20\n最多同时用几台机器: 50\n每台机器最多用多少分钟: 坏的\n同时生成轻度美化版本: 关\n",
                 encoding="utf-8")
    s = g.load_settings(p)
    assert s == {"max_candidates": 12, "min_candidates": 12, "max_jobs": 20, "synth_budget_min": 300, "beautify": False}
    assert g.load_settings(tmp_path / "没有.yaml") == g.DEFAULT_SETTINGS
    assert g.load_settings() == g.DEFAULT_SETTINGS   # 仓库里的 设置.yaml 就是默认值
    assert g.DEFAULT_SETTINGS["min_candidates"] == 6 and g.DEFAULT_SETTINGS["max_candidates"] == 12
    assert g.DEFAULT_SETTINGS["beautify"] is True

    texts = [f"第{i}句话，内容长短不一样" + "啊" * (i % 7) for i in range(40)] + ["重复的一句。"] * 3
    shards = g.assign_shards(texts, 6)
    flat = sorted(i for s in shards for i in s)
    assert flat == list(range(len(texts))) and len(shards) == 6
    assert all(s == sorted(s) for s in shards)
    dup = [k for k, s in enumerate(shards) if 40 in s]
    assert all(i in shards[dup[0]] for i in (40, 41, 42))   # 一样的句子在同一台机器（第二次直接用缓存）
    loads = [sum(g.script_cost(t) for t in {texts[i] for i in s}) for s in shards]   # 一样的句子只算一次（直接用缓存）
    assert max(loads) - min(loads) <= max(g.script_cost(t) for t in texts)   # 长短大致平均
    assert len(g.assign_shards(texts[:3], 20)) == 3
    assert g.split_jobs([1, 1, 2], 20) == [5, 5, 10] and sum(g.split_jobs([5, 1, 1, 9], 20)) == 20
    assert g.split_jobs([1] * 25, 20) == [1] * 25 and g.split_jobs([], 20) == []

    plan = {"settings": s, "scripts": {"s1": {"texts": texts, "ckey": "k1"}, "s2": {"texts": ["一句。", "两句。"], "ckey": "k2"}}}
    shard_out = [(tmp_path, {"kind": "gh_synth", "sid": "s1", "done": list(range(0, 40))}),
                 (tmp_path, {"kind": "gh_synth", "sid": "s2", "done": [0, 1]})]
    left = g.leftovers(plan, shard_out, 20)
    assert set(left["scripts"]) == {"s1"} and left["scripts"]["s1"]["todo"] == [40, 41, 42]
    assert sorted(i for sh in left["scripts"]["s1"]["shards"] for i in sh) == [40, 41, 42]
    est = g.estimate_minutes(texts, s, 6)
    assert est["measured"] is False and est["per_machine_min"][0] <= est["per_machine_min"][1]


def test_publish_request_and_candidate(tmp_path):
    g = _load()
    assert g.parse_publish_request("# 写训练实测那一次运行的编号\nhttps://github.com/a/b/actions/runs/12345678901/job/5\n") == \
        ("12345678901", "")
    assert g.parse_publish_request("运行编号：1234567\n候选：base-g10\n") == ("1234567", "base-g10")
    assert g.parse_publish_request("还没有\n") == ("", "")
    assert g.parse_publish_options("运行编号：1234567\n候选：中文第一\n跳过校准\n") == \
        {"run": "1234567", "cand": "auto-zh", "skip_calib": True}
    assert g.parse_publish_options("1234567\n") == {"run": "1234567", "cand": "", "skip_calib": False}
    rows = [{"候选": "s4-g15-c1.6", "音色LoRA轮数": 4, "语气GPT轮数": 15, "cfg_rate": 1.6, "状态": "ok",
             "名次": 1, "像你本人%": 95.5, "分组像你本人%": {"zh": 94.0, "en": 98.0}, "综合分S": 1.8},
            {"候选": "s8-g20-c1.3", "音色LoRA轮数": 8, "语气GPT轮数": 20, "cfg_rate": 1.3, "状态": "ok",
             "名次": 2, "像你本人%": 94.8, "分组像你本人%": {"zh": 97.2, "en": 88.0}, "综合分S": 1.75},
            {"候选": "base-g10", "音色LoRA轮数": "底模", "语气GPT轮数": 10, "cfg_rate": "auto", "状态": "ok",
             "名次": 3, "像你本人%": 93.0, "分组像你本人%": {"zh": 98.5, "en": 80.0}, "综合分S": 1.9}]
    c, row = g.pick_candidate({"ranking": {"order": ["s4-g15-c1.6", "s8-g20-c1.3", "base-g10"]}, "rows": rows})
    assert (c.spec, c.cfg, c.pair, row["候选"]) == ("s4-g15@1.6", 1.6, "s4-g15", "s4-g15-c1.6")
    c, _ = g.pick_candidate({"ranking": {"order": ["base-g10"]}, "rows": rows})
    assert c.base and c.cfg is None and c.pair == "base-g10"
    c, row = g.pick_candidate({"ranking": {"order": ["s4-g15-c1.6"]}, "rows": rows}, override="base-g10")
    assert c.base and row["候选"] == "base-g10"

    # 中文优先排名：s4-g15-c1.6 综合第一（英文拉高），base-g10 中文像真度最高但中文错字率明显更高（被 CER_GATE 拦掉），
    # 所以按中文实测排名第 1 应该是 s8-g20-c1.3
    cdir = tmp_path / "逐个候选"
    cdir.mkdir()
    def _mk_items(zh_pct, zh_cer, en_pct):
        items = {f"v:z{k}": {"kind": "val", "group": "zh", "w": 5.0, "pct": zh_pct + (k % 3) * 0.1,
                             "cer": zh_cer, "S": zh_pct / 50.0 - 3 * zh_cer, "m": {"to_real": 0.9, "r_f0": 0.7, "dur_ratio": 1.0}}
                 for k in range(10)}
        items["v:e0"] = {"kind": "val", "group": "en", "w": 5.0, "pct": en_pct, "cer": 0.01, "S": en_pct / 50.0, "m": {}}
        return {"status": "ok", "result": {"per_item": items}}

    (cdir / "s4-g15-c1.6.json").write_text(json.dumps(_mk_items(94.0, 0.01, 98.0)), encoding="utf-8")
    (cdir / "s8-g20-c1.3.json").write_text(json.dumps(_mk_items(97.2, 0.01, 88.0)), encoding="utf-8")
    (cdir / "base-g10.json").write_text(json.dumps(_mk_items(98.5, 0.08, 80.0)), encoding="utf-8")
    res_obj = {"ranking": {"order": ["s4-g15-c1.6", "s8-g20-c1.3", "base-g10"]}, "rows": rows}
    rk_zh = g.rank_zh(res_obj, cand_dir=cdir)
    assert rk_zh["source"] == "per_item" and rk_zh["n_items"] == 10
    assert "base-g10" in rk_zh["gated"] and rk_zh["order"][0] == "s8-g20-c1.3"
    c_zh, row_zh = g.pick_candidate(res_obj, override="中文第一", cand_dir=cdir)
    assert (c_zh.spec, row_zh["候选"]) == ("s8-g20@1.3", "s8-g20-c1.3")
    md_zh = g.rank_zh_markdown(res_obj, cand_dir=cdir)
    assert "s8-g20-c1.3" in md_zh and "纯中文排名" in md_zh

    with pytest.raises(SystemExit, match="还没有排名"):
        g.pick_candidate({"ranking": {"order": []}, "rows": []})
    # 语速：和程序挑模型时一样（每种语言至少 8 句才调，生成的说话时长 / 你本人的）
    per = {f"v:{k}": {"kind": "val", "lang": "zh", "rows": [{"dur_ratio": 1.1}]} for k in range(9)}
    per.update({f"v:e{k}": {"kind": "val", "lang": "en", "rows": [{"dur_ratio": 1.2}]} for k in range(3)})
    speed, info = g.measured_speed({"per_item": per})
    assert speed == {"zh": 1.1} and info["applied"] == {"zh": 1.1}
    assert g.measured_speed(None)[0] == {}


# ============================================================================ 声音包
def _write(p: Path, data: bytes, ns: int) -> None:
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_bytes(data)
    os.utime(p, ns=(ns, ns))


def test_voice_pack_round_trip_and_damage(tmp_path):
    g = _load()
    ws, gsv, sv = tmp_path / "a" / "workspace" / "老师", tmp_path / "a" / "GSV", tmp_path / "a" / "sv"
    base_ns = 1_765_432_100_123_456_700   # 100 纳秒的整数倍（Windows 的文件时间精度）
    keep = {"manifest.jsonl": b"{}\n", "clips/第1课_ab_0001.wav": os.urandom(30000), "raw/src1.wav": os.urandom(50000),
            "references/bank/x.wav": b"bank", "cache/twin_clips.json": b"{}", "cache/bank_emb.npz": b"npz",
            "models.json": b"{\"gptsovits\": {}}", "lexicon.txt": "# 读音\n重庆 => 虫庆\n".encode("utf-8")}
    drop = {"cache/segments/ab/abc.wav": b"x", "cache/tmp/t.wav": b"x", "outputs/课.wav": b"x", "logs/voicetwin.log": b"x",
            "models/gptsovits/tts_infer.yaml": b"x", "exports/list.txt": b"x", "transcripts_备份_1.csv": b"x",
            "manifest.jsonl.bad": b"x", "cache/select_deep/aa/b.json": b"x"}
    for k, (rel, data) in enumerate(list(keep.items()) + list(drop.items())):
        _write(ws / rel, data, base_ns + k * 1_000_000_300)
    model = gsv / "SoVITS_weights_v5dev" / "vt_e8_s100_l32.pth"
    _write(model, b"07" + os.urandom(20000), base_ns + 77)
    _write(sv / "redimnet2.onnx", os.urandom(10000), base_ns + 99_900)
    entries = g.pack_entries(ws, gsv, [model], sv)
    names = {n for n, _ in entries}
    assert {f"ws/{r}" for r in keep} <= names and not any(f"ws/{r}" in names for r in drop)
    assert "gsv/SoVITS_weights_v5dev/vt_e8_s100_l32.pth" in names and "sv/redimnet2.onnx" in names
    man = g.build_pack(entries, tmp_path / "vp", {"voice": "老师", "lexicon": keep["lexicon.txt"].decode("utf-8")},
                       part_bytes=40_000)
    assert len(man["parts"]) >= 3 and (tmp_path / "vp" / "SHA256SUMS.txt").exists()
    got, parts, problems = g.check_parts(tmp_path / "vp")
    assert problems == [] and len(parts) == len(man["parts"])

    roots = {"ws": tmp_path / "b" / "workspace" / "老师", "gsv": tmp_path / "b" / "GSV", "sv": tmp_path / "b" / "sv"}
    g.restore_pack(tmp_path / "vp", roots)
    for rel, data in keep.items():
        p = roots["ws"] / rel
        assert p.read_bytes() == data and p.stat().st_mtime_ns == (ws / rel).stat().st_mtime_ns, rel
    for rel in drop:
        assert not (roots["ws"] / rel).exists()
    m2 = roots["gsv"] / "SoVITS_weights_v5dev" / model.name
    assert m2.read_bytes() == model.read_bytes() and m2.stat().st_mtime_ns == model.stat().st_mtime_ns
    assert (roots["sv"] / "redimnet2.onnx").read_bytes() == (sv / "redimnet2.onnx").read_bytes()

    # 下载得不全（11-25 train-4 那样）：少一份 / 短了 / 一样长内容不对 / 多一份，都说清楚、不还原
    vp = tmp_path / "vp"
    last = vp / man["parts"][-1]["name"]
    data = last.read_bytes()
    last.unlink()
    assert "少了" in g.check_parts(vp)[2][0]
    with pytest.raises(SystemExit, match="不全"):
        g.restore_pack(vp, roots)
    last.write_bytes(data[:-1])
    assert "字节" in g.check_parts(vp)[2][0]
    last.write_bytes(bytes([data[0] ^ 1]) + data[1:])
    assert "sha256" in g.check_parts(vp)[2][0]
    last.write_bytes(data)
    (vp / f"{g.PART_PREFIX}999").write_bytes(b"x")
    assert "多出来" in g.check_parts(vp)[2][0]
    assert "没有" in g.check_parts(tmp_path / "空的")[2][0]


# ============================================================================ 整套流程（替身，不联网）
class _Checker:
    """识别校验（查错字）的替身：GitHub 上用整合包自带的 Paraformer / faster-whisper，这里每句都算读对了。"""

    available = True

    def __init__(self, *a, **k):
        pass

    def check(self, wav, sr, text, lang):
        return {"cer": 0.0, "hyp": text, "errors": 0, "units": 10, "engine": "fake", "strong": False}

    def strong(self, lang, text=""):
        return False

    def wants_paraformer(self, lang, text=""):
        return False

    def mixed_available(self):
        return False

    def _load(self):
        return True

    def _load_paraformer(self):
        return False

    def engine_name(self, lang, text=""):
        return "fake"


SCRIPT = """大家好，今天我们继续学习定语从句。上节课我们讲了关系代词。

First, let's look at an example from the passage.
重复的一句话。

我们再看第二个例子，注意逗号的位置。重复的一句话。
"""


@needs_fake_python
def test_sharded_generation_equals_single_machine(prepared, tmp_path, monkeypatch, no_users_pth):
    from voicetwin import workflows as wf
    from voicetwin.backends.gptsovits import GPTSoVITSBackend
    from voicetwin.synth import engine as eng
    from voicetwin.synth import select as SEL
    from voicetwin.utils.audio import load_audio

    g = _load()
    monkeypatch.setenv("EXPECT_VERSION", "v5dev")
    monkeypatch.setenv("FAKE_GSV_CLIP_SLEEP", "0.001")
    monkeypatch.setattr(eng, "_vram_tier", lambda: "none")          # GitHub 的机器没有显卡
    monkeypatch.setattr(eng, "CERChecker", _Checker)
    nr = types.ModuleType("noisereduce")
    nr.reduce_noise = lambda y, sr, y_noise=None, stationary=False, prop_decrease=1.0, **kw: \
        (np.asarray(y, dtype=np.float32) * 0.97).astype(np.float32)
    monkeypatch.setitem(sys.modules, "noisereduce", nr)

    # 「训练实测做完以后」：老师的声音（复制一份测试素材，名字和 GitHub 上一样叫「老师」）+ 整合包里练好的模型
    work, sv = tmp_path / "vt", tmp_path / "sv"
    shutil.copytree(prepared[1].root, work / "workspace" / g.VOICE)
    gsv = build_fake_root(tmp_path / "g" / "GPT-SoVITS-fake", version="v5dev")
    settings = dict(g.DEFAULT_SETTINGS, max_candidates=2, min_candidates=1, max_jobs=2)
    extra = {"speaker_encoder": "mfcc", "backends": {"gptsovits": {"startup_timeout": 60, "is_half": True}}}
    cfg = g.job_cfg(work / "workspace", gsv, sv, {"cfg_rate": None, "extra_config": extra}, settings, port=19961)
    confirm_material(cfg, g.VOICE)
    wf.run_train(cfg, g.VOICE, "gptsovits", select=False, mode="standard", sovits_epochs=2, gpt_epochs=2)
    layout = {"work": work, "gsv": gsv, "sv": sv}
    roots = g.layout_roots(layout)

    # 发布：实测排名第 1 的是 s2-g2（cfg_rate 1.6）→ 选定、写「一模一样」的设置 → 声音包 → 还原自检
    project, backend = g.open_voice(cfg)
    te = g.train_exp()
    ck = te.resolve(None, backend, te.Cand("s2-g2"))
    row = {"候选": "s2-g2-c1.6", "音色LoRA轮数": 2, "语气GPT轮数": 2, "cfg_rate": 1.6,
           "模型文件": {"sovits": Path(ck["sovits"]).name, "gpt": Path(ck["gpt"]).name}}
    results = {"made": "2026-12-13 10:00:00", "ranking": {"order": ["s2-g2-c1.6"]}, "rows": [row]}
    per = {f"v:{k}": {"kind": "val", "lang": "zh", "rows": [{"dur_ratio": 1.08}]} for k in range(8)}
    cand, row = g.pick_candidate(results)
    cfg = g.job_cfg(work / "workspace", gsv, sv, {"cfg_rate": cand.cfg, "extra_config": extra}, settings, port=19961)
    man = g.publish_core(cfg, cand, row, {"per_item": per}, tmp_path / "vp", layout, settings, {"train_run": "1"},
                         extra_config=extra, part_bytes=30_000_000)
    assert man["candidate"] == "s2-g2@1.6" and man["cfg_rate"] == 1.6 and man["speed"] == {"zh": 1.08}
    assert man["selected"]["id"] == "s2-g2" and Path(man["selected"]["sovits"]).name == row["模型文件"]["sovits"]
    project, backend = g.open_voice(cfg)
    assert not SEL.identical_stale(project, backend)          # 生成前不会再做（处理器上要十几个小时的）小校准
    assert backend.model_id().endswith("-cfg1.6")             # 选定的 cfg_rate 进了缓存键

    def fresh_machine():
        """新的一台机器：声音文件夹、声纹模型、选定的模型文件都没有，从声音包还原（整合包本身每台都一样）。"""
        g.release_logs()
        shutil.rmtree(roots["ws"])
        shutil.rmtree(roots["sv"], ignore_errors=True)
        for k in ("sovits", "gpt"):
            Path(man["selected"][k]).unlink()
        g.restore_pack(tmp_path / "vp", roots)

    script = tmp_path / "讲稿" / "第1课.txt"
    script.parent.mkdir()
    script.write_text(SCRIPT, encoding="utf-8")
    texts = [s.text for s in g.parse_with_pack(man, settings, script, tmp_path / "plan")]   # plan 那一步（只用清单）
    assert len(texts) >= 5 and texts.count("重复的一句话。") == 2

    # ① 一台机器从头做（和网页、命令行一样：run_narrate）
    fresh_machine()
    res_a = wf.run_narrate(cfg, g.VOICE, str(script))
    audio_a, sr_a = load_audio(res_a.audio_path)
    rep_a = json.loads(res_a.report_path.read_text(encoding="utf-8"))
    assert rep_a["quality"] == "identical" and len(res_a.segments) == len(texts)
    assert rep_a["max_candidates"] == 2
    # 计划（缓存键）和生成时 synthesize_all 用的一样
    project, backend = g.open_voice(cfg)
    n1 = g.make_narrator(eng.Narrator, cfg, project, backend)
    segs = n1._segments(script)
    n1.synthesize_all(segs)                                   # 都生成好了：直接用
    n2 = g.make_narrator(eng.Narrator, cfg, project, backend)
    assert [p.key for p in g.prepare_plans(n2, n2._segments(script))] == [p.key for p in n1._plans]
    assert g.sentence_status(n2, n1._plans) == ["ready"] * len(texts)
    backend.stop()

    # ② 两台机器各做一部分（各自还原声音包；第一台时间到了一句都不做 → 第二轮补做）
    shards = g.assign_shards(texts, 2)
    art = tmp_path / "art"
    fresh_machine()
    info0 = {"kind": "gh_synth", "sid": "s1", "shard": 0, "wave": 1, "artifact": "synth1-s1-0"}
    g.run_shard(cfg, script, shards[0], texts, art / "synth1-s1-0", time.time() - 1, info0)
    assert info0["done"] == [] and sorted(x["i"] for x in info0["skipped"]) == shards[0]
    plan = {"settings": settings, "scripts": {"s1": {"texts": texts, "ckey": "k"}}}
    for k, idx in enumerate(shards[1:], 1):
        fresh_machine()
        info = {"kind": "gh_synth", "sid": "s1", "shard": k, "wave": 1, "artifact": f"synth1-s1-{k}"}
        g.run_shard(cfg, script, idx, texts, art / f"synth1-s1-{k}", time.time() + 3600, info)
        assert sorted(info["done"]) == idx and info["fresh_seconds"] and not info["skipped"]
    left = g.leftovers(plan, g.load_shard_outputs(art), 2)
    assert sorted(i for sh in left["scripts"]["s1"]["shards"] for i in sh) == shards[0]
    for k, idx in enumerate(left["scripts"]["s1"]["shards"]):
        fresh_machine()
        info = {"kind": "gh_synth", "sid": "s1", "shard": k, "wave": 2, "artifact": f"synth2-s1-{k}"}
        g.run_shard(cfg, script, idx, texts, art / f"synth2-s1-{k}", time.time() + 3600, info)
        assert sorted(info["done"]) == idx

    # ③ 合成那台机器：合并 → 核对 → run_narrate。不能启动合成引擎（每句都生成好了），也不能重新生成
    fresh_machine()
    calls = gsv / "_fake_api_calls.jsonl"
    n_calls = len(calls.read_text(encoding="utf-8").splitlines()) if calls.exists() else 0

    def no_start(self):
        raise AssertionError("合成那台机器启动了合成引擎（应该每句都直接用各台机器生成好的）")

    monkeypatch.setattr(GPTSoVITSBackend, "start", no_start)
    twin_before = (roots["ws"] / "twin_profile.json").read_bytes()
    got = g.run_assemble(cfg, script, "讲稿/第1课.txt", texts, art, time.time() + 3600, settings,
                         save_cache=tmp_path / "newcache", refetch=False)
    res_b = got["result"]
    assert got["status"] == {"ready": len(texts), "rerank": 0, "unchecked": 0, "missing": 0}
    assert got["generated_here"] == 0 and got["stats"]["machines"] == 1 + len(shards[1:]) + len(left["scripts"]["s1"]["shards"])
    assert (len(calls.read_text(encoding="utf-8").splitlines()) if calls.exists() else 0) == n_calls
    assert (roots["ws"] / "twin_profile.json").read_bytes() == twin_before   # 说话习惯没有重新量
    audio_b, sr_b = load_audio(res_b.audio_path)
    assert sr_a == sr_b and audio_a.shape == audio_b.shape and np.array_equal(audio_a, audio_b)
    assert [s["pct"] for s in res_b.segments] == [s["pct"] for s in res_a.segments]
    rep_b = json.loads(res_b.report_path.read_text(encoding="utf-8"))
    assert rep_b["tries_avg"] is None                         # 一句都没有新生成
    assert [v["name"] for v in res_b.variants] == ["未去杂音", "去杂音"] and rep_b["silence_check"]
    assert any((tmp_path / "newcache" / "segments").rglob("*.cands"))   # 存进 GitHub 缓存的：下次接着用

    md = g.summary_markdown("第1课", "讲稿/第1课.txt", res_b, rep_b, got["stats"], {"讲课音频（wav）": "https://x/y.wav"})
    assert "像你本人" in md and "| # | 句子 |" in md and "https://x/y.wav" in md

    # 某一台机器算的缓存键和合成那台不一样（声音包或设置不一样）：停下说清楚，不悄悄重新生成
    bad = json.loads((art / "synth1-s1-1" / "done.json").read_text(encoding="utf-8"))
    first = next(iter(bad["keys"]))
    bad["keys"][first] = "0" * 16
    (art / "synth1-s1-1" / "done.json").write_text(json.dumps(bad, ensure_ascii=False), encoding="utf-8")
    fresh_machine()
    with pytest.raises(SystemExit, match="缓存键"):
        g.run_assemble(cfg, script, "讲稿/第1课.txt", texts, art, time.time() + 3600, settings, refetch=False)
    # 交上来的文件少了：查得出来
    victim = next(iter(bad["files"]))
    (art / "synth1-s1-1" / "segments" / victim).unlink()
    assert g.verify_shard_dir(art / "synth1-s1-1", bad)

    # 以前的缓存（old_cache）里分到这台机器的句子全都已经好了：不用启动合成引擎
    fresh_machine()
    cached_info = {"kind": "gh_synth", "sid": "s1", "shard": 0, "wave": 1, "artifact": "synth1-s1-0"}
    g.run_shard(cfg, script, shards[0], texts, tmp_path / "cached_out", time.time() + 3600, cached_info,
                old_cache=tmp_path / "newcache")
    assert sorted(cached_info["done"]) == shards[0] and cached_info["fresh_seconds"] == {}

    # 整份分片下载漏了：按 expected_artifacts 补下
    fetched = []
    monkeypatch.setattr(g, "refetch_artifact", lambda name, dest: fetched.append(name) or True)
    g.ensure_expected_artifacts(tmp_path / "empty_art", ["synth1-s1-0", "synth1-s1-1"], refetch=True)
    assert fetched == ["synth1-s1-0", "synth1-s1-1"]


@needs_fake_python
def test_sharded_calibration_equals_single_machine(prepared, tmp_path, monkeypatch, no_users_pth):
    """GitHub 20 机并行「一模一样」完整校准（prepare → calib1 含超时分片 → calib-leftover → calib2 → publish-finalize，
    publish 阶段不启动合成引擎）产出的 speed / weights / ref_prior / audition 和单机 SEL._mini_calibration 完全一致。"""
    from voicetwin import workflows as wf
    from voicetwin.backends.gptsovits import GPTSoVITSBackend
    from voicetwin.synth import select as SEL

    g = _load()
    monkeypatch.setenv("EXPECT_VERSION", "v5dev")
    monkeypatch.setenv("FAKE_GSV_CLIP_SLEEP", "0.001")
    monkeypatch.setattr(SEL, "_vram_tier", lambda: "none")
    monkeypatch.setattr(SEL, "AUDITION_REFS", 2)
    monkeypatch.setattr(SEL, "AUDITION_ITEMS", 2)
    monkeypatch.setattr(SEL, "AUDITION_B", 2)
    monkeypatch.setattr(SEL, "FINAL_CANDIDATES", 2)

    work, sv = tmp_path / "vt", tmp_path / "sv"
    shutil.copytree(prepared[1].root, work / "workspace" / g.VOICE)
    # 保证至少有 2 条 val 录音能触发 audition
    ws = work / "workspace" / g.VOICE
    man_path = ws / "manifest.jsonl"
    recs = [json.loads(line) for line in man_path.read_text(encoding="utf-8").splitlines() if line.strip()]
    val_n = sum(1 for r in recs if r.get("split") == "val")
    if val_n < 2:
        for r in recs:
            if r.get("keep", True) and not r.get("deleted") and r.get("split") != "val":
                r["split"] = "val"
                val_n += 1
                if val_n >= 2:
                    break
        man_path.write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in recs) + "\n", encoding="utf-8")

    gsv = build_fake_root(tmp_path / "g" / "GPT-SoVITS-fake", version="v5dev")
    settings = dict(g.DEFAULT_SETTINGS, max_candidates=2, min_candidates=1, max_jobs=2, beautify=True)
    extra = {"speaker_encoder": "mfcc", "backends": {"gptsovits": {"startup_timeout": 60, "is_half": True},
                                                     "gptsovits_train_override": False}}
    extra.pop("gptsovits_train_override", None)
    cfg = g.job_cfg(work / "workspace", gsv, sv, {"cfg_rate": None, "extra_config": extra}, settings, port=19963)
    confirm_material(cfg, g.VOICE)
    wf.run_train(cfg, g.VOICE, "gptsovits", select=False, mode="standard", sovits_epochs=2, gpt_epochs=2)
    layout = {"work": work, "gsv": gsv, "sv": sv}
    roots = g.layout_roots(layout)

    project, backend = g.open_voice(cfg)
    te = g.train_exp()
    ck = te.resolve(None, backend, te.Cand("s2-g2"))
    row = {"候选": "s2-g2-c1.6", "音色LoRA轮数": 2, "语气GPT轮数": 2, "cfg_rate": 1.6,
           "模型文件": {"sovits": Path(ck["sovits"]).name, "gpt": Path(ck["gpt"]).name}}
    cand = te.Cand("s2-g2@1.6")
    cfg = g.job_cfg(work / "workspace", gsv, sv, {"cfg_rate": cand.cfg, "extra_config": extra}, settings, port=19963)
    assert cfg["synth"]["beautify"]["enabled"] is True

    # ① prepare：打 base-pack + 生成校准计划（关闭 ASR 以便不联网）
    basepack, cplan_dir = tmp_path / "basepack", tmp_path / "cplan"
    prep = g.calib_plan_core(cfg, cand, row, None, basepack, cplan_dir, layout, settings, {"train_run": "99"},
                             skip_calib=False, extra_config=extra, part_bytes=30_000_000, use_asr=False)
    plan = prep["plan"]
    assert plan["has_calib"] is True and plan["n_final"] >= 2 and plan["n_audition"] >= 2
    assert len(plan["shards"]) >= 2

    def restore_base():
        g.release_logs()
        shutil.rmtree(roots["ws"])
        shutil.rmtree(roots["sv"], ignore_errors=True)
        for k in ("sovits", "gpt"):
            Path(plan["selected"][k]).unlink(missing_ok=True)
        g.restore_pack(basepack, roots)

    # ② 单机直接跑 SEL._mini_calibration 当基准
    restore_base()
    project, backend = g.open_voice(cfg)
    single_block = SEL._mini_calibration(cfg, project, backend, backend.selected_checkpoint(),
                                         lambda f, m: None, use_asr=False)
    backend.stop()

    # ③ 多机并行校准：第 0 片故意超时 0 项 → calib_leftovers → 第 2 轮补齐
    art = tmp_path / "cart"
    restore_base()
    i0 = {"kind": "gh_calib", "shard": 0, "wave": 1, "artifact": "cshard1-0"}
    g.run_calib_shard(cfg, plan, plan["shards"][0], art / "cshard1-0", time.time() - 1, i0)
    assert i0["done"] == [] and len(i0["skipped"]) == len(plan["shards"][0])
    for k, keys in enumerate(plan["shards"][1:], 1):
        restore_base()
        ik = {"kind": "gh_calib", "shard": k, "wave": 1, "artifact": f"cshard1-{k}"}
        g.run_calib_shard(cfg, plan, keys, art / f"cshard1-{k}", time.time() + 3600, ik)
        assert sorted(ik["done"]) == sorted(keys)
    left = g.calib_leftovers(plan, g.load_calib_outputs(art), 2)
    assert sorted(left["todo"]) == sorted(plan["shards"][0])
    for k, keys in enumerate(left["shards"]):
        restore_base()
        ik = {"kind": "gh_calib", "shard": k, "wave": 2, "artifact": f"cshard2-{k}"}
        g.run_calib_shard(cfg, plan, keys, art / f"cshard2-{k}", time.time() + 3600, ik)
        assert sorted(ik["done"]) == sorted(keys)

    # ④ publish-finalize：全部命中缓存 → 绝不能启动合成引擎 → 与单机 _mini_calibration 完全一致
    restore_base()
    final_pack = tmp_path / "final_vp"
    saved_cache = tmp_path / "vcal_cache"

    def no_start(self):
        raise AssertionError("publish-finalize 启动了合成引擎（校准任务应该全部命中缓存）")

    monkeypatch.setattr(GPTSoVITSBackend, "start", no_start)
    final_man = g.finalize_publish_core(cfg, plan, art, final_pack, layout, settings, time.time() + 3600,
                                        save_cache=saved_cache, refetch=False, self_check=True,
                                        extra_config=extra, part_bytes=30_000_000)
    assert final_man["calibration"]["calibrated"] is True
    assert final_man["calibration"]["audition_refs"] == single_block["audition"]["n_refs"]
    project, backend = g.open_voice(cfg)
    got_block = SEL.identical_block(project, backend)
    assert not SEL.identical_stale(project, backend)
    assert got_block["speed"] == single_block["speed"]
    assert got_block["weights"] == single_block["weights"]
    assert got_block["weights_version"] == single_block["weights_version"]
    assert got_block["ref_prior"] == single_block["ref_prior"]
    assert got_block["ref_prior_version"] == single_block["ref_prior_version"]
    assert got_block["audition"] == single_block["audition"]

    # ⑤ old_cache 全部命中时 calib-run 也不启动合成引擎
    restore_base()
    ic = {"kind": "gh_calib", "shard": 0, "wave": 1, "artifact": "cshard1-cached"}
    g.run_calib_shard(cfg, plan, plan["shards"][0], tmp_path / "cached_cal", time.time() + 3600, ic, old_cache=saved_cache)
    assert sorted(ic["done"]) == sorted(plan["shards"][0]) and ic["fresh_seconds"] == {}

    # ⑥ 校准分片少了文件能被 verify_calib_dir 查出来
    c1_info = json.loads((art / "cshard1-1" / "calib_done.json").read_text(encoding="utf-8"))
    victim = next(iter(c1_info["files"]))
    (art / "cshard1-1" / "select_deep" / victim).unlink()
    assert g.verify_calib_dir(art / "cshard1-1", c1_info)
