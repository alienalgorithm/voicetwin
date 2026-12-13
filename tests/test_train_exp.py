"""research/训练实测/train_exp.py（老师的录音在 GitHub 上真的训练 V5、实测比较设置）的整套流程，用 tests/fake_gptsovits.py 的
替身走一遍（不联网、不用真的 GPT-SoVITS）：准备素材（按 id 填核对好的文字）→ 打包 → 每次在「新的机器」上还原、训练，
时间到了在存完一轮以后停下、下一次接着练（不从头练）→ 练完写 DONE.json → 准备打分 → 两个分片打分 → 第二轮的候选 →
汇总。还核对 .github/workflows/train-real.yml 就是脚本生成的那份。"""

import importlib.util
import json
import os
import shutil
from pathlib import Path

import pytest

from conftest import make_lecture
from fake_gptsovits import build_fake_root
from test_gptsovits_fake import needs_fake_python

ROOT = Path(__file__).resolve().parents[1]
EXP_PATH = ROOT / "research" / "训练实测" / "train_exp.py"


def _load():
    spec = importlib.util.spec_from_file_location("train_exp", EXP_PATH)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_workflow_file_is_generated_by_the_script():
    exp = _load()
    wf_path = ROOT / ".github" / "workflows" / "train-real.yml"
    assert wf_path.read_text(encoding="utf-8") == exp.workflow_yaml(), \
        "改了 train_exp.py 的工作流：运行 python research/训练实测/train_exp.py workflow > .github/workflows/train-real.yml"
    import yaml

    jobs = yaml.safe_load(wf_path.read_text(encoding="utf-8"))["jobs"]
    trains = [f"train-{n}" for n in range(1, exp.N_TRAIN + 1)]
    assert jobs["train-1"]["needs"] == "prep"
    for a, b in zip(trains, trains[1:]):   # 一台接一台；上一台练完（done=true）以后的都跳过
        assert jobs[b]["needs"] == a and jobs[b]["if"] == f"needs.{a}.outputs.done == 'false'"
        assert jobs[b]["timeout-minutes"] < 360
    assert set(trains) <= set(jobs["warm"]["needs"]) and "contains(needs.*.outputs.done, 'true')" in jobs["warm"]["if"]
    assert jobs["eval1"]["strategy"]["matrix"]["shard"] == list(range(exp.R1_SHARDS))
    assert len(exp.round1_specs(list(range(1, 9)), list(range(1, 21)))) == exp.R1_SHARDS   # 默认：一台做一个候选
    # 下载几 GB 的打包状态以后都要核对全不全、不全就重新下载（11-25 train-4：4 份只下来 3 份，下载那一步却没报错）
    wf = yaml.safe_load(wf_path.read_text(encoding="utf-8"))
    assert wf["permissions"] == {"contents": "write", "actions": "read"}   # gh run download 要读 Artifacts
    for name in trains + ["warm", "eval1", "eval2"]:
        steps = jobs[name]["steps"]
        i = next(k for k, s in enumerate(steps) if str(s.get("uses", "")).startswith("actions/download-artifact"))
        assert steps[i].get("continue-on-error") is True, name
        art = steps[i]["with"]["name"]
        if name == "train-1":
            assert steps[i].get("if") == "needs.prep.outputs.resume_run == ''"
            assert 'bash "$CI_SH" fetch "${{ needs.prep.outputs.resume_art || \'prep\' }}" /mnt/w/dl "${{ needs.prep.outputs.resume_run }}"' == steps[i + 1]["run"]
        elif name in ("eval1", "eval2"):
            assert steps[i].get("if") == "needs.prep.outputs.resume_art != 'models-warm'", name
            assert 'bash "$CI_SH" fetch models-warm /mnt/w/dl "${{ needs.prep.outputs.resume_art == \'models-warm\' && needs.prep.outputs.resume_run || \'\' }}"' == steps[i + 1]["run"], name
        else:
            assert steps[i + 1]["run"] == f'bash "$CI_SH" fetch {art} /mnt/w/dl', name
        assert steps[i + 1]["env"]["GH_TOKEN"] == "${{ github.token }}", name
        assert "--restore /mnt/w/dl" in steps[i + 2]["run"], name
    assert set(jobs["prep"]["outputs"]) == {"resume_run", "resume_art"}
    # 12-13：train-3..12 跳过时，eval1 / plan2 / eval2 都必须写 !cancelled()，否则 GitHub Actions 隐式 success() 会沿依赖链把它们全跳过
    for name in ("warm", "eval1", "plan2", "eval2", "report"):
        assert "!cancelled()" in str(jobs[name].get("if", "")), f"{name} 缺少 !cancelled()"


def test_verify_pack_catches_missing_or_broken_parts(tmp_path):
    """11-25 train-4：state-3 打包了 4 份（6.29 GB），下载下来只有 3 份，tar 读到一半「Unexpected EOF」，接力断了。
    现在打包时记下每一份的名字、字节数、sha256，解开以前先核对：少一份、短了、内容不对都说清楚，不解开。"""
    exp = _load()
    src = tmp_path / "dl" / "state"
    src.mkdir(parents=True)
    parts = []
    for i, data in enumerate([b"a" * 10, b"b" * 10, b"c" * 10, b"d" * 3]):
        p = src / f"state.tar.{i:03d}"
        p.write_bytes(data)
        parts.append({"name": p.name, "bytes": len(data), "sha256": exp.sha256(p)})
    (src / "mtimes.json").write_text(json.dumps({"kind": "state", "files": {}, "parts": parts}), encoding="utf-8")
    got, man, problems = exp.verify_pack(tmp_path / "dl")
    assert problems == [] and [p.name for p in got] == [x["name"] for x in parts] and man == src / "mtimes.json"
    assert exp.main(["verify", "--restore", str(tmp_path / "dl")]) == 0

    (src / "state.tar.003").unlink()                       # 和 train-4 一样：最后一份没下下来
    _g, _m, problems = exp.verify_pack(src)
    assert problems and "少了 state.tar.003" in problems[0]
    assert exp.main(["verify", "--restore", str(src)]) == 1
    with pytest.raises(SystemExit, match="不全"):
        exp.unpack(src)

    (src / "state.tar.003").write_bytes(b"d")              # 短了
    assert "字节" in exp.verify_pack(src)[2][0]
    (src / "state.tar.003").write_bytes(b"xyz")            # 一样长，内容不对
    assert "sha256" in exp.verify_pack(src)[2][0]
    (src / "state.tar.003").write_bytes(b"ddd")
    (src / "state.tar.004").write_bytes(b"e")              # 多出来一份
    assert "多出来" in exp.verify_pack(src)[2][0]

    # 以前的打包没有记每一份：只看编号是不是从 000 起连着的
    (src / "mtimes.json").write_text(json.dumps({"kind": "state", "files": {}}), encoding="utf-8")
    assert exp.verify_pack(src)[2] == []
    (src / "state.tar.002").unlink()
    assert "不连着" in exp.verify_pack(src)[2][0]
    assert exp.verify_pack(tmp_path / "空的")[2]


def test_download_helper_is_not_shadowed():
    """12-11：生成工作流下载步骤的函数也叫 `_fetch`，盖掉了下载录音的 `_fetch(url, dst)`，prep 一开始就 TypeError。
    （整套流程的测试用 --texts、不下载录音，抓不到，所以单独核对。）"""
    import inspect

    exp = _load()
    assert list(inspect.signature(exp._fetch).parameters) == ["url", "dst"]
    assert list(inspect.signature(exp._fetch_steps).parameters) == ["art"]


def test_stop_guard_trusts_this_machines_own_epoch_time():
    """11-25 train-3：这台机器比前两台慢一倍，音色第 6 轮练了 150 分钟，只剩 136 分钟；按以前几轮的中位数（73 分钟）
    接着练第 7 轮，136 分钟后到时间被停下，这半轮白练。现在这台机器自己量到的更慢时用它（宁可早停，下一台早开始）。"""
    exp = _load()
    hist = {"lora": [5026.0, 5173.4, 4215.2, 4374.5, 4363.0, 9001.2]}   # 11-25 实测的六轮（秒）
    g = exp.StopGuard(None, None, 0.0, {"lora": 8, "gpt": 20}, hist, 0.0, 1.0)
    assert g.estimate("lora") == 4374.5                    # 只看中位数：73 分钟（以前的算法）
    g.local["lora"] = [9001.2]
    assert g.estimate("lora") == 9001.2                    # 这台机器自己量到 150 分钟
    assert 1.1 * g.estimate("lora") > 136 * 60             # → 存完第 6 轮就停，不白练第 7 轮
    g.local["lora"] = [4000.0]
    assert g.estimate("lora") == 4374.5                    # 这台快：还是按中位数（宁可早停）
    assert g.estimate("gpt") is None


def test_default_variant_matches_the_teachers_8gb_plan():
    """default 训练方式（处理器上）和老师的 8 GB 显卡上程序自己算的一样：音色 LoRA 每批 1 条、8 轮；语气 GPT 每批 4 条、20 轮，
    都是每轮存一个（素材按这次的大小：约 1160 条、145 分钟）。app_cpu 什么都不改：处理器上程序自己算的语气每批 1 条。"""
    from voicetwin.backends import gptsovits as g

    exp = _load()

    def plan(gpu, half, user):
        lora = g.plan_lora("v5dev", gpu[0], gpu[1], is_half=half, mode="identical", n_clips=1160, user=user)
        p = g.plan_training(1160, 145.0, gpu[0], gpu[1], is_half=half, mode="identical", user=user, lora=lora,
                            mixed_text=True, n_val=20)
        return (lora["batch_size"], lora["epochs"], lora["save_every"], p["gpt_batch_size"], p["gpt_epochs"],
                p["gpt_save_every"])

    teacher = plan((7.96, 6.8), True, {})
    assert teacher == (1, 8, 1, 4, 20, 1)
    assert plan((0.0, None), False, exp.VARIANTS["default"]["train"]) == teacher
    assert plan((0.0, None), False, exp.VARIANTS["app_cpu"]["train"])[3] == 1


def test_candidates_and_round_one_grid():
    exp = _load()
    specs = exp.round1_specs(list(range(1, 9)), list(range(1, 21)))
    assert len(specs) == 18 and "s8-g20" in specs and "s1-g5" in specs and "base-g10" in specs and "s6-g20" not in specs
    c = exp.Cand("s4-g15@1.6")
    assert (c.lora, c.gpt, c.cfg, c.id, c.pair, c.base) == (4, 15, 1.6, "s4-g15-c1.6", "s4-g15", False)
    b = exp.Cand("base-g10")
    assert b.base and b.cfg is None and b.id == "base-g10" and exp.Cand("s8-g20@auto").spec == "s8-g20"
    with pytest.raises(SystemExit):
        exp.Cand("s8")
    # 练的轮数和默认不一样时：最后一轮一定在内
    assert exp.round1_specs([1, 2, 3], [1, 2, 3, 4]) == ["s1-g4", "s2-g4", "s3-g4", "base-g4"]


@pytest.mark.skipif(os.name == "nt", reason="打包用 bash、tar、split（只在 GitHub 的 Linux 机器上用）")
@needs_fake_python
def test_prep_train_resume_eval_report(tmp_path, monkeypatch):
    from voicetwin import workflows as wf
    from voicetwin.backends.gptsovits import GPTSoVITSBackend
    from voicetwin.config import load_config
    from voicetwin.data.subtitles import parse_subtitles
    from voicetwin.utils.progress import CANCEL

    monkeypatch.setenv("EXPECT_VERSION", "v5dev")
    monkeypatch.setenv("FAKE_GSV_EPOCH_SLEEP", "0.8")
    monkeypatch.setenv("FAKE_GSV_CLIP_SLEEP", "0.001")
    monkeypatch.setattr(GPTSoVITSBackend, "ensure_users_pth", lambda self: None)   # 不往这个 Python 里写 users.pth
    monkeypatch.setattr(GPTSoVITSBackend, "_gpu_memory", lambda self, quick=False: (0.0, None, "test"))  # 和 GitHub 一样没有显卡
    monkeypatch.setattr(GPTSoVITSBackend, "POLL_SECONDS", 0.05)
    exp = _load()
    gsv = build_fake_root(tmp_path / "g" / "GPT-SoVITS-fake")
    src = tmp_path / "src"
    make_lecture(src / "第1课.wav", repeats=2, with_srt=False)
    make_lecture(tmp_path / "cues" / "第1课.wav", repeats=2, with_srt=True)   # 同一段录音的字幕（只用来编「核对好的文字」）
    cues = parse_subtitles(tmp_path / "cues" / "第1课.srt")

    # 「以前转录时」切出来的片段（id 和这个路径有关）→ 逐句文字（和 build_texts.py 的字段一样）
    cfg0 = load_config(overrides={"workspace": str(tmp_path / "ws0"), "speaker_encoder": "mfcc",
                                  "prepare": {"asr": {"engine": "none"}, "proofcheck": "off"}}, user_config=False)
    wf.run_prepare(cfg0, "probe", [str(src)])
    texts = []
    for r in wf.open_project(cfg0, "probe", must_exist=True).load_manifest():
        s, e = r["start"], r["start"] + r["duration"]
        words = "".join(c.text for c in cues if min(e, c.end) - max(s, c.start) > 0.3 * (c.end - c.start))
        texts.append({"id": r["id"], "录音": "第1课.wav", "开始秒": r["start"], "秒": r["duration"], "文字": words,
                      "来源": "测试", "对齐质量": "好" if words else "没有对上"})
    texts[1]["对齐质量"] = "不连续"                       # 对齐不好的不用来训练
    texts[2]["id"] = texts[2]["id"][:-4] + "9999"           # id 对不上：按时间对上
    (tmp_path / "texts.json").write_text(json.dumps(texts, ensure_ascii=False), encoding="utf-8")

    work = tmp_path / "vt"
    extra = {"speaker_encoder": "mfcc",
             "backends": {"gptsovits": {"startup_timeout": 60, "train": {"lora_epochs": 3, "gpt_epochs": 4}}}}
    common = ["--work", str(work), "--gsv", str(gsv), "--sv-dir", str(tmp_path / "sv"), "--port", "19941",
              "--extra-config", json.dumps(extra), "--out", str(tmp_path / "out")]
    run = lambda *a: exp.main([*a, *common])

    assert run("prep", "--src", str(src), "--texts", str(tmp_path / "texts.json"), "--pack", str(tmp_path / "p/prep")) == 0
    prep = json.loads((work / "exp" / "prep.json").read_text(encoding="utf-8"))
    assert prep["match"]["by_id"] == len(texts) - 1 and prep["match"]["by_time"] == 1 and prep["match"]["unmatched_texts"] == 0
    assert prep["confirmed"] and prep["applied_texts"] == sum(1 for t in texts if t["对齐质量"] == "好")
    assert any(x["why"] == "对齐质量：不连续" for x in prep["not_used"])
    assert prep["counts"]["val"] >= 1 and prep["counts"]["train"] >= 8

    def fresh_machine():
        shutil.rmtree(work, ignore_errors=True)
        for d in ("logs", "SoVITS_weights_v5dev", "GPT_weights_v5dev"):
            shutil.rmtree(gsv / d, ignore_errors=True)

    prev = tmp_path / "p/prep"
    for n in range(1, 11):
        fresh_machine()
        assert run("train", "--job", f"train-{n}", "--restore", str(prev), "--pack", str(tmp_path / f"p/t{n}"),
                   "--budget-min", "0.06", "--poll", "0.2") == 0
        assert not CANCEL.is_set()
        if (work / "exp" / "DONE.json").exists():
            prev = tmp_path / f"p/t{n}/models"
            break
        prev = tmp_path / f"p/t{n}/state"
    runs = json.loads((work / "exp" / "train_runs.json").read_text(encoding="utf-8"))
    assert runs[-1]["result"] == "done" and len(runs) >= 2 and all(r["result"] == "stopped" for r in runs[:-1])
    assert runs[0]["plan_state"] != "continue" and all(r["plan_state"] == "continue" for r in runs[1:])  # 接着练，没有从头练
    assert all(r["why_stopped"] for r in runs[:-1])
    for a, b in zip(runs, runs[1:]):   # 每一台都接着上一台存下的那一轮
        assert b["epochs_before"] == a["epochs_after"]
    assert runs[-1]["epochs_after"] == {"lora": 3, "gpt": 4}
    assert not list((gsv / "logs").rglob("old_runs"))
    s2 = (work / "workspace" / "老师" / "logs" / "gsv_s2_train_v5dev.log").read_text(encoding="utf-8")
    starts = [int(x.rsplit(" ", 1)[1]) for x in s2.splitlines() if x.startswith("start training from epoch")]
    assert starts[0] == 1 and len(starts) == len(runs) and starts == sorted(starts)
    assert "你指定的" in runs[0]["plan"]   # 训练方式的设置用上了（素材这么少时每批条数被素材条数封顶，见下一个测试）
    models = json.loads((work / "workspace" / "老师" / "models.json").read_text(encoding="utf-8"))["gptsovits"]
    assert len(models["sovits"]) == 3 and len(models["gpt"]) == 4

    # 准备打分（打包给分片用）→ 第一轮两个分片（各在新的机器上）→ 第二轮 → 汇总
    fresh_machine()
    assert run("eval", "--warm", "--restore", str(prev), "--pack", str(tmp_path / "p/warm"), "--no-sv-download",
               "--no-asr", "--eval-out", str(tmp_path / "res/warm")) == 0
    for s in range(2):
        fresh_machine()
        assert run("eval", "--round", "1", "--shard", str(s), "--shards", "2", "--restore", str(tmp_path / "p/warm"),
                   "--no-sv-download", "--no-asr", "--eval-out", str(tmp_path / "res/r1")) == 0
    got = {p.stem: json.loads(p.read_text(encoding="utf-8")) for p in (tmp_path / "res/r1").glob("*.json")
           if not p.name.startswith("shard_")}
    assert set(got) == {"s1-g4", "s2-g4", "s3-g4", "base-g4"} and all(c["status"] == "ok" for c in got.values())
    assert all(c["result"]["n_items"] == prep["counts"]["val"] for c in got.values())
    assert got["base-g4"]["base"] and got["base-g4"]["files"]["sovits"] == "s2Gv5dev.pth"
    assert run("plan", "--results", str(tmp_path / "res/r1"), "--plan-out", str(tmp_path / "res/plan2.json")) == 0
    plan = json.loads((tmp_path / "res/plan2.json").read_text(encoding="utf-8"))
    assert plan["specs"] and all("@" in s or s.startswith("s6-") for s in plan["specs"])
    m = plan["matrix"][0]
    fresh_machine()
    assert run("eval", "--round", "2", "--shard", "0", "--cands", m["cands"], "--restore", str(tmp_path / "p/warm"),
               "--no-sv-download", "--no-asr", "--eval-out", str(tmp_path / "res/r2")) == 0
    # 第二轮的 cfg_rate 真的发给了引擎（第一轮是 auto：不发，引擎用官方默认）
    calls = [json.loads(x)["req"] for x in (gsv / "_fake_api_calls.jsonl").read_text(encoding="utf-8").splitlines()]
    want = {exp.Cand(c).cfg for c in m["cands"].split(",") if not exp.Cand(c).base} - {None}
    assert want <= {c.get("cfg_rate") for c in calls}
    shutil.copytree(work / "exp", tmp_path / "res" / "exp", dirs_exist_ok=True)
    assert run("report", "--results", str(tmp_path / "res")) == 0
    data = json.loads((tmp_path / "out" / "结果.json").read_text(encoding="utf-8"))
    ranked = [r for r in data["rows"] if r["名次"]]
    assert len(ranked) >= 5 and ranked[0]["名次"] == 1 and data["done"]["epochs"] == {"lora": 3, "gpt": 4}
    md = (tmp_path / "out" / "结果.md").read_text(encoding="utf-8")
    assert "| 1 |" in md and "train-1" in md and "按 id 对上" in md


def test_resume_config_and_torch_weights_only_env(tmp_path, monkeypatch):
    """12-12：train-5 续训语气 GPT 时，PyTorch 2.7 默认 weights_only=True 拦住了 Lightning 断点里的 pathlib.PosixPath；
    核对 GPTSoVITSBackend.env() 显式设 TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD=1 并去掉冲突变量，同时核对续跑配置解析。"""
    from voicetwin import workflows as wf
    from voicetwin.backends.gptsovits import GPTSoVITSBackend
    from voicetwin.config import load_config

    exp = _load()
    f = tmp_path / "续跑.txt"
    f.write_text("# 注释\n运行编号：48872361503\n续跑存档：state-4\n训练方式：default\n", encoding="utf-8")
    assert exp.resolve_resume("default", resume_file=f) == ("48872361503", "state-4")
    assert exp.resolve_resume("lora16", resume_file=f) == ("", "")           # 不同训练方式不误用
    assert exp.resolve_resume("lora16", "12345", "state-2", resume_file=f) == ("12345", "state-2")  # 手动参数优先
    f.write_text("# 留空就是从头练\n运行编号：\n续跑存档：\n", encoding="utf-8")
    assert exp.resolve_resume("default", resume_file=f) == ("", "")
    with pytest.raises(SystemExit):
        exp.resolve_resume("default", "abc", "state-4", resume_file=f)
    with pytest.raises(SystemExit):
        exp.resolve_resume("default", "12345", "../bad", resume_file=f)
    out_file = tmp_path / "gh_out.txt"
    monkeypatch.setenv("GITHUB_OUTPUT", str(out_file))
    f.write_text("运行编号：48872361503\n续跑存档：state-4\n", encoding="utf-8")
    assert exp.main(["resume-info", "--variant", "default", "--resume-file", str(f)]) == 0
    txt = out_file.read_text(encoding="utf-8")
    assert "resume_run=48872361503\n" in txt and "resume_art=state-4\n" in txt
    # 仓库里实际的 续跑.txt 能被解析
    r_run, r_art = exp.resolve_resume("default")
    assert r_run == "" or (r_run.isdigit() and r_art)

    # GPT-SoVITS 子进程环境必须打开 TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD=1，且不能与 TORCH_FORCE_WEIGHTS_ONLY_LOAD 同时存在
    monkeypatch.setenv("TORCH_FORCE_WEIGHTS_ONLY_LOAD", "1")
    cfg = load_config(overrides={"workspace": str(tmp_path / "ws"),
                                 "backends": {"gptsovits": {"root": str(tmp_path / "gsv")}}}, user_config=False)
    (tmp_path / "gsv").mkdir()
    proj = wf.open_project(cfg, "test")
    env = GPTSoVITSBackend(cfg, proj).env()
    assert env.get("TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD") == "1"
    assert "TORCH_FORCE_WEIGHTS_ONLY_LOAD" not in env
