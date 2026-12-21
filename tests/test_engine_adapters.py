import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

from engines import (
    EngineSpec,
    ExLlamaV3Adapter,
    IkLlamaAdapter,
    NinferAdapter,
    StrataAdapter,
    TinyCoderAdapter,
    select_ninfer_archive_parts,
)
from engines.ninfer_adapter import build_extract_shell_cmd


def test_ninfer_tar_zst_split_selection():
    assets = [
        {"name": "ninfer-windows-x64-cuda12.9-sm75.zip"},
        {"name": "ninfer-linux-x64-cuda13.4-sm75-80-86-89-120a-2026-12-21.1.tar.zst.001"},
        {"name": "ninfer-linux-x64-cuda12.9-sm60-61-70-75-80-86-89-2026-12-21.1.tar.zst.002"},
        {"name": "ninfer-linux-x64-cuda12.9-sm60-61-70-75-80-86-89-2026-12-21.1.tar.zst.001"},
    ]
    parts = select_ninfer_archive_parts(assets, prefer_cuda="12.9")
    assert [p["name"][-3:] for p in parts] == ["001", "002"]
    assert "cuda12.9" in parts[0]["name"]
    cmd = build_extract_shell_cmd([p["name"] for p in parts], "/tmp/ninfer")
    assert "tar --zstd -xf -" in cmd
    assert "cat " in cmd


def test_tinycoder_rejects_qwen4exp_on_legacy_and_full_ctx():
    adapter = TinyCoderAdapter()
    ok_leg, reason_leg = adapter.validate_spec(
        EngineSpec(engine="tinycoder", model_id="Qwen4-35B-A3B", model_path="/m", lane="legacy_2k", context_size=2048)
    )
    assert not ok_leg
    assert "Legacy-2K" in reason_leg

    ok_full, reason_full = adapter.validate_spec(
        EngineSpec(engine="tinycoder", model_id="Qwen4-35B-A3B", model_path="/m", lane="lane1_single_turn", context_size=32768)
    )
    assert not ok_full
    assert "2048" in reason_full

    ok_ink, _ = adapter.validate_spec(
        EngineSpec(engine="tinycoder", model_id="Inkling-2-Mini", model_path="/m", lane="lane1_single_turn", context_size=32768)
    )
    assert ok_ink
    _, env, _ = adapter.build_command(
        EngineSpec(engine="tinycoder", model_id="Inkling-2-Mini", model_path="/m", context_size=32768)
    )
    assert env["TINYCODER_INKLING_GPU"] == "1"


def test_ik_llama_blocks_rtr_and_unsloth_xl():
    adapter = IkLlamaAdapter()
    ok_rtr, _ = adapter.validate_spec(
        EngineSpec(engine="ik_llama", model_id="Qwen4", model_path="/m.gguf", extra_args=["-rtr"])
    )
    assert not ok_rtr
    ok_xl, _ = adapter.validate_spec(
        EngineSpec(engine="ik_llama", model_id="Qwen4", model_path="/unsloth/Qwen4-UD-IQ2_XL.gguf")
    )
    assert not ok_xl
    ok_good, _ = adapter.validate_spec(
        EngineSpec(engine="ik_llama", model_id="Qwen4", model_path="/models/Qwen4-IQ4_XS.gguf")
    )
    assert ok_good


def test_strata_sm75_perf_and_exllamav3_gguf_guard():
    strata = StrataAdapter()
    cmd, env, flags = strata.build_command(
        EngineSpec(engine="strata", model_id="Qwen4", model_path="/m.strata", ple_gguf="/ple.gguf", extra_env={"STRATA_SM75_PERF": "0"})
    )
    assert env["STRATA_SM75_PERF"] == "0"
    assert "--ple-gguf" in cmd
    assert "STRATA_SM75_PERF=0" in flags

    exl3 = ExLlamaV3Adapter()
    ok_gguf, _ = exl3.validate_spec(EngineSpec(engine="exllamav3", model_id="Q", model_path="/m.gguf"))
    assert not ok_gguf
    ok_dir, _ = exl3.validate_spec(EngineSpec(engine="exllamav3", model_id="Q", model_path="/models/exl3_dir"))
    assert ok_dir
