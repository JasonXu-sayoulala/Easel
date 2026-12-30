#!/usr/bin/env python3
"""voicestudio_tts.py — 本地 VoiceStudio (OmniVoice) TTS 配音适配器（纯标准库）。

把文字合成为语音：逐句调用本地 VoiceStudio 后端的 OpenAI 兼容接口
`POST {VOICESTUDIO_URL}/v1/audio/speech`，拼接为一条 mp3/wav/m4a，
并可按句写出 SRT 字幕、输出耗时/实时率报告。无需任何云端 Key。

前置条件：
  1. 本机 VoiceStudio 已启动（默认 http://127.0.0.1:3900，`/health` 返回 ok）；
  2. OmniVoice 模型已下载并接受许可（在 VoiceStudio 设置页 / `voicestudio models install`）；
  3. 已用 Web「声音克隆」或 CLI 克隆出音色 profile：
       voicestudio voices clone --name <名字> --language zh \
           --audio <参考音频.wav> --ref-text "<参考音频文本>"
     记住返回的 profile id 或名字，填到 `--voice` 或环境变量 `VOICE_VOICE_ID`。

配置（环境变量或 Easel 根目录 .env；脚本会从当前目录向上找 .env）：
  VOICESTUDIO_URL       默认 http://127.0.0.1:3900（也支持 VOICESTUDIO_BASE_URL）
  VOICE_VOICE_ID        默认音色 profile id/name（也支持 VOICESTUDIO_VOICE）
  VOICESTUDIO_MODEL     默认 tts-1（OpenAI 别名，VoiceStudio 自动路由到当前 TTS 引擎）
  VOICESTUDIO_LANGUAGE  默认 zh

子命令：
  health   检查 VoiceStudio 后端是否在线
  voices   列出可用音色 profile
  speak    合成语音：--text/--file → -o（逐句合成 + 拼接 + 可选 SRT/报告）

用法示例：
  python skills/shared/scripts/voicestudio_tts.py health
  python skills/shared/scripts/voicestudio_tts.py voices
  python skills/shared/scripts/voicestudio_tts.py speak \
      --text "孩子想说的话，其实很简单。" --voice <profile_id> -o out.mp3
  python skills/shared/scripts/voicestudio_tts.py speak --file narration.txt \
      --voice <profile_id> -o voice.mp3 --subtitle voice.srt --report report.json
"""
from __future__ import annotations

import argparse
import json
import os
import re
import shutil
import socket
import subprocess
import sys
import tempfile
import time
import urllib.error
import urllib.request
from pathlib import Path

DEFAULT_URL = "http://127.0.0.1:3900"
DEFAULT_MODEL = "tts-1"
DEFAULT_LANGUAGE = "zh"


def _die(msg: str, code: int = 1) -> "NoReturn":  # type: ignore[valid-type]
    print(f"ERROR: {msg}", file=sys.stderr)
    sys.exit(code)


# ── 环境与配置 ──────────────────────────────────────────────────────
def _load_env_file() -> None:
    """从当前目录向上找 .env 并加载（不覆盖已有环境变量）。"""
    for directory in (Path.cwd(), *Path.cwd().parents):
        env_file = directory / ".env"
        if not env_file.is_file():
            continue
        try:
            lines = env_file.read_text(encoding="utf-8").splitlines()
        except OSError:
            return
        for raw in lines:
            line = raw.strip()
            if not line or line.startswith("#"):
                continue
            if line.startswith("export "):
                line = line[len("export "):].strip()
            if "=" not in line:
                continue
            key, value = line.split("=", 1)
            key = key.strip()
            value = value.strip()
            if len(value) >= 2 and value[0] == value[-1] and value[0] in {"'", '"'}:
                value = value[1:-1]
            if key and key not in os.environ:
                os.environ[key] = value
        return


def _base_url(cli_url: str | None = None) -> str:
    url = (cli_url or os.environ.get("VOICESTUDIO_URL")
           or os.environ.get("VOICESTUDIO_BASE_URL") or DEFAULT_URL).strip()
    url = url.rstrip("/")
    if url.endswith("/v1"):
        url = url[:-3]
    return url


def _has_ffmpeg() -> bool:
    return shutil.which("ffmpeg") is not None


def _probe_duration(path: Path) -> float:
    if shutil.which("ffprobe") is None:
        return -1.0
    cmd = ["ffprobe", "-v", "quiet", "-print_format", "json", "-show_format", str(path)]
    try:
        proc = subprocess.run(cmd, capture_output=True, text=True, timeout=60)
    except (OSError, subprocess.SubprocessError):
        return -1.0
    if proc.returncode != 0:
        return -1.0
    try:
        return float(json.loads(proc.stdout).get("format", {}).get("duration", 0) or 0)
    except (json.JSONDecodeError, ValueError, TypeError):
        return -1.0


def _http_get_json(url: str, timeout: float = 15.0) -> dict:
    req = urllib.request.Request(url, headers={"Accept": "application/json"})
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            return json.loads(resp.read().decode("utf-8"))
    except urllib.error.HTTPError as exc:
        body = exc.read().decode("utf-8", "replace")[:400]
        raise RuntimeError(f"HTTP {exc.code} {url}: {body}") from exc
    except (urllib.error.URLError, socket.timeout, OSError) as exc:
        raise RuntimeError(f"无法连接 VoiceStudio（{url}）：{exc}") from exc


def _request_speech(base_url: str, payload: dict, timeout: float) -> bytes:
    url = f"{base_url}/v1/audio/speech"
    data = json.dumps(payload, ensure_ascii=False).encode("utf-8")
    req = urllib.request.Request(
        url, data=data, method="POST",
        headers={"Content-Type": "application/json", "Accept": "audio/mpeg, audio/*"},
    )
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            audio = resp.read()
    except urllib.error.HTTPError as exc:
        body = exc.read().decode("utf-8", "replace")[:600]
        raise RuntimeError(f"VoiceStudio 合成失败 HTTP {exc.code}：{body}") from exc
    except (urllib.error.URLError, socket.timeout, OSError) as exc:
        raise RuntimeError(f"VoiceStudio 请求失败/超时（{timeout:.0f}s）：{exc}") from exc
    if not audio:
        raise RuntimeError("VoiceStudio 返回空音频")
    return audio


# ── 音频/字幕工具 ──────────────────────────────────────────────────
def _read_text(args) -> str:
    if args.file:
        p = Path(args.file).expanduser()
        if not p.is_file():
            _die(f"文本文件不存在: {p}", code=2)
        text = p.read_text(encoding="utf-8")
    else:
        text = args.text or ""
    text = text.strip()
    if not text:
        _die("待合成文本为空（--text 或 --file 至少给一个非空内容）", code=2)
    return text


def _split_sentences(text: str) -> list[str]:
    """按中英文句末标点/换行切句（逐句合成 → 可精确对齐 SRT 与耗时统计）。"""
    parts = re.split(r"(?<=[。！？!?；;\n])", text)
    return [s.strip() for s in parts if s and s.strip()]


def _srt_ts(sec: float) -> str:
    if sec < 0:
        sec = 0.0
    ms = int(round(sec * 1000))
    h, ms = divmod(ms, 3600000)
    m, ms = divmod(ms, 60000)
    s, ms = divmod(ms, 1000)
    return f"{h:02d}:{m:02d}:{s:02d},{ms:03d}"


def _concat_mp3(parts: list[Path], out: Path) -> None:
    if len(parts) == 1:
        shutil.copyfile(parts[0], out)
        return
    if not _has_ffmpeg():
        _die("逐句合成后需 ffmpeg 拼接，但未找到 ffmpeg。", code=3)
    with tempfile.TemporaryDirectory() as d:
        lst = Path(d) / "list.txt"
        lst.write_text("".join(f"file '{p.resolve()}'\n" for p in parts), encoding="utf-8")
        cmd = ["ffmpeg", "-y", "-hide_banner", "-loglevel", "error",
               "-f", "concat", "-safe", "0", "-i", str(lst), "-c", "copy", str(out)]
        proc = subprocess.run(cmd, capture_output=True, text=True)
        if proc.returncode != 0:  # 编码参数不一致时重编码兜底
            cmd = ["ffmpeg", "-y", "-hide_banner", "-loglevel", "error",
                   "-f", "concat", "-safe", "0", "-i", str(lst),
                   "-c:a", "libmp3lame", "-b:a", "192k", str(out)]
            proc = subprocess.run(cmd, capture_output=True, text=True)
            if proc.returncode != 0:
                _die(f"ffmpeg 拼接失败:\n{proc.stderr.strip()}", code=4)


def _transcode(src: Path, dst: Path, fmt: str) -> None:
    if not _has_ffmpeg():
        _die(f"--format {fmt} 需要 ffmpeg 转码，但未找到 ffmpeg。", code=3)
    cmd = ["ffmpeg", "-y", "-hide_banner", "-loglevel", "error",
           "-i", str(src), str(dst)]
    proc = subprocess.run(cmd, capture_output=True, text=True)
    if proc.returncode != 0:
        _die(f"ffmpeg 转码失败:\n{proc.stderr.strip()}", code=4)


# ── 子命令 ────────────────────────────────────────────────────────
def cmd_health(args) -> int:
    base = _base_url(args.url)
    try:
        info = _http_get_json(f"{base}/health")
    except RuntimeError as exc:
        _die(str(exc), code=3)
    print(f"VoiceStudio 在线：{base}  {json.dumps(info, ensure_ascii=False)}")
    return 0 if info.get("status") == "ok" else 2


def cmd_voices(args) -> int:
    base = _base_url(args.url)
    try:
        data = _http_get_json(f"{base}/v1/audio/voices")
    except RuntimeError as exc:
        _die(str(exc), code=3)
    if args.json:
        print(json.dumps(data, ensure_ascii=False, indent=2))
        return 0
    voices = data.get("voices") if isinstance(data, dict) else None
    if voices is None and isinstance(data, dict):
        for key in ("profiles", "voice_profiles", "items", "data"):
            if isinstance(data.get(key), list):
                voices = data[key]
                break
    if isinstance(voices, list) and voices:
        profiles = [v for v in voices
                    if isinstance(v, dict) and v.get("type") not in (None, "openai_alias")]
        if not profiles:
            profiles = [v for v in voices if isinstance(v, dict)]
        print(f"可用音色 profile（{base}，共 {len(profiles)} 个）：")
        for p in profiles:
            pid = p.get("id") or p.get("voice_id") or p.get("profile_id") or ""
            name = p.get("name") or p.get("display_name") or ""
            lang = p.get("language") or ""
            kind = p.get("kind") or p.get("type") or ""
            print(f"  {pid:<12} {name} [{kind}/{lang}]")
    else:
        print(f"VoiceStudio 返回 JSON（未识别 voices 字段）：{json.dumps(data, ensure_ascii=False)[:800]}")
    return 0


def cmd_speak(args) -> int:
    text = _read_text(args)
    out = Path(args.output).expanduser().resolve()
    out.parent.mkdir(parents=True, exist_ok=True)
    fmt = args.format
    if fmt == "auto":
        fmt = out.suffix.lstrip(".").lower() or "mp3"
    if fmt not in ("mp3", "wav", "m4a"):
        _die(f"不支持的输出格式: {fmt}（支持 mp3/wav/m4a）", code=2)
    subtitle = Path(args.subtitle).expanduser().resolve() if args.subtitle else None
    if subtitle:
        subtitle.parent.mkdir(parents=True, exist_ok=True)
    report_path = Path(args.report).expanduser().resolve() if args.report else None
    if report_path:
        report_path.parent.mkdir(parents=True, exist_ok=True)

    base = _base_url(args.url)
    voice = (args.voice or os.environ.get("VOICE_VOICE_ID")
             or os.environ.get("VOICESTUDIO_VOICE") or "").strip()
    if not voice:
        _die("未指定音色：请传 --voice <profile_id/name>，或设 VOICE_VOICE_ID / VOICESTUDIO_VOICE。"
             "可用 `voicestudio_tts.py voices` 查看已克隆音色。", code=2)
    model = args.model or os.environ.get("VOICESTUDIO_MODEL") or DEFAULT_MODEL
    language = args.language or os.environ.get("VOICESTUDIO_LANGUAGE") or DEFAULT_LANGUAGE
    num_step = args.num_step
    if num_step is None:
        env_step = (os.environ.get("VOICESTUDIO_NUM_STEP") or "").strip()
        if env_step:
            try:
                num_step = int(env_step)
            except ValueError:
                _die(f"VOICESTUDIO_NUM_STEP 不是整数: {env_step}", code=2)
    if num_step is not None and not (1 <= num_step <= 128):
        _die(f"--num-step 超出范围: {num_step}（1–128；GGUF 引擎支持 1–64）", code=2)

    if args.no_split:
        sents = [text.strip()]
    else:
        sents = _split_sentences(text) or [text.strip()]
    split_note = "整段单次请求" if args.no_split else f"{len(sents)} 句"
    print(f"→ VoiceStudio {base} | model={model} | voice={voice} | lang={language} | {split_note}"
          + (f" | num_step={num_step}" if num_step is not None else ""), file=sys.stderr)

    t_all = time.perf_counter()
    with tempfile.TemporaryDirectory() as d:
        parts: list[Path] = []
        rows: list[dict] = []
        for i, s in enumerate(sents):
            pm = Path(d) / f"p{i:03d}.mp3"
            payload = {
                "model": model,
                "voice": voice,
                "input": s,
                "response_format": "mp3",
                "language": language,
            }
            if args.speed is not None and abs(args.speed - 1.0) > 1e-9:
                payload["speed"] = args.speed
            if args.instruct:
                payload["instruct"] = args.instruct
            if num_step is not None:
                payload["num_step"] = num_step
            if args.chunk_duration is not None:
                payload["chunk_duration"] = args.chunk_duration
            if args.chunk_threshold is not None:
                payload["chunk_threshold"] = args.chunk_threshold
            t0 = time.perf_counter()
            audio = _request_speech(base, payload, timeout=args.timeout)
            elapsed = time.perf_counter() - t0
            pm.write_bytes(audio)
            dur = _probe_duration(pm)
            rows.append({
                "index": i + 1, "text": s, "bytes": len(audio),
                "generation_seconds": round(elapsed, 3),
                "audio_seconds": round(dur, 3) if dur >= 0 else None,
            })
            dur_s = f"{dur:.2f}s" if dur >= 0 else "?"
            print(f"  [{i + 1}/{len(sents)}] 生成 {elapsed:.2f}s → 音频 {dur_s}  "
                  f"{s[:24]}", file=sys.stderr)
            parts.append(pm)

        joined = out if fmt == "mp3" else Path(d) / "joined.mp3"
        _concat_mp3(parts, joined)
        if subtitle:
            lines_srt, t = [], 0.0
            for i, (s, row) in enumerate(zip(sents, rows), 1):
                dur = row["audio_seconds"]
                if dur is None or dur <= 0:
                    dur = max(1.0, len(s) / 4.5)
                lines_srt.append(f"{i}\n{_srt_ts(t)} --> {_srt_ts(t + dur)}\n{s}\n")
                t += dur
            subtitle.write_text("\n".join(lines_srt), encoding="utf-8")
        if fmt != "mp3":
            _transcode(joined, out, fmt)

    total_gen = time.perf_counter() - t_all
    dur = _probe_duration(out)
    kb = out.stat().st_size / 1024
    if dur > 0:
        rtf = total_gen / dur
        print(f"✅ {out}  ({kb:.0f} KB, {dur:.2f}s, 本地 VoiceStudio 音色 {voice})")
        print(f"⏱ 生成耗时 {total_gen:.2f}s / 音频 {dur:.2f}s → 实时率 RTF={rtf:.2f}x"
              f"（1s 音频需 {rtf:.2f}s，{len(sents)} 句）")
    else:
        print(f"✅ {out}  ({kb:.0f} KB, 时长未知(无 ffprobe)，本地 VoiceStudio 音色 {voice})")
        print(f"⏱ 生成耗时 {total_gen:.2f}s（{len(sents)} 句）")
    if subtitle:
        print(f"✅ 字幕 {subtitle}")

    if report_path:
        rep = {
            "base_url": base, "model": model, "voice": voice, "language": language,
            "format": fmt, "output": str(out), "subtitle": str(subtitle) if subtitle else None,
            "num_step": num_step,
            "no_split": bool(args.no_split),
            "chunk_duration": args.chunk_duration,
            "chunk_threshold": args.chunk_threshold,
            "audio_seconds": round(dur, 3) if dur > 0 else None,
            "total_generation_seconds": round(total_gen, 3),
            "rtf": round(total_gen / dur, 3) if dur > 0 else None,
            "sentences": rows,
        }
        report_path.write_text(json.dumps(rep, ensure_ascii=False, indent=2), encoding="utf-8")
        print(f"✅ 报告 {report_path}")
    return 0


# ── argparse ──────────────────────────────────────────────────────
def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(
        prog="voicestudio_tts.py",
        description="本地 VoiceStudio (OmniVoice) TTS 配音适配器（REST /v1/audio/speech）",
    )
    sub = ap.add_subparsers(dest="cmd", metavar="<子命令>")

    p = sub.add_parser("health", help="检查 VoiceStudio 后端是否在线")
    p.add_argument("--url", help="VoiceStudio 地址（默认读 VOICESTUDIO_URL 或 http://127.0.0.1:3900）")
    p.set_defaults(func=cmd_health)

    p = sub.add_parser("voices", help="列出 VoiceStudio 可用音色 profile")
    p.add_argument("--url", help="VoiceStudio 地址")
    p.add_argument("--json", action="store_true", help="输出原始 JSON")
    p.set_defaults(func=cmd_voices)

    p = sub.add_parser("speak", help="逐句合成语音并拼接（可选 SRT 字幕/耗时报告）")
    g = p.add_mutually_exclusive_group(required=True)
    g.add_argument("-t", "--text", help="要合成的文本")
    g.add_argument("-f", "--file", help="从文本文件读取内容（长文本推荐）")
    p.add_argument("-o", "--output", required=True, help="输出音频路径（扩展名 mp3/wav/m4a）")
    p.add_argument("-v", "--voice", help="VoiceStudio 音色 profile id 或名字（默认读 VOICE_VOICE_ID / VOICESTUDIO_VOICE）")
    p.add_argument("--url", help="VoiceStudio 地址")
    p.add_argument("--model", help="模型别名（默认 tts-1，VoiceStudio 自动路由到当前 TTS 引擎）")
    p.add_argument("--language", help="语言代码（默认 zh）")
    p.add_argument("--speed", type=float, default=None, help="语速（0.25–4.0，默认 1.0）")
    p.add_argument("--instruct", default="", help="风格标签/指令（OmniVoice 用 [laughter] 等标签）")
    p.add_argument("--num-step", type=int, default=None,
                   help="解码步数（仅 GGUF 引擎生效，1–64，默认 32；越少越快、音质略降；也可设 VOICESTUDIO_NUM_STEP）")
    p.add_argument("--no-split", action="store_true",
                   help="整段文本单次请求，不按标点逐句切分（长文案更快；字幕只会有一条，需自行对齐）")
    p.add_argument("--chunk-duration", type=float, default=None,
                   help="长文本内部每段时长秒数（仅 OmniVoice GGUF 使用）")
    p.add_argument("--chunk-threshold", type=float, default=None,
                   help="超过多少秒音频时长后启用内部切块（仅 OmniVoice GGUF 使用，默认 750 帧≈30s）")
    p.add_argument("--subtitle", help="输出分句 SRT 字幕到此路径（--no-split 时仅一条）")
    p.add_argument("--format", choices=["auto", "mp3", "wav", "m4a"], default="auto",
                   help="输出格式（默认按扩展名；wav/m4a 需 ffmpeg 转码）")
    p.add_argument("--timeout", type=float, default=900.0, help="单句请求超时秒数（CPU 较慢，默认 900）")
    p.add_argument("--report", help="把逐句耗时/RTF 报告写入 JSON 文件")
    p.set_defaults(func=cmd_speak)
    return ap


def main(argv: list[str] | None = None) -> int:
    for stream in (sys.stdout, sys.stderr):
        try:
            stream.reconfigure(encoding="utf-8", errors="replace")
        except Exception:  # noqa: BLE001
            pass
    _load_env_file()
    ap = build_parser()
    args = ap.parse_args(argv)
    if not getattr(args, "cmd", None):
        ap.print_help()
        return 0
    return args.func(args)


if __name__ == "__main__":
    sys.exit(main())
