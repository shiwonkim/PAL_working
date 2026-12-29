"""추출된 오디오의 실제 길이가 json `duration` 과 맞는지 헤더만 읽어 검증한다.

왜 필요한가 (confirm #03 §3): 오디오 패딩 마스크를 `min(duration, clip_seconds)` 로
만들기로 합의했는데, `as_final.json` 의 `duration` 은 AudioSet 메타데이터 유래지 파일에서
측정한 값이 아니다. 둘이 어긋나면 마스크가 틀린다 (json 10.0 / 실제 3초 -> 7초가 무음인데
마스크는 전부 valid).

토큰 1개 = 16 프레임 = 160 ms 이고 BEATs `forward_padding_mask` 가 `.all(-1)` 이므로
160 ms 미만의 오차는 토큰을 바꾸지 못한다. 따라서 임계값은 0.16 s.

`soundfile.info()` 는 헤더의 frames/samplerate 만 읽어 디코딩이 없다 (O(1)). 92,586개
전수 검증이 값싸다.

  python verify_audio_durations.py wavcaps <audio_dir> <as_final.json> [blacklist ...]
  python verify_audio_durations.py clotho  <clotho_root>

clotho 모드는 "모든 클립이 clip_seconds 이상"(= 패딩 없음 -> 사이드카 미생성)이라는
합의된 가정을 assert 한다. 가정이 깨지면 마스크 없이 패딩이 생겨 조용히 틀린다.
"""
import json
import os
import sys

import soundfile as sf

CLIP_SECONDS = 10.0
TOL = 0.16                      # 토큰 1개 = 16 frames x 10 ms
EXTS = (".flac", ".wav", ".mp3")


def _dur(path):
    i = sf.info(path)
    return i.frames / i.samplerate, i.samplerate, os.path.splitext(path)[1]


def _resolve(audio_dir, clip_id):
    stem = clip_id[:-4] if clip_id.endswith(".wav") else clip_id
    for ext in EXTS:
        p = os.path.join(audio_dir, stem + ext)
        if os.path.exists(p):
            return p
    return None


def _norm(x):
    return x[:-5] if x.endswith(".flac") else (x[:-4] if x.endswith((".wav", ".mp3")) else x)


def wavcaps(audio_dir, captions_json, blacklists):
    d = json.load(open(captions_json))
    data = d["data"] if isinstance(d, dict) and "data" in d else d
    banned = set()
    for bl in blacklists:
        b = json.load(open(bl))
        banned.update(_norm(x) for x in (b.get("AudioSet", []) if isinstance(b, dict) else b))
    kept = [e for e in data if _norm(e["id"]) not in banned]
    print(f"post-blacklist: {len(kept):,}  (기대 92,586)")

    mism, missing, exts, srs = [], 0, {}, {}
    for e in kept:
        p = _resolve(audio_dir, e["id"])
        if p is None:
            missing += 1
            continue
        try:
            dur, sr, ext = _dur(p)
        except Exception as exc:                 # 손상 파일
            mism.append((e["id"], float(e["duration"]), None, repr(exc)[:40]))
            continue
        exts[ext] = exts.get(ext, 0) + 1
        srs[sr] = srs.get(sr, 0) + 1
        expect = min(float(e["duration"] or 0.0), CLIP_SECONDS)
        if abs(dur - expect) > TOL:
            mism.append((e["id"], expect, round(dur, 3), ""))

    print(f"missing audio  : {missing:,}")
    print(f"확장자 분포     : {exts}        <- 양 서버 상호 보고 대상")
    print(f"샘플레이트 분포 : {srs}        <- 양 서버 상호 보고 대상")
    print(f"\n불일치(>{TOL}s): {len(mism):,}")
    if mism:
        worst = sorted(
            (m for m in mism if m[2] is not None),
            key=lambda m: abs(m[2] - m[1]), reverse=True
        )[:10]
        print(f"  최대 편차: {max(abs(m[2]-m[1]) for m in mism if m[2] is not None):.3f}s")
        print("  상위 10:")
        for i, (cid, exp, got, err) in enumerate(worst):
            print(f"    {i+1:2d}. {cid}  json={exp}  file={got}  delta={abs(got-exp):.3f}")
        bad = [m for m in mism if m[2] is None]
        if bad:
            print(f"  디코딩 불가 {len(bad)}건: {[b[0] for b in bad[:5]]}")
    print("\n판정:", "OK — duration 기반 마스크 그대로 사용 가능"
          if not mism else "불일치 있음 — sf.info 길이 기반으로 전환 검토 (confirm #03 §3)")
    print("DURATION_VERIFY_DONE")


def clotho(root):
    worst, n, exts, srs = (None, 1e9), 0, {}, {}
    for split in ("development", "validation", "evaluation"):
        dirp = os.path.join(root, split)
        if not os.path.isdir(dirp):
            print(f"  {split}: 디렉토리 없음 — 건너뜀")
            continue
        for f in os.listdir(dirp):
            if not f.lower().endswith(EXTS):
                continue
            dur, sr, ext = _dur(os.path.join(dirp, f))
            exts[ext] = exts.get(ext, 0) + 1
            srs[sr] = srs.get(sr, 0) + 1
            n += 1
            if dur < worst[1]:
                worst = (f"{split}/{f}", dur)
    print(f"clips={n:,}  확장자={exts}  샘플레이트={srs}")
    print(f"최단 클립: {worst[0]}  {worst[1]:.3f}s   (clip_seconds={CLIP_SECONDS})")
    # 합의 (confirm #03 §4): 가정이 아니라 강제. 깨지면 사이드카 없이 패딩이 생긴다.
    assert worst[1] >= CLIP_SECONDS, (
        f"Clotho 최단 클립 {worst[1]:.3f}s < clip_seconds {CLIP_SECONDS}s — "
        "'패딩 없음' 가정이 깨졌다. 마스크 사이드카가 필요하다."
    )
    print("판정: OK — 전부 clip_seconds 이상, 패딩 없음 -> 사이드카 미생성 정당")
    print("DURATION_VERIFY_DONE")


if __name__ == "__main__":
    if len(sys.argv) < 3:
        sys.exit(__doc__)
    if sys.argv[1] == "wavcaps":
        wavcaps(sys.argv[2], sys.argv[3], sys.argv[4:])
    elif sys.argv[1] == "clotho":
        clotho(sys.argv[2])
    else:
        sys.exit(__doc__)
