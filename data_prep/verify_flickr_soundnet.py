"""Flickr-SoundNet(HF 미러) 내용 검증 — §4.3 audio<->image 평가셋으로 쓸 수 있는지.

미러(UnFaZeD07/FlickrSoundNet)는 데이터셋 카드가 비어 있어 내용이 문서화되어 있지 않다.
원 배포(Senocak et al. 2018)가 "5k image-sound pairs + XML annotations (3 annotators)"라고
기술한 것과 실제가 맞는지, 그리고 표준 테스트 split(test_list.txt, 250행)의 ID가 실제로
들어 있는지를 확인한다.

  python verify_flickr_soundnet.py <root>

확인 항목
  1. Data/ 안의 오디오·이미지 확장자 분포와 개수
  2. ID(= 파일 stem) 기준 오디오<->이미지 **쌍**이 성립하는 비율
  3. Annotations/ XML 개수와 스키마 (bbox type: object / ambient sound)
  4. test_list.txt 250개 ID가 Data/ 에 존재하는 비율  <- 이게 가장 중요
  5. 오디오 샘플레이트·길이 분포 (BEATs 는 16 kHz / 10 s 전제)
"""
import collections
import os
import sys
import xml.etree.ElementTree as ET

AUDIO_EXT = (".wav", ".mp3", ".flac", ".m4a")
IMAGE_EXT = (".jpg", ".jpeg", ".png")


def walk(root):
    out = []
    for dirpath, _, files in os.walk(root):
        for f in files:
            out.append(os.path.join(dirpath, f))
    return out


def stem(path):
    """Flickr id = 파일명에서 확장자와 frame 접미사를 뗀 것."""
    b = os.path.basename(path)
    b = os.path.splitext(b)[0]
    for suf in ("_frame1", "_frame", "-frame1"):
        if b.endswith(suf):
            b = b[: -len(suf)]
    return b


def main(root):
    print(f"root: {root}\n")

    # ── 1. 전체 구조
    allf = walk(root)
    top = collections.Counter(
        os.path.relpath(p, root).split(os.sep)[0] for p in allf
    )
    print("── 최상위 구성 ──")
    for k, v in top.most_common():
        print(f"  {k:24s} {v:,} files")

    ext = collections.Counter(os.path.splitext(p)[1].lower() for p in allf)
    print("\n── 확장자 ──")
    for k, v in ext.most_common(10):
        print(f"  {k or '(없음)':10s} {v:,}")

    auds = [p for p in allf if p.lower().endswith(AUDIO_EXT)]
    imgs = [p for p in allf if p.lower().endswith(IMAGE_EXT)]
    xmls = [p for p in allf if p.lower().endswith(".xml")]
    print(f"\n  오디오 {len(auds):,} / 이미지 {len(imgs):,} / XML {len(xmls):,}")

    # ── 2. 쌍 성립 여부
    a_ids, i_ids = {stem(p) for p in auds}, {stem(p) for p in imgs}
    both = a_ids & i_ids
    print("\n── ID 쌍 ──")
    print(f"  오디오 ID {len(a_ids):,} / 이미지 ID {len(i_ids):,} / **쌍 {len(both):,}**")
    if a_ids:
        print(f"  오디오 중 이미지 있는 비율: {100 * len(both) / len(a_ids):.1f}%")
    if not both:
        print("  ⚠ 쌍이 하나도 없다 — stem 규칙이 다를 수 있다. 샘플:")
        for p in auds[:3]:
            print(f"      audio: {os.path.relpath(p, root)}  -> stem={stem(p)}")
        for p in imgs[:3]:
            print(f"      image: {os.path.relpath(p, root)}  -> stem={stem(p)}")

    # ── 3. XML 스키마
    if xmls:
        print("\n── XML 주석 ──")
        try:
            r = ET.parse(xmls[0]).getroot()
            fn = r.findtext("file_name") or r.findtext(".//file_name")
            types = [b.text for b in r.iter() if b.tag in ("type", "name")]
            print(f"  샘플 {os.path.basename(xmls[0])}: file_name={fn}")
            print(f"  태그: {sorted({e.tag for e in r.iter()})[:12]}")
            print(f"  type/name 값: {collections.Counter(types).most_common(5)}")
        except Exception as e:
            print(f"  파싱 실패: {type(e).__name__}: {e}")

    # ── 4. 표준 테스트 split 커버리지 (가장 중요)
    tl = os.path.join(root, "test_list.txt")
    if os.path.exists(tl):
        ids = [stem(l.strip()) for l in open(tl) if l.strip()]
        have = [i for i in ids if i in a_ids and i in i_ids]
        a_only = [i for i in ids if i in a_ids and i not in i_ids]
        print("\n── test_list.txt (표준 250쌍) ──")
        print(f"  목록 {len(ids)}개 / 오디오+이미지 모두 있음 **{len(have)}**")
        print(f"  오디오만 {len(a_only)} / 둘 다 없음 {len(ids) - len(have) - len(a_only)}")
        print(f"  => 커버리지 {100 * len(have) / max(len(ids), 1):.1f}%")
        if len(have) < len(ids):
            miss = [i for i in ids if i not in both][:5]
            print(f"  누락 예: {miss}")
    else:
        print("\n  test_list.txt 없음 — 다운로드 확인 필요")

    # ── 5. 오디오 포맷
    if auds:
        print("\n── 오디오 포맷 (앞 100개 헤더) ──")
        try:
            import soundfile as sf
            srs, durs = collections.Counter(), []
            for p in auds[:100]:
                try:
                    inf = sf.info(p)
                    srs[inf.samplerate] += 1
                    durs.append(inf.frames / inf.samplerate)
                except Exception:
                    pass
            print(f"  샘플레이트: {dict(srs)}")
            if durs:
                print(f"  길이: min={min(durs):.2f}s max={max(durs):.2f}s "
                      f"mean={sum(durs) / len(durs):.2f}s")
                print(f"  >= 10s 비율: {100 * sum(d >= 10 for d in durs) / len(durs):.0f}%"
                      "   (10s 미만이면 BEATs 패딩 마스크 필요)")
        except ImportError:
            print("  soundfile 없음 — 건너뜀")
    print("\nFLICKR_SOUNDNET_VERIFY_DONE")


if __name__ == "__main__":
    if len(sys.argv) < 2:
        sys.exit(__doc__)
    main(sys.argv[1])
