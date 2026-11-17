# Method 작성용 추가 자료 전달 가이드

작성일: 2026-10-25

현재 `sources/results_csv/final/appendix/protocol/`의 학습·평가 문서와 관련 소스를 검토한 결과, ReLATE의 핵심 연산과 공통 추론 수식은 작성할 수 있다. 이 문서는 **남은 확인에 필요한 최소 자료**를 정리한 것이다. 새로운 실험이나 전체 코드 저장소를 요구하는 것은 아니다.

추가 파일은 기존 `protocol/` 아래에 원래 경로를 보존해 넣거나, 하위 폴더를 만들어 넣어주면 된다. 간단한 README에 원래 경로와 최종 결과 run에서 사용한 파일인지 표시해주면 좋다. 실행 환경이 없어도 소스와 설정을 검토할 수 있다.

## 1. 실제 최종 run 설정

### 전달할 것

다음 중 하나:

- **권장:** inheritance/override가 모두 적용된 최종 merged config 한 개.
- 또는 `configs/default.yaml`과 `configs/pal/vitl_roberta/token_k512.yaml`, 그리고 이 두 파일 외에 실제로 상속하거나 override한 설정.

가능하면 최종 결과를 만든 실행 명령도 함께 적어준다. 저장된 run config나 checkpoint metadata에 최종 설정이 있다면 그것으로 대체할 수 있다. 대용량 checkpoint 자체는 필요 없다.

### 확인할 내용

- K, pooling 방식과 pooling temperature, contrastive temperature.
- Token-level flags 및 feature layer pair.
- `projector_dim`, `structure_lambda`, mixup, `topk`, `sim_exponent`, fixed-anchor 관련 옵션.
- `drop_duplicates`, `n_dup_samples`, text maximum length.

### 필요한 이유

현재 소스는 여러 ablation과 baseline을 지원한다. Constructor defaults만으로 최종 ReLATE run의 설정을 확정할 수 없다. 문서에 적힌 K=512, pooling temperature=0.03, contrastive temperature=0.05 및 추가 모듈/loss 비활성화를 실제 run과 연결하려는 목적이다.

특히 caption 캐시에 약 414K개가 있다는 것과 학습에 모두 사용한다는 것은 다르다. 제공 trainer는 설정에 따라 image당 caption 수를 제한하므로, 82K pair 설정과 caption 선정 방식을 함께 확인한다.

## 2. Image encoder wrapper / feature extraction 경계

### 전달할 것

- `src/models/backbones/`에서 실제 `load_lvm` 구현이 있는 파일.
- 해당 함수가 호출하는 DINOv2 wrapper/feature extractor 파일.
- Token을 slice하거나 CLS/register를 제거하는 별도 helper가 있다면 해당 함수도 포함.

### 확인할 내용

- 학습 및 classification/retrieval 입력이 patch-only인지, CLS/register를 포함한 token sequence인지.
- 선택한 layer가 실제 어느 block/output에 해당하는지.
- Dense inference에서 prefix를 제거하는 처리와 학습 입력의 관계.

### 필요한 이유

현재 문서는 이미지 입력을 patch tokens라고 표현하지만, `FeatureStore`는 wrapper의 sequence를 그대로 보존하고 trainer 주석은 CLS 포함을 언급한다. 이것은 오류 판정이 아니라 **실제 입력 범위 확인**이다.

확인 후 Preliminaries의 token 설명, Method의 $\mathbf Z_i^v$, Algorithm 1 설명을 실제 구현과 맞춘다. 만약 global token이 포함된다면 “patch tokens only”라고 쓰지 않는다.

## 3. Text encoder / tokenizer / dataset tokenization

### 전달할 것

- 실제 `load_llm`, `load_tokenizer` 구현 및 호출되는 wrapper.
- `ImageTextDataset.apply_tokenizer`가 있는 파일 또는 실제 caption dataset의 tokenization 함수.
- Padding/truncation/max length를 정하는 collate/helper가 별도 파일이면 관련 부분.

### 확인할 내용

- Text special tokens를 유지하는지 별도로 제외하는지.
- Padding, truncation, maximum length와 attention mask의 생성 방식.
- Token features를 추출할 때와 mask를 다시 만들 때 같은 tokenization 규칙을 사용하는지.

### 이미 확인된 내용

ASP는 attention mask가 0인 위치를 softmax에서 제외한다. 다만 제공된 코드에는 special tokens를 별도로 제거하는 경로가 없으며, tokenizer/dataset 코드가 없어 실제 생성 범위는 확정하지 않았다.

### 필요한 이유

본문에서 유효 token 집합 또는 token 수를 정확하게 정의하고, padding을 제외한 ASP 수식을 설명하기 위해 필요하다. 특수 토큰을 반드시 제거해야 한다는 제안은 아니다.

## 4. Alignment 상속 클래스

### 전달할 것

- `src/models/alignment/base_alignment_layer.py`.
- 그 클래스가 추가 trainable submodule을 생성한다면 해당 정의.

### 확인할 내용과 이유

제공된 `PALAlignmentLayer`는 standard 설정에서 anchors만 학습하도록 구성되어 있고, `CLIPLoss`의 temperature도 trainable parameter가 아니다. 상속 클래스까지 확인하면 **“only the anchors are optimized”**라는 문장을 확정할 수 있다.

전체 factory를 추가로 가져올 필요는 없지만, factory가 설정을 변경하거나 module을 덧붙이는 방식이라면 그 부분도 포함한다.

## 5. ReferItGame 평가 경로

### 전달할 것

- 실제 ReferItGame evaluation runner와 dataset/annotation loader.
- 최종 test 평가에 사용한 실행 명령 또는 config.
- Annotation을 별도로 변환했다면 변환 스크립트 또는 입출력 형식과 split 출처 설명.

### 확인할 내용

- Test split 정의와 expression/GT region 또는 box의 연결.
- Image resize, coordinate 변환, pointing hit 판정.
- Flickr30k/RefCOCOg와 같은 patch–text scoring 및 upsampling 경로를 사용하는지.

### 필요한 이유

`eval_protocols.md`는 ReferItGame도 `grounding_refcoco.py`에 연결하지만, 제공된 해당 파일은 RefCOCO/RefCOCO+/RefCOCOg만 지원한다. ReferItGame 경로는 아직 확인하지 못했다.

공통 dense scoring 수식 자체는 현재 파일로 작성 가능하다. 이 자료는 세 grounding datasets에 같은 설명을 적용해도 되는지와 dataset별 평가 차이를 확인하기 위한 것이다.

## 6. 전달 메모 예시

```text
main run:
- merged_config.yaml: Table 1/2의 standard ReLATE 설정
- command.txt: seed 42 실행 명령; 44/123은 seed만 변경

backbones/:
- vision.py: load_lvm 및 DINOv2 feature wrapper
- language.py: load_llm / load_tokenizer

datasets/:
- image_text_dataset.py: apply_tokenizer / collate

alignment/:
- base_alignment_layer.py

evaluation/:
- grounding_referit.py: ReferItGame test 평가
- referit_loader.py: annotation 연결 및 좌표 처리
- referit_command.txt
```

위 파일명은 **구성 예시**이며 실제 저장소의 이름을 바꿀 필요는 없다. 설명을 새로 길게 쓰기보다 실제 코드와 실행 설정을 전달하는 편이 정확하다.

## 지금 추가로 없어도 되는 것

- 새 실험 결과 또는 재학습.
- 전체 feature cache, 데이터셋 이미지, 전체 checkpoint.
- 모든 baseline 구현.
- 전체 pathology 평가 코드 및 모든 실험 variant 설정.

Optimizer/LR, validation split, prompt 목록, benchmark split, baseline 공정 비교, pathology protocol, hardware/software 등은 Experimental Setup 작성 시 별도로 확인한다. 기존 자료에서 이미 확인되는 항목을 제외하고 그때 필요한 누락분만 요청할 예정이다.

## 관련 검토 문서

- [학습·평가 protocol 검토](protocol_review_20261025.md)
- [Method 개정 방향](method_review_20261025.md)
