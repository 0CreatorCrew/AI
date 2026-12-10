# 고형제 수율 일탈 분석·관리 AI 서비스

![python](https://img.shields.io/badge/python-3.12-blue)
![langchain](https://img.shields.io/badge/LangChain-OpenAI-1C3C3C)
![qdrant](https://img.shields.io/badge/Qdrant-dense-DC244C)

수율 일탈의 근본원인 분석(RCA) 결과를 받아 KGMP·SOP 원문을 근거로 시정조치(CA)·예방조치(PA) 초안을 만들고, 사람이 승인하는 RAG입니다.

## 배경

의약품 제조에서 수율 일탈이 생기면 원인을 조사하고, 시정조치와 예방조치를 세우고, 그 효과를 확인해야 합니다. 조치마다 근거가 필요하지만, 약 400쪽의 고시와 사내 SOP에서 관련 조항을 직접 찾아 대조하는 데는 시간이 걸립니다. 문장 생성만 AI에 맡기면 원문에 없는 내용이 조치로 들어갈 수 있어서, AI는 원문을 찾아 초안을 쓰고 근거가 없는 조치는 보류하며, 최종 판단은 사람이 합니다.

### 전체 프로젝트에서의 위치

| 저장소 | 맡은 일 |
|---|---|
| [Pharma-Manufacturing](https://github.com/thisischeese/Pharma-Manufacturing) | 수율 데이터 탐색(EDA)과 RCA 노트북 |
| **AI (이 저장소)** | **근거 문서 적재, CAPA 검토 노트북** |
| [BE](https://github.com/0CreatorCrew/BE) | 일탈·RCA·CAPA 업무 API와 에이전트. 적재한 문서를 검색 |
| [FE](https://github.com/0CreatorCrew/FE) | 수율 대시보드와 보고서 검토 화면 |

## Overview

RCA에서 채택한 원인마다 문서를 검색해 CA·PA 초안을 만들고, 인용과 근거를 검증한 뒤 사람이 두 단계에 걸쳐 승인합니다. 근거가 부족한 조치는 보류합니다.

| 용어 | 뜻 |
|---|---|
| RCA | 일탈의 근본원인을 찾는 분석 |
| 수정 (즉시 조치) | 이미 발생한 문제를 바로 처리하는 조치 (격리, 재작업 등). 원인은 그대로 남습니다 |
| CA (시정조치) | 확인된 근본원인을 없애 같은 대상에서 재발을 막는 조치 |
| PA (예방조치) | 같은 원인이 생길 수 있는 **다른 대상**(다른 라인·제품·원료)에 미리 하는 조치 |
| KGMP | 의약품 제조 및 품질관리기준 |

## Features

- 원문 인용: 조치마다 원문 구절과 출처를 함께 표시합니다. KGMP는 PDF 쪽 번호와 상위 조항도 보여 줍니다.
- 인용 검증: 검색 결과에 없는 구절을 인용하면 오류로 처리합니다. 병합 셀이나 쪽 경계 때문에 원문 확인이 필요한 구절은 인용에서 제외합니다.
- 근거 검증: 모델이 조치의 대상·행위·조건·주기를 인용 원문과 다시 대조합니다. 뒷받침되지 않으면 `제안 보류`로 표시합니다.
- 2단계 승인: CA·PA 초안과 유효성 평가 예시를 따로 승인합니다. 반려하면 해당 단계만 다시 생성합니다.
- 폴더 단위 적재: PDF 폴더를 Qdrant에 올리면 다음 검색부터 근거로 사용합니다.

## RCA 예시: 제품 17 · 배치 370

CAPA 검토의 입력이 되는 RCA 결과입니다. 전체 분석은 [RCA_product17_batch370.ipynb](notebooks/rca_batches/RCA_product17_batch370.ipynb)에 있습니다.

| 항목 | 결과 |
|---|---|
| 판정 | **수율 이상(경고)**: 수율 96.69% (경고 하한 97.37%, 일탈 하한 96.67%) |
| 손실 | 이론 960,000정 중 31,814정. 셋업 폐기가 15,380정(48%)으로 가장 큼 |
| 조사 | 6M 가설 14개 → 배치에서 관찰된 4개 → 통계 검정 후 1개 채택 |
| 채택 가설 | 충전 장치 속도를 43회 변경 (제품 중앙값 10회, 수율과의 스피어만 ρ = -0.48, Holm p = 1.2e-12) |
| **채택 원인 (R1)** | **제품별로 검증된 초기 셋업 설정값(충전 깊이·압축력 레시피)이 정립되어 있지 않음** |
| 개선 추정 | 셋업 폐기를 제품 중앙값으로 줄이면 수율 약 97.76% (단순 산술) |

통계로 확인한 것은 속도 변경 횟수와 수율 저하의 연관성입니다. 설정값이 정립되지 않았다는 R1은 5 Why의 추정이므로 SOP와 셋업 기록으로 확인해야 합니다.

## CAPA 예시

위 RCA와 별개인 예시입니다.

원인(예시 입력): 혼합분말 용기의 개방 시간이 길어 투입 수분이 높아짐

① 근거 검색: 위 원인으로 실제 검색했을 때 SOP에서 1순위로 나온 구절입니다.

> **SOP-TBL-YLD-001 v0.9 · 6.2 분말 대기·투입**
> 1. 혼합분말은 밀폐 용기로 대기·이송한다.
> 2. 호퍼가 준비된 뒤 용기 뚜껑을 열고 바로 투입한다. 개방 시간은 3분 이내로 한다.

② CA·PA 초안: 승인 화면 형식을 보여 주려고 위 구절로 직접 쓴 예시입니다. 모델 출력이 아닙니다.

| | 초안 | 생성 근거 |
|---|---|---|
| 수정 | 개방 시간이 3분을 넘은 용기의 분말은 투입을 멈추고 격리한다. | SOP 6.2 |
| CA | 해당 라인 작업지시서에 "호퍼 준비 확인 후 개봉" 단계와 개봉·투입 시각 기록 칸을 추가하여, 호퍼 준비 전 개봉을 막는다. | SOP 6.2 |
| PA | 같은 혼합분말을 쓰는 다른 타정 라인과 흡습성 원료 공정에도 개봉·투입 시각 기록을 적용하고, 3분 초과 건을 점검한다. | SOP 6.2 |

수정은 원인을 없애지 않으므로 CA·PA와 따로 표시합니다. 직접 근거를 찾지 못한 조치는 초안 칸에 `제안 보류`로 표시됩니다.

## Tech Stack

| 구분 | 사용 기술 |
|---|---|
| LLM | OpenAI `gpt-4o-mini` (temperature 0, 구조화 출력) |
| Embedding | `intfloat/multilingual-e5-small` (revision 고정) |
| Vector DB | Qdrant (코사인 유사도, 전수 비교) |
| PDF 파싱 | KGMP: kordoc · SOP 등: PyMuPDF·pypdf |
| UI | JupyterLab, ipywidgets |
| 추적 (선택) | LangSmith |
| 환경 관리 | uv, Python 3.12 |

## Architecture

```mermaid
flowchart TD
  subgraph 적재
    K[data/KGMP] --> KP[kordoc 파싱]
    S[data/SOP] --> SP[절·문장 단위 분할]
    KP --> Q[(Qdrant)]
    SP --> Q
  end

  R[RCA 결과] --> A[채택 원인 확인]
  A --> H[원인별 근거 검색]
  Q --> H
  H --> D[CA·PA 초안 생성]
  D --> V[인용·근거 검증]
  V --> P1{1차 승인}
  P1 -->|반려| D
  P1 -->|승인| H2[조치별 근거 검색]
  Q --> H2
  H2 --> E[유효성 평가 예시 생성]
  E --> P2{2차 승인}
  P2 -->|반려| E
  P2 -->|승인| Z[검토 완료]
```

채택된 원인이 없거나 모든 조치가 보류되면 검토를 종료합니다.

## 근거 문서

| 폴더 | 문서 | 쪽수 | Qdrant 별칭 | [BE](https://github.com/0CreatorCrew/BE) 검색 함수 |
|---|---|---:|---|---|
| `data/KGMP` | 의약품 제조 및 품질관리에 관한 규정 (제2024-87호) | 343 | `capa_kgmp` | `search_kgmp` |
| `data/KGMP` | 의약품의 품목허가·신고·심사 규정 (제2026-74호) | 55 | `capa_kgmp` | `search_kgmp` |
| `data/SOP` | 타정 수율 일탈 대응 표준작업절차서 (SOP-TBL-YLD-001 v0.9) | 5 | `capa_sop` | `search_sop` |

## Directory Structure

```
├── data/
│   ├── KGMP/                     # 식약처 고시 원문
│   └── SOP/                      # 표준작업절차서 원문
├── notebooks/
│   ├── CAPA.ipynb                # CAPA 검토 (메인)
│   └── rca_batches/              # RCA 결과 예시 (제품 17 · 배치 370)
├── scripts/
│   ├── build_kordoc_corpus.py    # KGMP PDF → 검색 자료
│   ├── capa_passages.py          # 본문·표를 인용 단위로 변환
│   ├── capa_sources.py           # 임베딩·Qdrant 색인·검색
│   ├── upload_rag.py             # 폴더 단위 적재
│   └── test_*.py                 # 테스트
├── .env.example
├── pyproject.toml
└── uv.lock
```

## 실행

### 0. 준비

명령은 모두 저장소 루트에서 실행합니다.

| 도구 | 용도 |
|---|---|
| [uv](https://docs.astral.sh/uv/) | Python 3.12 환경과 의존성 관리 |
| Node.js 20 이상, npm | KGMP PDF 파서 kordoc(npm 패키지) 실행. SOP만 다룬다면 필요 없습니다 |

```bash
uv sync --locked --python 3.12
cp .env.example .env
```

`.env`에 다음 값을 입력합니다.

| 키 | 필수 | 용도 |
|---|:---:|---|
| `OPENAI_API_KEY` | ✓ | 초안 생성과 근거 검증 |
| `QDRANT_URL` | ✓ | 근거 문서 저장·검색 |
| `QDRANT_API_KEY` | ✓ | Qdrant 인증. 최초 적재에는 쓰기 권한이 필요합니다 |
| `LANGSMITH_TRACING` | | 추적 사용 여부. 기본 `false` |
| `LANGSMITH_API_KEY` | | LangSmith 인증 |
| `LANGSMITH_AGENT_ID` | | LangSmith에 등록할 에이전트 ID |
| `LANGSMITH_WORKSPACE_ID`, `LANGSMITH_ENDPOINT` | | 필요할 때만 지정 |

### 1. 문서 적재

> [!WARNING]
> `QDRANT_URL`이 BE와 같은 Qdrant를 가리키면, 아래 작업이 BE의 검색 결과를 바로 바꿉니다.
>
> | 작업 | Qdrant에 일어나는 일 |
> |---|---|
> | `upload_rag.py data/<폴더>` | `capa_<폴더>` 컬렉션을 새로 만들고, **같은 폴더의 이전 컬렉션을 삭제**합니다 |
> | 노트북의 첫 검색 | KGMP 검색 자료를 올리고 `capa_kgmp` 별칭을 갱신합니다 |
> | `--dry-run` | 아무것도 바꾸지 않습니다 |
>
> 실험·개발 중에는 `QDRANT_URL`을 BE와 다른 Qdrant(로컬 Docker 등)로 지정하세요. 삭제된 컬렉션은 복구되지 않으니, 운영 Qdrant에 다시 적재하기 전에 스냅샷을 만들어 두세요.

KGMP 검색 자료는 최초 1회, 그리고 원문이 바뀔 때마다 만듭니다. 이 명령은 로컬 파일만 만들고, Qdrant에는 노트북의 첫 검색 때 올라갑니다.

```bash
uv run --script scripts/build_kordoc_corpus.py
```

> 이 스크립트는 의존성을 파일 안에 선언하므로(PEP 723) 프로젝트 환경과 따로 실행됩니다. 하드링크 경고가 나오면 `--link-mode copy`를 붙이세요.

SOP는 구절을 먼저 확인한 뒤 적재합니다.

```bash
uv run --locked python scripts/upload_rag.py data/SOP --dry-run   # 구절만 확인 (Qdrant 변경 없음)
uv run --locked python scripts/upload_rag.py data/SOP             # 적재
```

다른 문서는 `data/<폴더>`에 PDF를 넣고 같은 방법으로 적재합니다. 별칭은 `capa_<폴더>`가 되고 노트북 검색에 자동으로 포함됩니다.

### 2. CAPA 검토

```bash
uv run --locked jupyter lab
```

1. `notebooks/CAPA.ipynb`를 **Python 3 (ipykernel)** 커널로 엽니다. VS Code에서는 `.venv`를 선택합니다.
2. **RCA 입력** 셀의 예시를 실제 RCA 결과로 바꿉니다.
3. 위에서부터 실행하고 CA·PA 초안을 원문과 비교해 승인하거나 반려합니다.
4. 이어서 나오는 유효성 평가 예시를 승인하거나 반려합니다.

`RC 판정`이 `채택`인 원인만 검토합니다. 아래는 배치 370의 RCA 결과를 옮긴 예시입니다.

```python
rca = {
    "rc_verdict": [
        {
            "cause_id": "R1",
            "RC 판정": "채택",
            "근본원인 후보": "제품별로 검증된 초기 셋업 설정값(충전 깊이·압축력 레시피)이 정립되어 있지 않다.",
            "검증 근거": "충전 장치 속도 변경 43회(제품 중앙값 10회), 스피어만 ρ = -0.48, Holm p = 1.2e-12",  # 선택
            "채택 가설": "충전 조건 반복 변경",  # 선택
        }
    ]
}
```

### 3. LangSmith 추적 (선택)

추적은 기본으로 꺼져 있고, 켜도 입력·출력 본문은 숨깁니다.

1. LangSmith의 **Connect an existing agent**에서 `.env`의 `LANGSMITH_AGENT_ID`와 같은 ID로 에이전트를 등록합니다.
2. `.env`에 `LANGSMITH_API_KEY`를 넣고 `LANGSMITH_TRACING=true`로 바꿉니다. 필요하면 `LANGSMITH_WORKSPACE_ID`와 `LANGSMITH_ENDPOINT`도 지정합니다.
3. 노트북을 실행한 뒤 에이전트의 **Tracing → Local**에서 기록을 확인합니다.

## 테스트

```bash
uv run --locked python -m unittest discover -s scripts -v
```

API 키 없이 실행됩니다. 실제 문서를 사용하는 검색 테스트는 처음 실행할 때 임베딩 모델을 내려받으므로 인터넷 연결이 필요합니다. Qdrant는 메모리에서 실행하고 모델 응답은 모의 데이터를 사용합니다. KGMP 검색 자료가 없으면 이 검색 테스트는 건너뜁니다.

## 한계

- RCA 노트북은 결과 열람용입니다. 다시 실행하려면 [Pharma-Manufacturing](https://github.com/thisischeese/Pharma-Manufacturing)의 `rca_core.py`와 데이터가 필요합니다.
- RCA 결과는 CAPA 노트북에 자동으로 연결되지 않아 직접 옮겨 적어야 합니다.
- 유효성 평가의 수행 기록과 관찰 결과는 가상 예시입니다. "10건 모두 충족"도 시연용 합격기준입니다.
- 근거 검증도 모델이 수행하므로 승인 전에 원문을 직접 확인해야 합니다.

## 참고자료

- [multilingual-e5-small](https://huggingface.co/intfloat/multilingual-e5-small)
- [Qdrant Documentation](https://qdrant.tech/documentation/)
- [LangSmith Documentation](https://docs.langchain.com/langsmith)
