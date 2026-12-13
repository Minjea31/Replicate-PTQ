![Replicate-PTQ](docs/banner.ko.svg)

<div align="center">

[![Snapshot](https://img.shields.io/badge/release-v1.0.0-147e75)](https://github.com/Minjea31/Replicate-PTQ/releases/tag/v1.0.0)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.1.2-e95731)](requirements.txt)
[![CUDA](https://img.shields.io/badge/CUDA-12.1-578a17)](kernels)
[![Calibration](https://img.shields.io/badge/calibration-128%20positions-325ca6)](docs/reproduce.md)

**[한글 논문](paper/KO.pdf) · [영문 논문](paper/EN.pdf) · [실험 결과](data/validation_summary.csv) · [재현 방법](docs/reproduce.md) · [English](README.en.md)**

</div>

**Replicate-PTQ**는 보정 문장이 바뀌어도 반복해서 나타나는 채널 간 관계를 찾아 가중치 반올림에 활용합니다. 추론할 때는 별도 보상 모듈이 필요하지 않습니다.

두 입력 채널이 비슷하게 움직이면 한쪽 가중치를 올림할 때 생긴 오차를 다른 쪽 가중치의 내림으로 상쇄할 수 있습니다. 그런데 새 문장에서 두 채널이 다르게 움직이면 이 조정이 오히려 오차를 키울 수 있습니다. 그래서 보정 문장을 네 묶음으로 나누고, 각 묶음에서 관측한 관계가 얼마나 일치하는지 측정했습니다.

## 주요 결과

- **3비트 양자화**에서 Qwen2.5-0.5B의 PPL은 같은 저장량의 GPTQ보다 WikiText-2에서 **11.09%**, TinyStories에서 **12.34%** 낮았습니다. 세 시드 모두 두 말뭉치에서 PPL이 낮아졌지만, 마지막 단어 예측 정확도는 평균 1.04%p 하락했습니다.
- **4비트 보정**에서 Mistral-7B의 보정 시간은 확대 실험 기준 **73.13초에서 10.46초**로 줄었습니다. WikiText-2 PPL은 첫 실험에서 높아졌고 확대 실험에서 낮아졌습니다.
- **실제 디코딩**에서 Qwen2.5-0.5B의 처리량은 Pooled **84.07토큰/초**, GPTQ 83.86토큰/초, FP16 93.07토큰/초였습니다. 이번 CUDA 커널에서는 보정 시간 단축이 추론 가속으로 이어지지 않았습니다.

## 작동 원리

![보정 문장 분할, 신뢰도 추정, 비대각 성분 축소, 그룹별 반올림](paper/concept.png)

1. **문장 단위로 나눕니다.** 한 구간에서 뽑은 여덟 토큰은 같은 묶음에 둡니다. 전체 보정 표본을 기준으로 입력을 정규화한 뒤 채널 간 관계가 얼마나 일관되게 나타나는지 비교합니다.
2. **불안정한 관계의 영향을 줄입니다.** Pooled는 입력을 공유하는 투영들을 묶어 계수 하나를 사용하고, Feature는 채널별로 계수를 계산합니다. 두 방법 모두 damping을 적용하기 전까지 대각 성분을 유지합니다.
3. **토큰 공간에서 반올림합니다.** Schur complement를 이용해 아직 반올림하지 않은 열의 영향을 계산하고, 가중치를 128개씩 묶어 반올림합니다. 표본 수가 레이어 입력 차원보다 훨씬 작을 때 큰 역행렬을 직접 만들지 않아도 됩니다.

입력 행렬을 $X$, 보정 위치 수를 $N$, 채널별 유지 계수를 $\lambda_i$라고 하면 반올림에 쓰는 곡률 행렬 $H$는 다음과 같습니다.

$$
G=X^\top X/N,\qquad
H_{ij}=\begin{cases}G_{ii}+\epsilon&i=j\\
\sqrt{\lambda_i\lambda_j}\,G_{ij}&i\ne j.\end{cases}
$$

같은 곡률 행렬을 사용하면 수학적으로는 밀집 GPTQ와 조건부 갱신 결과가 같습니다. 실제 Qwen 가중치로 계산했을 때는 유한 정밀도 때문에 [Q 투영에서 205개, down 투영에서 41개](data/solver.json)의 정수 코드가 달라졌습니다.

## 같은 저장량에서의 3비트 비교

Qwen2.5-0.5B의 디코더 투영을 128개씩 묶고 그룹마다 FP16 스케일과 오프셋을 저장했습니다. 대상 가중치당 3.25비트입니다. 세 시드에서 말뭉치별 48개 구간과 마지막 단어 예측 192문항을 평가했습니다.

| 방법 | Wiki PPL ↓ | Stories PPL ↓ | LAMBADA 정확도 ↑ | 보정 시간 ↓ | 최대 메모리 ↓ |
|---|---:|---:|---:|---:|---:|
| 대각 가중 회귀 | 117.50 | 42.22 | 14.76% | **1.25초** | **177 MiB** |
| GPTQ 10% | 103.15 | 35.21 | 21.35% | 4.42초 | 509 MiB |
| 고정 계수 0.4 | 102.43 | 35.82 | **22.92%** | 3.01초 | 188 MiB |
| **Pooled** | **91.71** | **30.86** | 20.31% | 3.05초 | 188 MiB |

PPL은 시드별 토큰 손실을 평균한 뒤 지수 함수를 적용해 계산했습니다. 시간과 최대 메모리는 보정 구간에서만 측정했습니다. [시드별 결과](data/validation_summary.csv)와 [대응 신뢰구간](data/validation_ci.csv)을 확인할 수 있습니다.

세 시드 모두 두 말뭉치에서 Pooled의 PPL이 GPTQ보다 낮았습니다. 정확도는 평균 1.04%p 낮았고, 평가 문항을 다시 뽑아 계산한 95% 구간은 −4.34%p에서 +2.43%p였습니다. 더 큰 모델의 3비트에서도 이 결과가 재현되는지는 확인되지 않았습니다.

![모델별 대응 비교와 신뢰구간](paper/validation.png)

<details>
<summary><b>4비트 모델별 결과와 실험의 한계</b></summary>

| 모델 | WikiText-2 PPL 변화 | TinyStories PPL 변화 | 보정 속도 향상 |
|:---|---:|---:|---:|
| Qwen2.5-0.5B | −4.01% | −2.22% | 1.99× |
| Qwen2.5-1.5B | −1.55% | −0.33% | 4.68× |
| TinyLLaVA 언어 디코더 | −7.07% | −4.08% | 2.26× |
| Mistral-7B A | +0.65% | −1.64% | 6.76× |
| Mistral-7B B | −0.98% | −2.54% | 6.99× |

대상 가중치당 4.125비트를 사용하고, damping을 10%로 설정한 GPTQ와 비교했습니다. PPL 변화율이 음수이면 개선을 뜻합니다.

- Qwen은 세 시드의 결과를 집계했습니다. 일부 설정에서는 고정 계수가 자동 추정보다 우수했습니다. 0.5B에서 보정 위치를 512개로 늘리자 보정 속도 향상 폭은 1.17배로 줄었습니다.
- Mistral 실험 A와 B는 보정 시드와 평가 표본 수가 다릅니다. TinyLLaVA는 언어 디코더에 텍스트만 입력해 평가했습니다.
- Bootstrap 신뢰구간은 선택한 보정 시드를 고정하고 계산했습니다. 더 큰 모델에서의 3비트 성능은 검증하지 않았습니다. AWQ와 DASH-Q는 이번 실험에 맞춰 원 논문과 다른 설정을 사용했습니다.

</details>

## 결과 재현하기

Python 3.10 또는 3.11에서 아래 명령을 실행하면 GPU나 모델 다운로드 없이 기록을 확인하고 그래프를 다시 만들 수 있습니다.

```bash
git clone https://github.com/Minjea31/Replicate-PTQ.git
cd Replicate-PTQ
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements-report.txt
make figures
```

GPU 실험과 CPU 단위 테스트는 [실험 재현 가이드](docs/reproduce.md)를 참고하세요.

## 코드와 자료

| 항목 | 내용 |
|---|---|
| [곡률 추정](rptq/replicate_curvature.py) | 묶음별 통계와 조건부 갱신 |
| [모델 평가](rptq/replicate_eval.py) | 레이어별 로딩과 독립 평가 데이터 채점 |
| [비교 방법](rptq/extra_ptq.py) | 양자화 격자의 스케일·오프셋 추정과 AWQ 연동 |
| [CUDA 커널](kernels) · [디코딩 벤치마크](rptq/packed_validation.py) | 가중치 반올림과 압축된 가중치를 직접 읽는 행렬·벡터 곱 |
| [실험 데이터](data) · [테스트](tests) | 구간별 손실, 문항별 정답 여부, 계산 검증 |
| [논문](paper) | 한글·영문 연구 원고, LaTeX 소스와 그림 |

## 참고 문헌과 인용

이 연구는 [GPTQ](https://arxiv.org/abs/2210.17323), [Covariance Shrinkage](https://strimmerlab.github.io/publications/journals/shrinkcov2005.pdf), [DASH-Q](https://arxiv.org/abs/2604.13806), [AWQ](https://arxiv.org/abs/2306.00978)를 바탕으로 합니다. 외부 코드의 출처와 적용 범위는 [구현 기록](docs/reproduce.md#credits)에 정리했습니다.

논문은 동료 심사 전 연구 원고입니다. 소프트웨어를 인용할 때는 [CITATION.cff](CITATION.cff)를 사용하세요. 모델 가중치와 원본 말뭉치는 포함하지 않았습니다.
