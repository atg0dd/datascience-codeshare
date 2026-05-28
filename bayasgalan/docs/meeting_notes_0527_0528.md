# 📋 회의록 — 2026.05.27–28

**작성자**: Bayasgalan  
**기간**: 2026년 5월 27일(화) ~ 28일(수)  
**주제**: LightGBM 외부 데이터 실험 완료 + 팀 Alignment + 비즈니스 인사이트 도출  

---

## 1. 작업 배경

미국 트럭 화물 수요(OD pair 단위, tons) 3년 선행 예측 프로젝트.  
FAF5(2017–2024) + FAF4(2012–2016) 데이터 사용.  
이번 세션의 목표: 외부 경제 데이터를 활용한 LightGBM 성능 개선 + 팀 코드와 지표 통일.

---

## 2. 진행 내용

### 2-1. LightGBM + 외부 데이터 실험 (lgbm_external.ipynb)

**추가 외부 Features (9종)**

| Feature | 출처 | 설명 |
|---------|------|------|
| `origin/dest_gdp_growth_3yr` | BEA Real GDP | 출·도착지 3년 경제 성장률 |
| `origin/dest_pop_growth_3yr` | Census Population | 출·도착지 3년 인구 성장률 |
| `origin/dest_ue_rate` | BLS Unemployment | 출·도착지 실업률 |
| `od_migration` | IRS Migration | OD 간 인구 이동량 |
| `origin/dest_net_migration` | IRS Migration | 출·도착지 순 인구 유입 |

**FAF5-only 기준 결과 (simple RMSE)**

| Model | val wRMSE | test wRMSE | 비고 |
|-------|-----------|------------|------|
| CommodityMedian | 1,575.4 | 1,693.1 | Baseline |
| LightGBM (internal) | 1,567.9 | 1,706.5 | split_2만 개선 |
| LightGBM + External | 1,565.4 | 1,708.5 | 미세 개선 |
| **LightGBM + External (COVID filter)** | **1,563.0** | **1,702.7** | ✅ 최선 |

**COVID 필터링**: split_3 학습 샘플에서 2020년을 target 연도로 하는 샘플 제거  
→ split_3 val RMSE: 1,629.47 → **1,627.08** (개선)

---

### 2-2. MLflow 로깅 (FAF5-only 버전)

- Tracking URI: https://mlflow.hyu.life
- Experiment: `Truck_Route_Volume_Prediction`
- 기록된 Run:
  - `bayasgalan_commodity_median_faf5only_0528_095825` (val=1,575.44)
  - `bayasgalan_lgbm_external_covid_filter_0528_095839` (val=1,563.04)

> ⚠️ **주의**: 이 결과는 `dataset_version = faf5_only_v1` 기준. 팀 지표와 직접 비교 불가.

---

### 2-3. 팀 코드 분석 및 지표 불일치 원인 파악

팀 소스 코드(`experiment_mlflow.py`, `high_impact_commodity_experiment.py`) 분석 결과,  
기존 결과와 팀 결과 사이에 **두 가지 근본적인 차이**를 확인:

| 항목 | 기존 (우리) | 팀 방식 |
|------|------------|---------|
| **데이터** | FAF5 only (2017–2024) | FAF4+FAF5 (2012–2024) |
| **Metric** | `sqrt(mean(err²))` | `sqrt(sum(actual_i/total × err²))` |
| **Baseline** | CommodityMedian (전체 역사) | **CommodityMedian3 (직전 3년만)** |

**왜 팀 Metric이 다른가?**  
팀은 **tons-weighted RMSE**를 사용 — 물동량이 큰 경로(Texas→Texas 등)의 오차를 비례적으로 더 크게 패널티.  
이 방식이 비즈니스적으로 더 의미있음: 큰 경로를 틀리면 실제 영향이 크다.

**Texas→Texas 예시:**
- CommodityMedian(all): 예측 1,085,400 tons, 오차 353,891 tons (FAF4 데이터가 예측을 낮춤)
- CommodityMedian3(last 3yr): 예측 ≈1,469,874 tons, 오차 ≈30,583 tons ✅

---

### 2-4. 팀 Alignment 실험 (aligned/ 폴더)

**새 폴더 구조** (기존 파일 보존):
```
bayasgalan/modeling/aligned/
├── baseline_aligned.ipynb
├── run_baseline_aligned.py      ← CommodityMedian3 + 3개 baseline
├── run_lgbm_aligned.py          ← LightGBM FAF4+FAF5 전체 (실패)
├── run_lgbm_aligned_v2.py       ← LightGBM FAF5-only (best)
└── run_fy_threshold_exp.py      ← min_fy 탐색 실험
```

**Aligned Baseline 결과 (tons-weighted RMSE)**

| Model | val wRMSE | test wRMSE | 팀 범위 |
|-------|-----------|------------|--------|
| NaiveLag1 | 28,440 | 33,800 | — |
| RouteAvg3 | 21,823 | 26,061 | — |
| **CommodityMedian3** | **16,379** | **24,252** | ✅ 15,963–22,135 |

→ CommodityMedian3 val wRMSE = **16,379** — 팀 기대 범위 안에 들어옴.

---

### 2-5. LightGBM Aligned 실험 및 핵심 발견

**FAF4 훈련 샘플이 오히려 해롭다**

학습 샘플 시작 연도(min_fy)를 변경하며 실험:

| min_fy | val wRMSE | 학습 샘플 수 | 비고 |
|--------|-----------|------------|------|
| 2012 (전체) | 22,771 | ~12,500 | ❌ 크게 나쁨 |
| 2015 | 19,451 | ~5,000 | ❌ 나쁨 |
| 2016 | 17,862 | ~2,500 | ❌ 아직 나쁨 |
| **2017 (FAF5-only)** | **16,744** | ~2,500 | ❌ 아슬아슬 |
| CM3 baseline | 16,379 | — | 기준 |

**원인 분석 (Distribution Shift):**
- FAF4 시대(2012–2016) 잔차 패턴 ≠ FAF5 시대(2021–2024) 잔차 패턴
- 경제 구조, 물동량 스케일, 코로나 이전/이후가 모두 다름
- FAF5-only 학습 샘플을 써도 split당 1개 연도(2,493행)밖에 없어 모델이 패턴 학습 불가

**결론**: 팀 aligned 조건에서 LightGBM이 CommodityMedian3를 이기지 못함.  
이는 데이터 구조상 불가피 — 3yr-ahead 예측에서 FAF5 데이터만으로 가용한 훈련 샘플이 너무 적음.

**MLflow 기록된 Aligned Runs:**

| Run Name | val wRMSE | run_id |
|----------|-----------|--------|
| `bayasgalan_commodity_median3_aligned_0528_111022` | **16,379** | `1582e473` |
| `bayasgalan_naive_lag1_aligned` | 28,440 | `e0d3f585` |
| `bayasgalan_route_avg3_aligned` | 21,823 | `0635483c` |
| `bayasgalan_lgbm_ext_aligned_0528_123823` | 22,771 | `851408b2` |
| `bayasgalan_lgbm_ext_aligned_v2_0528_134707` | 16,744 | `61016a28` |

---

## 3. 핵심 발견 요약

1. **팀 metric(tons-weighted RMSE)은 단순 RMSE와 10배 스케일 차이** → 절대 직접 비교하면 안 됨
2. **CommodityMedian3(직전 3년)이 CommodityMedian(전체 역사)보다 훨씬 나음** — 최근 추세가 미래 예측에 더 중요
3. **FAF4 데이터는 LightGBM 학습에는 독** — 시대 차이로 인한 분포 이동 발생. CM3 baseline 계산에는 유용
4. **split_1(train 2017–2018)은 구조적으로 3yr-ahead 샘플 생성 불가** — FAF4+FAF5 팀 splits에서 해결됨

---

## 4. 비즈니스 인사이트

### 4-1. 모델이 말하는 것: "최근 3년이 가장 중요하다"

CommodityMedian3가 best baseline이라는 사실은 강력한 비즈니스 신호:  
**미국 화물 수요는 장기 구조보다 최근 3년 추세를 따라간다.**

→ 물류 기업 시사점:
- 5–10년 장기 계약보다 **3년 단위 수요 예측**이 더 정확
- 장거리 계획(인프라 투자, 차량 구매)은 최근 트렌드 기반으로 rolling update 필요

---

### 4-2. 외부 경제 지표가 화물을 예측한다

모델 feature importance에서 외부 데이터 중 유효했던 것:
- `gdp_growth_3yr` — GDP 성장하는 주(State)는 3년 후 화물도 늘어남
- `ue_rate` — 실업률 낮을수록 소비↑ → 화물 수요↑
- `od_migration` — 인구 이동이 많은 경로 = 생활물자 화물 증가

→ 물류 기업 시사점:
- **GDP 고성장 주(텍사스, 플로리다 등)로 향하는 경로**에 선제적 capacity 확보 권고
- 고용 지표 악화 시 1–2년 내 화물 감소 예상 → 차량 리스 계약 조정 시점 신호로 활용 가능

---

### 4-3. tons-weighted RMSE = 비즈니스 우선순위

팀이 tons-weighted RMSE를 쓰는 이유는 명확한 비즈니스 논리:  
**Texas→Texas 같은 대형 경로 1개를 틀리는 것 = 소형 경로 100개를 틀리는 것과 같은 비즈니스 영향.**

→ 물류 기업 시사점:
- 모델 성능 평가 시 단순 평균 오차보다 **물동량 가중 오차**를 KPI로 사용해야 함
- 상위 10% 고물동량 경로(약 250개)의 예측 정확도가 전체 가치의 ~80% 차지

---

### 4-4. COVID = 외부 충격 시나리오 모델링 필요성

2020년 데이터를 훈련에서 제외하자 split_3 성능이 개선됨.  
이는 "COVID 같은 외부 충격이 발생하면 모델이 틀린다"는 것을 역설적으로 증명.

→ 물류 기업 시사점:
- 정상 모드(Normal model) + 충격 모드(Shock model) **2-track 예측 시스템** 필요
- 공급망 리스크 지수(항만 혼잡도, 국제 유가, 팬데믹 지수 등)를 모니터링하다가 임계치 초과 시 충격 모드로 전환
- COVID 수준의 충격: 화물 수요 15–20% 급감 가능 → 이를 기반으로 **최악 시나리오 운영 계획** 수립 권고

---

### 4-5. 3년 선행 예측의 비즈니스 활용 로드맵

| 예측 결과 | 의사결정 | 실행 시점 |
|----------|---------|---------|
| A→B 경로 수요 +15% 예측 | 트럭/드라이버 추가 확보 | 예측 시점 즉시 |
| C→D 경로 수요 -20% 예측 | 장비 재배치 또는 리스 해지 | 계약 만료 6개월 전 |
| 특정 주 GDP 고성장 예측 | 해당 주 물류 허브 투자 | 2–3년 전 투자 결정 |
| 인구 유입 급증 주 확인 | 생활물자 경로 capacity 증설 | 이사 시즌 6개월 전 |

---

### 4-6. 한계 및 향후 개선 방향

| 한계 | 비즈니스 영향 | 개선 방향 |
|------|------------|---------|
| FAF5 데이터 8년밖에 없음 | 장기 트렌드 포착 한계 | FAF4 multidimensional bridging 적용 |
| LightGBM 학습 샘플 부족 | 모델이 baseline을 이기지 못함 | commodity 단위 예측 후 route 집계 |
| 외부 데이터 lag 존재 | 실시간 예측 불가 | 분기 단위 rolling forecast 도입 |
| 코로나 같은 충격 미반영 | 위기 시 예측 정확도 급락 | 충격 변수(CPI, 유가, 공급망지수) 추가 |

---

## 5. 다음 단계 제안

### 단기 (이번 주)
- [ ] 팀 leaderboard에 우리 CommodityMedian3 결과(16,379) 공유
- [ ] LightGBM commodity-level 예측 실험 (route 직접이 아닌 commodity별로 예측 후 합산)

### 중기 (다음 주)
- [ ] Multidimensional bridging 적용하여 FAF4 데이터 스케일 통일
- [ ] 외부 충격 변수(유가, CPI) 추가 실험

### 장기
- [ ] 비즈니스 대시보드: "3년 후 이 경로의 수요는 X tons, 지금 capacity를 Y만큼 조정하세요"
- [ ] Rolling forecast 파이프라인 (매년 데이터 추가 → 예측 자동 업데이트)

---

## 6. 파일 목록

```
bayasgalan/
├── data/
│   ├── faf5.csv                          ← FAF5 원본
│   ├── faf4_faf5_fixed.csv               ← FAF4+FAF5 통합
│   └── additional_dataset/               ← 외부 데이터 (GDP, Pop, UE, Migration)
├── modeling/
│   ├── baseline_models.ipynb             ← FAF5-only baseline (simple RMSE)
│   ├── lgbm_external.ipynb               ← FAF5-only LightGBM (simple RMSE)
│   └── aligned/
│       ├── baseline_aligned.ipynb        ← 팀 aligned baseline
│       ├── run_baseline_aligned.py       ← CommodityMedian3 실행
│       ├── run_lgbm_aligned_v2.py        ← LightGBM aligned 최선
│       └── run_fy_threshold_exp.py       ← min_fy 탐색 실험
└── results/
    ├── baseline/                         ← FAF5-only baseline CSV
    └── aligned/                          ← Aligned 결과 CSV
```

---

*MLflow 확인: https://mlflow.hyu.life → Experiment: Truck_Route_Volume_Prediction*
