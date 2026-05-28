"""
Aligned baseline evaluation + MLflow logging
- Dataset: FAF4+FAF5 (2012-2024) team splits
- Metric:  tons-weighted RMSE (team formula)
- Models:  NaiveLag1, RouteAvg3, CommodityMedian3 (team baseline)
"""
import sys
import pandas as pd
import numpy as np
from pathlib import Path
import mlflow
from datetime import datetime

# ── 경로 설정 (repo root 기준) ───────────────────────────────────────────────
REPO_ROOT  = Path(__file__).resolve().parents[3]
SPLITS_DIR = REPO_ROOT / 'data' / 'faf4_faf5_fixed_year_splits'
RESULT_DIR = REPO_ROOT / 'bayasgalan' / 'results' / 'aligned'
RESULT_DIR.mkdir(parents=True, exist_ok=True)

assert SPLITS_DIR.exists(), f"Split 폴더 없음: {SPLITS_DIR}"
print(f"[INFO] SPLITS_DIR: {SPLITS_DIR}")
print(f"[INFO] RESULT_DIR: {RESULT_DIR}")

SPLITS = {
    'split_1': {'train': list(range(2012,2019)), 'context':[2019], 'val':[2021], 'test':[2022], 'weight':0.2},
    'split_2': {'train': list(range(2012,2020)), 'context':[2020], 'val':[2022], 'test':[2023], 'weight':0.3},
    'split_3': {'train': list(range(2012,2021)), 'context':[2021], 'val':[2023], 'test':[2024], 'weight':0.5},
}

# ── 데이터 로드 ──────────────────────────────────────────────────────────────
def load_split(sn):
    d = SPLITS_DIR / sn
    return {
        'train':   pd.read_csv(d / 'train.csv'),
        'context': pd.read_csv(d / 'context.csv'),
        'val':     pd.read_csv(d / 'val.csv'),
        'test':    pd.read_csv(d / 'test.csv'),
    }

# ── 평가 함수 (tons-weighted RMSE) ───────────────────────────────────────────
def evaluate(actual: pd.Series, pred: pd.Series) -> dict:
    yt  = np.clip(actual.values.astype(float), 0, None)
    yp  = np.clip(pred.values.astype(float),   0, None)
    err = yt - yp
    w   = yt / (yt.sum() + 1e-9)
    rmse  = float(np.sqrt(np.sum(w * err**2)))
    mae   = float(np.mean(np.abs(err)))
    wmape = float(np.sum(np.abs(err)) / (np.sum(yt) + 1e-9))
    rmsle = float(np.sqrt(np.mean((np.log1p(yp) - np.log1p(yt))**2)))
    ss_res = np.sum(err**2); ss_tot = np.sum((yt - yt.mean())**2)
    r2 = float(1 - ss_res / ss_tot) if ss_tot > 0 else float('nan')
    return {'RMSE': rmse, 'MAE': mae, 'WMAPE': wmape, 'RMSLE': rmsle, 'R2': r2}

def weighted_metrics(sr, w):
    return {f'weighted_{k}': sum(w[s] * sr[s][k] for s in w)
            for k in ['RMSE','MAE','WMAPE','RMSLE','R2']}

# ── 모델 함수 ────────────────────────────────────────────────────────────────
def route_agg(df):
    return df.groupby(['origin','destination','year'], as_index=False)['tons'].sum()

def naive_lag1(train_df, context_df, cfg, target='val'):
    src = route_agg(train_df if target == 'val' else context_df)
    ly  = src['year'].max()
    return (src[src['year'] == ly][['origin','destination','tons']]
            .rename(columns={'tons':'tons_pred'}))

def route_avg3(train_df, context_df, cfg, target='val'):
    src = route_agg(train_df if target == 'val'
                    else pd.concat([train_df, context_df], ignore_index=True))
    recent = sorted(src['year'].unique())[-3:]
    return (src[src['year'].isin(recent)]
            .groupby(['origin','destination'], as_index=False)['tons'].mean()
            .rename(columns={'tons':'tons_pred'}))

def commodity_median3(train_df, context_df, cfg, target='val'):
    """팀 baseline: context 직전 3년 OD-commodity 중앙값 → route 합산"""
    base_year   = max(cfg['train']) if target == 'val' else cfg['context'][0]
    src         = train_df if target == 'val' else pd.concat([train_df, context_df], ignore_index=True)
    input_years = [base_year-2, base_year-1, base_year]
    src_f = src[src['year'].isin(input_years)]
    comm_med = (src_f
                .groupby(['origin','destination','commodity','year'], as_index=False)['tons'].sum()
                .groupby(['origin','destination','commodity'], as_index=False)['tons'].median())
    return (comm_med
            .groupby(['origin','destination'], as_index=False)['tons'].sum()
            .rename(columns={'tons':'tons_pred'}))

# ── 전체 평가 ────────────────────────────────────────────────────────────────
MODELS = {
    'NaiveLag1':        naive_lag1,
    'RouteAvg3':        route_avg3,
    'CommodityMedian3': commodity_median3,
}

print("\n[STEP 1] 모델 평가 시작...")
all_results = {}
for mn, mfn in MODELS.items():
    all_results[mn] = {}
    print(f"  {mn}...", end='', flush=True)
    for sn, cfg in SPLITS.items():
        data = load_split(sn)
        train, context = data['train'], data['context']
        sr = {}
        for tn, td in [('val', data['val']), ('test', data['test'])]:
            pred = mfn(train, context, cfg, target=tn)
            mg   = td.merge(pred, on=['origin','destination'], how='left')
            mg['tons_pred'] = mg['tons_pred'].fillna(0)
            sr[tn] = evaluate(mg['tons'], mg['tons_pred'])
        all_results[mn][sn] = sr
    print(" done")

weights_cfg = {s: cfg['weight'] for s, cfg in SPLITS.items()}

# 결과 출력
print("\n=== Tons-Weighted RMSE (팀 metric 기준) ===")
print(f"{'Model':<25} {'val_wRMSE':>10} {'test_wRMSE':>11}")
print("-" * 48)
for mn in MODELS:
    sd = all_results[mn]
    vw = weighted_metrics({s: sd[s]['val']  for s in SPLITS}, weights_cfg)
    tw = weighted_metrics({s: sd[s]['test'] for s in SPLITS}, weights_cfg)
    print(f"{mn:<25} {vw['weighted_RMSE']:>10.1f} {tw['weighted_RMSE']:>11.1f}")
print("\n★ 팀 CommodityMedian3 기대 범위: ~15,963–22,135")

# ── CSV 저장 ─────────────────────────────────────────────────────────────────
print("\n[STEP 2] 결과 CSV 저장...")
rows = []
for mn in all_results:
    for sn in SPLITS:
        for tgt in ['val','test']:
            rows.append({'model':mn, 'split':sn, 'target':tgt, **all_results[mn][sn][tgt]})
result_csv = RESULT_DIR / 'baseline_aligned_split_metrics.csv'
pd.DataFrame(rows).to_csv(result_csv, index=False)
print(f"  저장 완료: {result_csv}")

# ── MLflow 로깅 ───────────────────────────────────────────────────────────────
print("\n[STEP 3] MLflow 로깅...")
mlflow.set_tracking_uri('https://mlflow.hyu.life')
mlflow.set_experiment('Truck_Route_Volume_Prediction')
AUTHOR = 'bayasgalan'

def mk(n): return n.replace('R2', 'R2_Score')

def log_run(model_name, run_alias, extra_tags=None):
    sd = all_results[model_name]
    vw = weighted_metrics({s: sd[s]['val']  for s in SPLITS}, weights_cfg)
    tw = weighted_metrics({s: sd[s]['test'] for s in SPLITS}, weights_cfg)
    ts       = datetime.now().strftime('%m%d_%H%M%S')
    run_name = f'{AUTHOR}_{run_alias}_{ts}'[:250]
    tags = {
        'dataset_version':  'faf4_faf5_fixed_state_route_v1',
        'primary_metric':   'weighted_RMSE',
        'metric_schema':    'mlflow_sample_compatible_v2',
        'metric_formula':   'tons_weighted_RMSE',
        'model_name':       model_name,
        'author':           AUTHOR,
        'selection_status': 'aligned_baseline',
        'result_dir':       str(RESULT_DIR),
        'split1_train':'2012-2018','split1_context':'2019','split1_val':'2021','split1_test':'2022','split1_weight':'0.2',
        'split2_train':'2012-2019','split2_context':'2020','split2_val':'2022','split2_test':'2023','split2_weight':'0.3',
        'split3_train':'2012-2020','split3_context':'2021','split3_val':'2023','split3_test':'2024','split3_weight':'0.5',
    }
    if extra_tags:
        tags.update(extra_tags)

    with mlflow.start_run(run_name=run_name) as run:
        mlflow.set_tags(tags)
        for k, v in tw.items():
            if not np.isnan(v): mlflow.log_metric(mk(k), v)
        for k, v in vw.items():
            if not np.isnan(v): mlflow.log_metric('val_' + mk(k), v)
        for sn, si in [('split_1',1), ('split_2',2), ('split_3',3)]:
            for m, v in sd[sn]['test'].items():
                if not np.isnan(v): mlflow.log_metric(f'split{si}_{mk(m)}', v)
            for m, v in sd[sn]['val'].items():
                if not np.isnan(v): mlflow.log_metric(f'val_split{si}_{mk(m)}', v)
        mlflow.log_artifact(str(result_csv))

    print(f"  ✅ {run_name}")
    print(f"     val_wRMSE={vw['weighted_RMSE']:.1f}  test_wRMSE={tw['weighted_RMSE']:.1f}")
    print(f"     run_id={run.info.run_id}")

log_run('CommodityMedian3', 'commodity_median3_aligned',
        extra_tags={'baseline_note': 'Team baseline replication: last-3-year OD-commodity median. Expected ~15963-22135'})
log_run('NaiveLag1',  'naive_lag1_aligned')
log_run('RouteAvg3',  'route_avg3_aligned')

print("\n✅ 모두 완료!")
sys.stdout.flush()
