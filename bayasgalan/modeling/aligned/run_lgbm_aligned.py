"""
LightGBM + External Data — Team Aligned

기존(lgbm_external.ipynb)과 달라진 점:
  - 데이터  : FAF5-only(2017-2024) → FAF4+FAF5(2012-2024)
  - Split   : FAF5 split → 팀 공유 split (2012-2018/19/20 train)
  - Base    : CommodityMedian(all history) → CommodityMedian3(last 3yr)
  - Metric  : simple RMSE → tons-weighted RMSE
  - COVID   : split_3에서 2020 target 샘플 제외 유지
"""
import sys
import pandas as pd
import numpy as np
import lightgbm as lgb
from pathlib import Path
import mlflow
from datetime import datetime

# ── 경로 ─────────────────────────────────────────────────────────────────────
REPO_ROOT  = Path(__file__).resolve().parents[3]
FAF45_PATH = REPO_ROOT / 'bayasgalan' / 'data' / 'faf4_faf5_fixed.csv'
EXT_DIR    = REPO_ROOT / 'bayasgalan' / 'data' / 'additional_dataset'
SPLITS_DIR = REPO_ROOT / 'data' / 'faf4_faf5_fixed_year_splits'
RESULT_DIR = REPO_ROOT / 'bayasgalan' / 'results' / 'aligned'
RESULT_DIR.mkdir(parents=True, exist_ok=True)

for p in [FAF45_PATH, EXT_DIR, SPLITS_DIR]:
    assert p.exists(), f"경로 없음: {p}"

print(f"[INFO] FAF45_PATH : {FAF45_PATH}")
print(f"[INFO] SPLITS_DIR : {SPLITS_DIR}")
print(f"[INFO] RESULT_DIR : {RESULT_DIR}")

# ── 팀 Split 설정 ─────────────────────────────────────────────────────────────
SPLITS_CFG = {
    'split_1': {'train': list(range(2012,2019)), 'context':[2019], 'val':[2021], 'test':[2022], 'weight':0.2},
    'split_2': {'train': list(range(2012,2020)), 'context':[2020], 'val':[2022], 'test':[2023], 'weight':0.3},
    'split_3': {'train': list(range(2012,2021)), 'context':[2021], 'val':[2023], 'test':[2024], 'weight':0.5},
}
# feature window 끝 연도 (외부 데이터 적용 기준) — split 구조와 무관하게 동일
LAST_YR = {
    'split_1': {'val': 2018, 'test': 2019},
    'split_2': {'val': 2019, 'test': 2020},
    'split_3': {'val': 2020, 'test': 2021},
}
DC_MAP = {'Washington DC': 'District of Columbia'}
def fix_zone(z): return DC_MAP.get(z, z)

# ── 데이터 로드 ───────────────────────────────────────────────────────────────
print("\n[STEP 1] FAF4+FAF5 데이터 로드...")
df_raw = pd.read_csv(FAF45_PATH)
print(f"  shape: {df_raw.shape}  years: {sorted(df_raw['year'].unique())}")

print("[STEP 2] 외부 데이터 로드...")
gdp = pd.read_csv(EXT_DIR / 'state_unify_gdp.csv')
pop = pd.read_csv(EXT_DIR / 'population_by_states.csv')
ue  = pd.read_csv(EXT_DIR / 'state_unify_ue-rate.csv')
mig = pd.read_csv(EXT_DIR / 'migration_od_annual.csv')
mig['origin']      = mig['origin'].replace({'District of Columbia': 'Washington DC'})
mig['destination'] = mig['destination'].replace({'District of Columbia': 'Washington DC'})
print(f"  GDP {gdp['year'].min()}-{gdp['year'].max()} | "
      f"Pop {pop['year'].min()}-{pop['year'].max()} | "
      f"UE {ue['year'].min()}-{ue['year'].max()} | "
      f"Mig {mig['year'].min()}-{mig['year'].max()}")

# ── 평가 함수 (tons-weighted RMSE) ────────────────────────────────────────────
def evaluate(actual, pred):
    yt  = np.clip(np.asarray(actual, dtype=float), 0, None)
    yp  = np.clip(np.asarray(pred,   dtype=float), 0, None)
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

# ── Feature 함수 ──────────────────────────────────────────────────────────────
def route_agg(d):
    return d.groupby(['origin','destination','year'], as_index=False)['tons'].sum()

def cm_pred3(src, base_year):
    """CommodityMedian3: base_year 직전 3년 OD-commodity 중앙값 → route 합산"""
    src_f = src[src['year'].isin([base_year-2, base_year-1, base_year])]
    if src_f.empty:
        src_f = src  # fallback: 데이터 없을 경우 전체 사용
    c = (src_f.groupby(['origin','destination','commodity','year'], as_index=False)['tons'].sum()
              .groupby(['origin','destination','commodity'], as_index=False)['tons'].median())
    return (c.groupby(['origin','destination'], as_index=False)['tons'].sum()
             .rename(columns={'tons':'base_pred'}))

def compute_internal_feats(src_df, base_year):
    """src_df에서 내부 feature 계산. base_pred = CommodityMedian3(base_year)"""
    ryr   = route_agg(src_df)
    years = sorted(ryr['year'].unique()); n = len(years)
    pivot = ryr.pivot_table(index=['origin','destination'], columns='year', values='tons', fill_value=0)
    r = pivot.reset_index()[['origin','destination']].copy()

    # lag features (최근 3개 연도)
    for i, yr in enumerate(sorted(years, reverse=True)[:3], 1):
        r[f'tons_lag{i}'] = pivot[yr].values
    for c in ['tons_lag2','tons_lag3']:
        if c not in r.columns: r[c] = np.nan

    # 통계 features
    rec = sorted(years)[-3:]; rv = pivot[rec]
    r['tons_mean_3yr'] = rv.mean(axis=1).values
    r['tons_std_3yr']  = rv.std(axis=1).fillna(0).values
    av = pivot[years]; ma = av.mean(axis=1).values; sa = av.std(axis=1).fillna(0).values
    r['tons_mean_all'] = ma
    r['tons_cv_all']   = np.where(ma != 0, sa / ma, 0.)

    if n >= 2:
        xi = np.arange(n, dtype=float); xd = xi - xi.mean()
        sl = (av.values.astype(float) @ xd) / (xd @ xd)
        r['tons_trend']      = sl
        r['tons_trend_norm'] = np.where(ma != 0, sl / ma, 0.)
        lv = pivot[sorted(years)[-1]].values.astype(float)
        pv = pivot[sorted(years)[-2]].values.astype(float)
        r['tons_yoy_last'] = np.where(pv != 0, (lv - pv) / pv, 0.)
    else:
        r['tons_trend'] = 0.; r['tons_trend_norm'] = 0.; r['tons_yoy_last'] = 0.

    r['n_years_hist'] = n
    nc = src_df.groupby(['origin','destination'])['commodity'].nunique().reset_index().rename(
         columns={'commodity':'n_commodities'})
    r  = r.merge(nc, on=['origin','destination'], how='left')
    db = (src_df.groupby(['origin','destination','distance_band'])['tons'].sum().reset_index()
               .sort_values('tons', ascending=False)
               .groupby(['origin','destination'], as_index=False).first()
               [['origin','destination','distance_band']]
               .rename(columns={'distance_band':'modal_dist_band'}))
    r  = r.merge(db, on=['origin','destination'], how='left')

    # ── Base prediction: CommodityMedian3 ──────────────────────────────────
    base = cm_pred3(src_df, base_year)
    r    = r.merge(base, on=['origin','destination'], how='left')
    r['base_pred']     = r['base_pred'].fillna(0)
    r['base_pred_log'] = np.log1p(r['base_pred'])
    return r

# ── 외부 Feature 함수 (lgbm_external.ipynb와 동일) ────────────────────────────
def compute_state_ext_features(last_yr):
    g_cur  = gdp[gdp['year']==last_yr][['state_name','real_GDP']].rename(columns={'real_GDP':'gdp_cur'})
    g_prev = gdp[gdp['year']==last_yr-3][['state_name','real_GDP']].rename(columns={'real_GDP':'gdp_prev'})
    g = g_cur.merge(g_prev, on='state_name', how='left')
    g['gdp_growth_3yr'] = np.where(g['gdp_prev']>0, g['gdp_cur']/g['gdp_prev']-1, np.nan)
    g['gdp_level_log']  = np.log1p(g['gdp_cur'].fillna(0))

    p_cur  = pop[pop['year']==last_yr][['state_name','population']].rename(columns={'population':'pop_cur'})
    p_prev = pop[pop['year']==last_yr-3][['state_name','population']].rename(columns={'population':'pop_prev'})
    p = p_cur.merge(p_prev, on='state_name', how='left')
    p['pop_growth_3yr'] = np.where(p['pop_prev']>0, p['pop_cur']/p['pop_prev']-1, np.nan)

    u_cur  = ue[ue['year']==last_yr][['state_name','unemployment_rate']].rename(columns={'unemployment_rate':'ue_rate'})
    u_prev = ue[ue['year']==last_yr-3][['state_name','unemployment_rate']].rename(columns={'unemployment_rate':'ue_prev'})
    u = u_cur.merge(u_prev, on='state_name', how='left')
    u['ue_change_3yr'] = u['ue_rate'] - u['ue_prev']

    result = g[['state_name','gdp_growth_3yr','gdp_level_log']]
    result = result.merge(p[['state_name','pop_growth_3yr']], on='state_name', how='left')
    result = result.merge(u[['state_name','ue_rate','ue_change_3yr']], on='state_name', how='left')
    dc = result[result['state_name']=='District of Columbia'].copy()
    dc['state_name'] = 'Washington DC'
    return pd.concat([result, dc], ignore_index=True)

def compute_migration_features(last_yr):
    avail = [y for y in mig['year'].unique() if y <= last_yr]
    if not avail: return None, None
    sub    = mig[mig['year'] == max(avail)]
    od_mig = sub.groupby(['origin','destination'])['migrants'].sum().reset_index()
    od_mig = od_mig.rename(columns={'migrants':'od_migration'})
    inflow  = sub.groupby('destination')['migrants'].sum().rename('inflow')
    outflow = sub.groupby('origin')['migrants'].sum().rename('outflow')
    net = pd.DataFrame({'inflow':inflow, 'outflow':outflow}).fillna(0)
    net['net_migration'] = net['inflow'] - net['outflow']
    net = net.reset_index().rename(columns={'index':'state_name'})
    return od_mig, net

def add_external_features(feat_df, last_yr):
    state_feats       = compute_state_ext_features(last_yr)
    od_mig, net_mig   = compute_migration_features(last_yr)
    orig_f = state_feats.rename(columns={c: f'origin_{c}' for c in state_feats.columns if c!='state_name'}).rename(columns={'state_name':'origin'})
    dest_f = state_feats.rename(columns={c: f'dest_{c}'   for c in state_feats.columns if c!='state_name'}).rename(columns={'state_name':'destination'})
    feat_df = feat_df.merge(orig_f, on='origin', how='left')
    feat_df = feat_df.merge(dest_f, on='destination', how='left')
    if od_mig is not None:
        feat_df = feat_df.merge(od_mig, on=['origin','destination'], how='left')
        feat_df['od_migration']     = feat_df['od_migration'].fillna(0)
        feat_df['od_migration_log'] = np.log1p(feat_df['od_migration'])
        orig_net = net_mig.rename(columns={'state_name':'origin',      'net_migration':'origin_net_migration'})
        dest_net = net_mig.rename(columns={'state_name':'destination',  'net_migration':'dest_net_migration'})
        feat_df  = feat_df.merge(orig_net[['origin','origin_net_migration']], on='origin', how='left')
        feat_df  = feat_df.merge(dest_net[['destination','dest_net_migration']], on='destination', how='left')
    return feat_df

INT_FEATS = [
    'tons_lag1','tons_lag2','tons_lag3',
    'tons_mean_3yr','tons_std_3yr',
    'tons_mean_all','tons_cv_all',
    'tons_trend','tons_trend_norm','tons_yoy_last',
    'n_years_hist','n_commodities','modal_dist_band',
    'base_pred_log',
]
EXT_COLS = [
    'origin_gdp_growth_3yr','origin_gdp_level_log',
    'origin_pop_growth_3yr',
    'origin_ue_rate','origin_ue_change_3yr',
    'dest_gdp_growth_3yr','dest_gdp_level_log',
    'dest_pop_growth_3yr',
    'dest_ue_rate','dest_ue_change_3yr',
    'od_migration_log',
    'origin_net_migration','dest_net_migration',
]
ALL_FEATS = INT_FEATS + EXT_COLS
CAT_COL   = 'modal_dist_band'

# ── 학습 샘플 생성 ────────────────────────────────────────────────────────────
def make_3yr_samples(train_years, ctx_years, skip_target_years=None):
    """3yr-ahead 샘플 생성. base_pred = CommodityMedian3(base_year=fy)"""
    if skip_target_years is None: skip_target_years = set()
    samples = []
    for fy in sorted(train_years):
        ty = fy + 3
        if ty in skip_target_years:
            print(f"    Skip fy={fy}→ty={ty} (COVID filter)", flush=True)
            continue
        if ty in train_years or ty in ctx_years:
            src = df_raw[df_raw['year'] <= fy]
            act = route_agg(df_raw[df_raw['year'] == ty])
            ft  = compute_internal_feats(src, base_year=fy)
            ft  = add_external_features(ft, last_yr=fy)
            mg  = act[['origin','destination','tons']].merge(ft, on=['origin','destination'], how='left')
            mg  = mg.rename(columns={'tons':'actual_tons'})
            mg['residual']      = mg['actual_tons'] - mg['base_pred']
            mg['train_last_yr'] = fy
            samples.append(mg)
    return pd.concat(samples, ignore_index=True) if samples else None

def make_val_test_features(split_name, cfg, target):
    """Val/Test feature matrix 생성 (팀 split 파일에서 actual_tons 로드)"""
    d = SPLITS_DIR / split_name
    tgt_df = pd.read_csv(d / f'{target}.csv')   # origin, destination, year, tons

    if target == 'val':
        src       = pd.read_csv(d / 'train.csv')
        base_year = max(cfg['train'])
    else:
        train   = pd.read_csv(d / 'train.csv')
        context = pd.read_csv(d / 'context.csv')
        src     = pd.concat([train, context], ignore_index=True)
        base_year = cfg['context'][0]

    last_yr = LAST_YR[split_name][target]
    ft  = compute_internal_feats(src, base_year=base_year)
    ft  = add_external_features(ft, last_yr=last_yr)

    mg = tgt_df.merge(ft, on=['origin','destination'], how='left')
    mg = mg.rename(columns={'tons':'actual_tons'})
    return mg

def encode_cat(dfs, col):
    dfs  = [d.copy() for d in dfs]
    cats = sorted(pd.concat([d[col] for d in dfs]).astype(str).fillna('_na_').unique())
    ct   = pd.CategoricalDtype(categories=cats, ordered=False)
    for d in dfs:
        d[col] = d[col].astype(str).fillna('_na_').astype(ct).cat.codes
    return dfs

LGB_MICRO = dict(
    objective='regression', num_leaves=4, min_child_samples=500,
    learning_rate=0.05, n_estimators=100,
    subsample=0.8, colsample_bytree=0.8,
    reg_lambda=50.0, reg_alpha=5.0,
    verbose=-1, random_state=42,
)

# ── 전체 평가 ─────────────────────────────────────────────────────────────────
print("\n[STEP 3] 모델 학습 및 평가 (FAF4+FAF5, CommodityMedian3 base, tons-weighted RMSE)")
all_results = {}

for sn, cfg in SPLITS_CFG.items():
    print(f"\n  [{sn}]", flush=True)

    # val/test feature 계산
    vf = make_val_test_features(sn, cfg, 'val')
    xf = make_val_test_features(sn, cfg, 'test')

    # split_3: COVID filter (2020 target 제외)
    skip = {2020} if sn == 'split_3' else set()
    tf3  = make_3yr_samples(cfg['train'], cfg['context'], skip_target_years=skip)

    if tf3 is None or len(tf3) == 0:
        # baseline fallback (split_1 only가능성 낮지만 안전장치)
        vr = evaluate(vf['actual_tons'], vf['base_pred'].fillna(0))
        tr = evaluate(xf['actual_tons'], xf['base_pred'].fillna(0))
        all_results[sn] = {'val': vr, 'test': tr}
        print(f"    3yr 샘플 없음 → baseline  val_wRMSE={vr['RMSE']:.1f}", flush=True)
        continue

    print(f"    train_rows={len(tf3)}  splits={tf3['train_last_yr'].unique()}", flush=True)

    # Categorical encoding
    tf2, vf2, xf2 = encode_cat([tf3, vf.copy(), xf.copy()], CAT_COL)
    cat_idx = [ALL_FEATS.index(CAT_COL)]

    m = lgb.LGBMRegressor(**LGB_MICRO)
    m.fit(tf2[ALL_FEATS].fillna(0), tf2['residual'], categorical_feature=cat_idx)

    vp = np.clip(vf2['base_pred'].fillna(0).values + m.predict(vf2[ALL_FEATS].fillna(0)), 0, None)
    tp = np.clip(xf2['base_pred'].fillna(0).values + m.predict(xf2[ALL_FEATS].fillna(0)), 0, None)

    vr = evaluate(vf2['actual_tons'], vp)
    tr = evaluate(xf2['actual_tons'], tp)
    bv = evaluate(vf2['actual_tons'], vf2['base_pred'].fillna(0))   # baseline val

    all_results[sn] = {'val': vr, 'test': tr}
    mark = '✅' if vr['RMSE'] < bv['RMSE'] else '❌'
    print(f"    val  wRMSE={vr['RMSE']:>8.1f}  (baseline={bv['RMSE']:.1f})  {mark}  ({vr['RMSE']-bv['RMSE']:+.1f})")
    print(f"    test wRMSE={tr['RMSE']:>8.1f}", flush=True)

weights_cfg = {s: cfg['weight'] for s, cfg in SPLITS_CFG.items()}
vw = weighted_metrics({s: all_results[s]['val']  for s in SPLITS_CFG}, weights_cfg)
tw = weighted_metrics({s: all_results[s]['test'] for s in SPLITS_CFG}, weights_cfg)

print(f"\n=== 최종 결과 ===")
print(f"  val  weighted RMSE = {vw['weighted_RMSE']:.1f}")
print(f"  test weighted RMSE = {tw['weighted_RMSE']:.1f}")
print(f"  (팀 CommodityMedian3 baseline val = 16,378.6)")

# ── 결과 CSV 저장 ─────────────────────────────────────────────────────────────
print("\n[STEP 4] 결과 CSV 저장...")
rows = []
for sn in SPLITS_CFG:
    for tgt in ['val','test']:
        rows.append({'model':'LightGBM_Aligned', 'split':sn, 'target':tgt, **all_results[sn][tgt]})
result_csv = RESULT_DIR / 'lgbm_aligned_split_metrics.csv'
pd.DataFrame(rows).to_csv(result_csv, index=False)
print(f"  저장: {result_csv}")

# ── MLflow 로깅 ───────────────────────────────────────────────────────────────
print("\n[STEP 5] MLflow 로깅...")
mlflow.set_tracking_uri('https://mlflow.hyu.life')
mlflow.set_experiment('Truck_Route_Volume_Prediction')
AUTHOR = 'bayasgalan'
def mk(n): return n.replace('R2','R2_Score')

ts       = datetime.now().strftime('%m%d_%H%M%S')
run_name = f'{AUTHOR}_lgbm_ext_aligned_{ts}'[:250]

with mlflow.start_run(run_name=run_name) as run:
    mlflow.set_tags({
        'dataset_version' : 'faf4_faf5_fixed_state_route_v1',
        'primary_metric'  : 'weighted_RMSE',
        'metric_schema'   : 'mlflow_sample_compatible_v2',
        'metric_formula'  : 'tons_weighted_RMSE',
        'model_name'      : 'LightGBM_External_Aligned',
        'author'          : AUTHOR,
        'selection_status': 'candidate',
        'result_dir'      : str(RESULT_DIR),
        'base_model'      : 'CommodityMedian3',
        'base_val_wRMSE'  : '16378.6',
        'covid_filter'    : 'split_3 skip 2020 target',
        'features'        : f'internal({len(INT_FEATS)}) + external({len(EXT_COLS)})',
        'lgbm_params'     : str(LGB_MICRO),
        'split1_train':'2012-2018','split1_context':'2019','split1_val':'2021','split1_test':'2022','split1_weight':'0.2',
        'split2_train':'2012-2019','split2_context':'2020','split2_val':'2022','split2_test':'2023','split2_weight':'0.3',
        'split3_train':'2012-2020','split3_context':'2021','split3_val':'2023','split3_test':'2024','split3_weight':'0.5',
    })

    # test weighted (primary)
    for k, v in tw.items():
        if not np.isnan(v): mlflow.log_metric(mk(k), v)
    # val weighted
    for k, v in vw.items():
        if not np.isnan(v): mlflow.log_metric('val_' + mk(k), v)
    # split-level
    for sn, si in [('split_1',1),('split_2',2),('split_3',3)]:
        for m_name, v in all_results[sn]['test'].items():
            if not np.isnan(v): mlflow.log_metric(f'split{si}_{mk(m_name)}', v)
        for m_name, v in all_results[sn]['val'].items():
            if not np.isnan(v): mlflow.log_metric(f'val_split{si}_{mk(m_name)}', v)

    mlflow.log_artifact(str(result_csv))

print(f"\n✅ 완료!")
print(f"   run_name : {run_name}")
print(f"   run_id   : {run.info.run_id}")
print(f"   val  wRMSE = {vw['weighted_RMSE']:.1f}  (CommodityMedian3 baseline = 16,378.6,  Δ{vw['weighted_RMSE']-16378.6:+.1f})")
print(f"   test wRMSE = {tw['weighted_RMSE']:.1f}")
sys.stdout.flush()
