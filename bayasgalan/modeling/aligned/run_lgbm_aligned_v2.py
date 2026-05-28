"""
LightGBM Aligned v2 — FAF5-only training samples + CM3 base + tons-weighted RMSE

기존 run_lgbm_aligned.py (min_fy=2012)와 달리:
  - LightGBM 학습 샘플: fy >= 2017 (FAF5 시대만)
  - Base: CommodityMedian3 (FAF4+FAF5로 계산)
  - Metric: tons-weighted RMSE

실험 결론: FAF4 샘플은 distribution shift 유발 → FAF5-only가 나음
"""
import sys, warnings
warnings.filterwarnings('ignore')
import pandas as pd
import numpy as np
import lightgbm as lgb
from pathlib import Path
import mlflow
from datetime import datetime

REPO_ROOT  = Path(__file__).resolve().parents[3]
FAF45_PATH = REPO_ROOT / 'bayasgalan' / 'data' / 'faf4_faf5_fixed.csv'
EXT_DIR    = REPO_ROOT / 'bayasgalan' / 'data' / 'additional_dataset'
SPLITS_DIR = REPO_ROOT / 'data' / 'faf4_faf5_fixed_year_splits'
RESULT_DIR = REPO_ROOT / 'bayasgalan' / 'results' / 'aligned'
RESULT_DIR.mkdir(parents=True, exist_ok=True)

SPLITS_CFG = {
    'split_1': {'train': list(range(2012,2019)), 'context':[2019], 'val':[2021], 'test':[2022], 'weight':0.2},
    'split_2': {'train': list(range(2012,2020)), 'context':[2020], 'val':[2022], 'test':[2023], 'weight':0.3},
    'split_3': {'train': list(range(2012,2021)), 'context':[2021], 'val':[2023], 'test':[2024], 'weight':0.5},
}
LAST_YR = {
    'split_1': {'val': 2018, 'test': 2019},
    'split_2': {'val': 2019, 'test': 2020},
    'split_3': {'val': 2020, 'test': 2021},
}
MIN_FY = 2017   # FAF5 시작 연도

print("Loading data...", flush=True)
df_raw = pd.read_csv(FAF45_PATH)
gdp = pd.read_csv(EXT_DIR / 'state_unify_gdp.csv')
pop = pd.read_csv(EXT_DIR / 'population_by_states.csv')
ue  = pd.read_csv(EXT_DIR / 'state_unify_ue-rate.csv')
mig = pd.read_csv(EXT_DIR / 'migration_od_annual.csv')
mig['origin']      = mig['origin'].replace({'District of Columbia': 'Washington DC'})
mig['destination'] = mig['destination'].replace({'District of Columbia': 'Washington DC'})

def evaluate(actual, pred):
    yt=np.clip(np.asarray(actual,dtype=float),0,None); yp=np.clip(np.asarray(pred,dtype=float),0,None)
    err=yt-yp; w=yt/(yt.sum()+1e-9)
    rmse=float(np.sqrt(np.sum(w*err**2))); mae=float(np.mean(np.abs(err)))
    wmape=float(np.sum(np.abs(err))/(np.sum(yt)+1e-9))
    rmsle=float(np.sqrt(np.mean((np.log1p(yp)-np.log1p(yt))**2)))
    ss_res=np.sum(err**2); ss_tot=np.sum((yt-yt.mean())**2)
    r2=float(1-ss_res/ss_tot) if ss_tot>0 else float('nan')
    return {'RMSE':rmse,'MAE':mae,'WMAPE':wmape,'RMSLE':rmsle,'R2':r2}

def wm(sr, w):
    return {f'weighted_{k}': sum(w[s]*sr[s][k] for s in w) for k in ['RMSE','MAE','WMAPE','RMSLE','R2']}

def route_agg(d): return d.groupby(['origin','destination','year'],as_index=False)['tons'].sum()

def cm_pred3(src, base_year):
    src_f=src[src['year'].isin([base_year-2,base_year-1,base_year])]
    if src_f.empty: src_f=src
    c=(src_f.groupby(['origin','destination','commodity','year'],as_index=False)['tons'].sum()
            .groupby(['origin','destination','commodity'],as_index=False)['tons'].median())
    return (c.groupby(['origin','destination'],as_index=False)['tons'].sum().rename(columns={'tons':'base_pred'}))

def compute_feats(src_df, base_year):
    ryr=route_agg(src_df); years=sorted(ryr['year'].unique()); n=len(years)
    pivot=ryr.pivot_table(index=['origin','destination'],columns='year',values='tons',fill_value=0)
    r=pivot.reset_index()[['origin','destination']].copy()
    for i,yr in enumerate(sorted(years,reverse=True)[:3],1): r[f'tons_lag{i}']=pivot[yr].values
    for c in ['tons_lag2','tons_lag3']:
        if c not in r.columns: r[c]=np.nan
    rec=sorted(years)[-3:]; rv=pivot[rec]
    r['tons_mean_3yr']=rv.mean(axis=1).values; r['tons_std_3yr']=rv.std(axis=1).fillna(0).values
    av=pivot[years]; ma=av.mean(axis=1).values; sa=av.std(axis=1).fillna(0).values
    r['tons_mean_all']=ma; r['tons_cv_all']=np.where(ma!=0,sa/ma,0.)
    if n>=2:
        xi=np.arange(n,dtype=float); xd=xi-xi.mean(); sl=(av.values.astype(float)@xd)/(xd@xd)
        r['tons_trend']=sl; r['tons_trend_norm']=np.where(ma!=0,sl/ma,0.)
        lv=pivot[sorted(years)[-1]].values.astype(float); pv=pivot[sorted(years)[-2]].values.astype(float)
        r['tons_yoy_last']=np.where(pv!=0,(lv-pv)/pv,0.)
    else:
        r['tons_trend']=0.; r['tons_trend_norm']=0.; r['tons_yoy_last']=0.
    r['n_years_hist']=n
    nc=src_df.groupby(['origin','destination'])['commodity'].nunique().reset_index().rename(columns={'commodity':'n_commodities'})
    r=r.merge(nc,on=['origin','destination'],how='left')
    db=(src_df.groupby(['origin','destination','distance_band'])['tons'].sum().reset_index()
              .sort_values('tons',ascending=False).groupby(['origin','destination'],as_index=False).first()
              [['origin','destination','distance_band']].rename(columns={'distance_band':'modal_dist_band'}))
    r=r.merge(db,on=['origin','destination'],how='left')
    base=cm_pred3(src_df,base_year); r=r.merge(base,on=['origin','destination'],how='left')
    r['base_pred']=r['base_pred'].fillna(0); r['base_pred_log']=np.log1p(r['base_pred'])
    return r

def compute_state_ext(ly):
    g_c=gdp[gdp['year']==ly][['state_name','real_GDP']].rename(columns={'real_GDP':'gdp_cur'})
    g_p=gdp[gdp['year']==ly-3][['state_name','real_GDP']].rename(columns={'real_GDP':'gdp_prev'})
    g=g_c.merge(g_p,on='state_name',how='left')
    g['gdp_growth_3yr']=np.where(g['gdp_prev']>0,g['gdp_cur']/g['gdp_prev']-1,np.nan)
    g['gdp_level_log']=np.log1p(g['gdp_cur'].fillna(0))
    p_c=pop[pop['year']==ly][['state_name','population']].rename(columns={'population':'pop_cur'})
    p_p=pop[pop['year']==ly-3][['state_name','population']].rename(columns={'population':'pop_prev'})
    p=p_c.merge(p_p,on='state_name',how='left')
    p['pop_growth_3yr']=np.where(p['pop_prev']>0,p['pop_cur']/p['pop_prev']-1,np.nan)
    u_c=ue[ue['year']==ly][['state_name','unemployment_rate']].rename(columns={'unemployment_rate':'ue_rate'})
    u_p=ue[ue['year']==ly-3][['state_name','unemployment_rate']].rename(columns={'unemployment_rate':'ue_prev'})
    u=u_c.merge(u_p,on='state_name',how='left'); u['ue_change_3yr']=u['ue_rate']-u['ue_prev']
    res=g[['state_name','gdp_growth_3yr','gdp_level_log']]
    res=res.merge(p[['state_name','pop_growth_3yr']],on='state_name',how='left')
    res=res.merge(u[['state_name','ue_rate','ue_change_3yr']],on='state_name',how='left')
    dc=res[res['state_name']=='District of Columbia'].copy(); dc['state_name']='Washington DC'
    return pd.concat([res,dc],ignore_index=True)

def compute_mig(ly):
    avail=[y for y in mig['year'].unique() if y<=ly]
    if not avail: return None,None
    sub=mig[mig['year']==max(avail)]
    od=sub.groupby(['origin','destination'])['migrants'].sum().reset_index().rename(columns={'migrants':'od_migration'})
    inf=sub.groupby('destination')['migrants'].sum().rename('inflow')
    out=sub.groupby('origin')['migrants'].sum().rename('outflow')
    net=pd.DataFrame({'inflow':inf,'outflow':out}).fillna(0); net['net_migration']=net['inflow']-net['outflow']
    net=net.reset_index().rename(columns={'index':'state_name'})
    return od,net

def add_ext(df, ly):
    sf=compute_state_ext(ly); od,net=compute_mig(ly)
    of=sf.rename(columns={c:f'origin_{c}' for c in sf.columns if c!='state_name'}).rename(columns={'state_name':'origin'})
    df_=sf.rename(columns={c:f'dest_{c}' for c in sf.columns if c!='state_name'}).rename(columns={'state_name':'destination'})
    feat=df.merge(of,on='origin',how='left').merge(df_,on='destination',how='left')
    if od is not None:
        feat=feat.merge(od,on=['origin','destination'],how='left')
        feat['od_migration']=feat['od_migration'].fillna(0); feat['od_migration_log']=np.log1p(feat['od_migration'])
        on=net.rename(columns={'state_name':'origin','net_migration':'origin_net_migration'})
        dn=net.rename(columns={'state_name':'destination','net_migration':'dest_net_migration'})
        feat=feat.merge(on[['origin','origin_net_migration']],on='origin',how='left')
        feat=feat.merge(dn[['destination','dest_net_migration']],on='destination',how='left')
    return feat

INT_F=['tons_lag1','tons_lag2','tons_lag3','tons_mean_3yr','tons_std_3yr','tons_mean_all','tons_cv_all',
       'tons_trend','tons_trend_norm','tons_yoy_last','n_years_hist','n_commodities','modal_dist_band','base_pred_log']
EXT_C=['origin_gdp_growth_3yr','origin_gdp_level_log','origin_pop_growth_3yr','origin_ue_rate','origin_ue_change_3yr',
       'dest_gdp_growth_3yr','dest_gdp_level_log','dest_pop_growth_3yr','dest_ue_rate','dest_ue_change_3yr',
       'od_migration_log','origin_net_migration','dest_net_migration']
ALL_F=INT_F+EXT_C; CAT='modal_dist_band'
LGB=dict(objective='regression',num_leaves=4,min_child_samples=500,learning_rate=0.05,n_estimators=100,
         subsample=0.8,colsample_bytree=0.8,reg_lambda=50.0,reg_alpha=5.0,verbose=-1,random_state=42)

def get_vt(sn, cfg, tgt):
    d=SPLITS_DIR/sn; tdf=pd.read_csv(d/f'{tgt}.csv')
    if tgt=='val':
        src=pd.read_csv(d/'train.csv'); by=max(cfg['train'])
    else:
        src=pd.concat([pd.read_csv(d/'train.csv'),pd.read_csv(d/'context.csv')],ignore_index=True)
        by=cfg['context'][0]
    ft=compute_feats(src,by); ft=add_ext(ft,LAST_YR[sn][tgt])
    return tdf.merge(ft,on=['origin','destination'],how='left').rename(columns={'tons':'actual_tons'})

def encode(dfs,col):
    dfs=[d.copy() for d in dfs]
    cats=sorted(pd.concat([d[col] for d in dfs]).astype(str).fillna('_na_').unique())
    ct=pd.CategoricalDtype(categories=cats,ordered=False)
    for d in dfs: d[col]=d[col].astype(str).fillna('_na_').astype(ct).cat.codes
    return dfs

def make_samples(train_yrs, ctx_yrs, skip=None):
    if skip is None: skip=set()
    out=[]
    for fy in sorted(train_yrs):
        if fy < MIN_FY: continue          # FAF5-only
        ty=fy+3
        if ty in skip: continue
        if ty in train_yrs or ty in ctx_yrs:
            src=df_raw[df_raw['year']<=fy]; act=route_agg(df_raw[df_raw['year']==ty])
            ft=compute_feats(src,fy); ft=add_ext(ft,fy)
            mg=act[['origin','destination','tons']].merge(ft,on=['origin','destination'],how='left')
            mg=mg.rename(columns={'tons':'actual_tons'}); mg['residual']=mg['actual_tons']-mg['base_pred']
            mg['fy']=fy; out.append(mg)
    return pd.concat(out,ignore_index=True) if out else None

print("\n[STEP] 모델 학습 + 평가...", flush=True)
all_results={}; W={s:cfg['weight'] for s,cfg in SPLITS_CFG.items()}

for sn,cfg in SPLITS_CFG.items():
    print(f"  {sn}...", end='', flush=True)
    vf=get_vt(sn,cfg,'val'); xf=get_vt(sn,cfg,'test')
    skip_t={2020} if sn=='split_3' else set()
    tf=make_samples(cfg['train'],cfg['context'],skip=skip_t)

    if tf is None or len(tf)==0:
        # fallback: CommodityMedian3 baseline
        all_results[sn]={'val':evaluate(vf['actual_tons'],vf['base_pred'].fillna(0)),
                         'test':evaluate(xf['actual_tons'],xf['base_pred'].fillna(0)),
                         'note':'fallback_to_cm3'}
        print(f" fallback(no FAF5 samples)")
        continue

    tf2,vf2,xf2=encode([tf,vf.copy(),xf.copy()],CAT); ci=[ALL_F.index(CAT)]
    m=lgb.LGBMRegressor(**LGB); m.fit(tf2[ALL_F].fillna(0),tf2['residual'],categorical_feature=ci)
    vp=np.clip(vf2['base_pred'].fillna(0).values+m.predict(vf2[ALL_F].fillna(0)),0,None)
    tp=np.clip(xf2['base_pred'].fillna(0).values+m.predict(xf2[ALL_F].fillna(0)),0,None)
    all_results[sn]={'val':evaluate(vf2['actual_tons'],vp),'test':evaluate(xf2['actual_tons'],tp),
                     'note':f"fy={sorted(tf['fy'].unique())}"}
    bv=evaluate(vf['actual_tons'],vf['base_pred'].fillna(0))
    mark='✅' if all_results[sn]['val']['RMSE']<bv['RMSE'] else '❌'
    print(f" val={all_results[sn]['val']['RMSE']:.1f}(base={bv['RMSE']:.1f}) {mark}")

vw=wm({s:all_results[s]['val']  for s in SPLITS_CFG},W)
tw=wm({s:all_results[s]['test'] for s in SPLITS_CFG},W)
print(f"\n=== 최종 ===")
print(f"  val  wRMSE = {vw['weighted_RMSE']:.1f}  (CM3 baseline = 16,378.6)")
print(f"  test wRMSE = {tw['weighted_RMSE']:.1f}")

# CSV
rows=[]
for sn in SPLITS_CFG:
    for tgt in ['val','test']:
        rows.append({'model':'LightGBM_Aligned_v2','split':sn,'target':tgt,**all_results[sn][tgt],'note':all_results[sn]['note']})
result_csv=RESULT_DIR/'lgbm_aligned_v2_split_metrics.csv'
pd.DataFrame(rows).to_csv(result_csv,index=False)

# MLflow
mlflow.set_tracking_uri('https://mlflow.hyu.life')
mlflow.set_experiment('Truck_Route_Volume_Prediction')
def mk(n): return n.replace('R2','R2_Score')
ts=datetime.now().strftime('%m%d_%H%M%S')
run_name=f'bayasgalan_lgbm_ext_aligned_v2_{ts}'

with mlflow.start_run(run_name=run_name) as run:
    mlflow.set_tags({
        'dataset_version':'faf4_faf5_fixed_state_route_v1',
        'primary_metric':'weighted_RMSE','metric_schema':'mlflow_sample_compatible_v2',
        'metric_formula':'tons_weighted_RMSE','model_name':'LightGBM_External_Aligned_v2',
        'author':'bayasgalan','selection_status':'candidate','result_dir':str(RESULT_DIR),
        'base_model':'CommodityMedian3','base_val_wRMSE':'16378.6',
        'lgbm_train_samples':f'FAF5-only (min_fy={MIN_FY})',
        'note':'FAF4 samples cause distribution shift; FAF5-only training is better but limited to 1yr samples',
        'split1_train':'2012-2018','split1_context':'2019','split1_val':'2021','split1_test':'2022','split1_weight':'0.2',
        'split2_train':'2012-2019','split2_context':'2020','split2_val':'2022','split2_test':'2023','split2_weight':'0.3',
        'split3_train':'2012-2020','split3_context':'2021','split3_val':'2023','split3_test':'2024','split3_weight':'0.5',
    })
    for k,v in tw.items():
        if not np.isnan(v): mlflow.log_metric(mk(k),v)
    for k,v in vw.items():
        if not np.isnan(v): mlflow.log_metric('val_'+mk(k),v)
    for sn,si in [('split_1',1),('split_2',2),('split_3',3)]:
        for m_,v in all_results[sn]['test'].items():
            if isinstance(v,float) and not np.isnan(v): mlflow.log_metric(f'split{si}_{mk(m_)}',v)
        for m_,v in all_results[sn]['val'].items():
            if isinstance(v,float) and not np.isnan(v): mlflow.log_metric(f'val_split{si}_{mk(m_)}',v)
    mlflow.log_artifact(str(result_csv))

print(f"\n✅ MLflow 기록 완료")
print(f"   run_name : {run_name}")
print(f"   run_id   : {run.info.run_id}")
sys.stdout.flush()
