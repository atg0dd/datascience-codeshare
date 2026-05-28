"""
실험: LightGBM 학습 샘플 시작 연도(min_fy) 변경
  - 2012 (전체) vs 2015 vs 2016 vs 2017 (FAF5 시작)
  - 유저 가설: FAF4 샘플이 distribution shift 유발 → FAF5-only가 나을 수 있음
"""
import sys, warnings
warnings.filterwarnings('ignore')
import pandas as pd
import numpy as np
import lightgbm as lgb
from pathlib import Path

REPO_ROOT  = Path(__file__).resolve().parents[3]
FAF45_PATH = REPO_ROOT / 'bayasgalan' / 'data' / 'faf4_faf5_fixed.csv'
EXT_DIR    = REPO_ROOT / 'bayasgalan' / 'data' / 'additional_dataset'
SPLITS_DIR = REPO_ROOT / 'data' / 'faf4_faf5_fixed_year_splits'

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

print("Loading data...", flush=True)
df_raw = pd.read_csv(FAF45_PATH)
gdp = pd.read_csv(EXT_DIR / 'state_unify_gdp.csv')
pop = pd.read_csv(EXT_DIR / 'population_by_states.csv')
ue  = pd.read_csv(EXT_DIR / 'state_unify_ue-rate.csv')
mig = pd.read_csv(EXT_DIR / 'migration_od_annual.csv')
mig['origin']      = mig['origin'].replace({'District of Columbia': 'Washington DC'})
mig['destination'] = mig['destination'].replace({'District of Columbia': 'Washington DC'})
print("Data loaded.", flush=True)

def evaluate(actual, pred):
    yt=np.clip(np.asarray(actual,dtype=float),0,None); yp=np.clip(np.asarray(pred,dtype=float),0,None)
    err=yt-yp; w=yt/(yt.sum()+1e-9)
    return float(np.sqrt(np.sum(w*err**2)))

def route_agg(d):
    return d.groupby(['origin','destination','year'],as_index=False)['tons'].sum()

def cm_pred3(src, base_year):
    src_f = src[src['year'].isin([base_year-2, base_year-1, base_year])]
    if src_f.empty: src_f = src
    c = (src_f.groupby(['origin','destination','commodity','year'],as_index=False)['tons'].sum()
              .groupby(['origin','destination','commodity'],as_index=False)['tons'].median())
    return (c.groupby(['origin','destination'],as_index=False)['tons'].sum()
             .rename(columns={'tons':'base_pred'}))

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
        xi=np.arange(n,dtype=float); xd=xi-xi.mean()
        sl=(av.values.astype(float)@xd)/(xd@xd)
        r['tons_trend']=sl; r['tons_trend_norm']=np.where(ma!=0,sl/ma,0.)
        lv=pivot[sorted(years)[-1]].values.astype(float); pv=pivot[sorted(years)[-2]].values.astype(float)
        r['tons_yoy_last']=np.where(pv!=0,(lv-pv)/pv,0.)
    else:
        r['tons_trend']=0.; r['tons_trend_norm']=0.; r['tons_yoy_last']=0.
    r['n_years_hist']=n
    nc=src_df.groupby(['origin','destination'])['commodity'].nunique().reset_index().rename(columns={'commodity':'n_commodities'})
    r=r.merge(nc,on=['origin','destination'],how='left')
    db=(src_df.groupby(['origin','destination','distance_band'])['tons'].sum().reset_index()
              .sort_values('tons',ascending=False)
              .groupby(['origin','destination'],as_index=False).first()
              [['origin','destination','distance_band']].rename(columns={'distance_band':'modal_dist_band'}))
    r=r.merge(db,on=['origin','destination'],how='left')
    base=cm_pred3(src_df,base_year); r=r.merge(base,on=['origin','destination'],how='left')
    r['base_pred']=r['base_pred'].fillna(0); r['base_pred_log']=np.log1p(r['base_pred'])
    return r

def compute_state_ext(last_yr):
    g_cur=gdp[gdp['year']==last_yr][['state_name','real_GDP']].rename(columns={'real_GDP':'gdp_cur'})
    g_prev=gdp[gdp['year']==last_yr-3][['state_name','real_GDP']].rename(columns={'real_GDP':'gdp_prev'})
    g=g_cur.merge(g_prev,on='state_name',how='left')
    g['gdp_growth_3yr']=np.where(g['gdp_prev']>0,g['gdp_cur']/g['gdp_prev']-1,np.nan)
    g['gdp_level_log']=np.log1p(g['gdp_cur'].fillna(0))
    p_cur=pop[pop['year']==last_yr][['state_name','population']].rename(columns={'population':'pop_cur'})
    p_prev=pop[pop['year']==last_yr-3][['state_name','population']].rename(columns={'population':'pop_prev'})
    p=p_cur.merge(p_prev,on='state_name',how='left')
    p['pop_growth_3yr']=np.where(p['pop_prev']>0,p['pop_cur']/p['pop_prev']-1,np.nan)
    u_cur=ue[ue['year']==last_yr][['state_name','unemployment_rate']].rename(columns={'unemployment_rate':'ue_rate'})
    u_prev=ue[ue['year']==last_yr-3][['state_name','unemployment_rate']].rename(columns={'unemployment_rate':'ue_prev'})
    u=u_cur.merge(u_prev,on='state_name',how='left'); u['ue_change_3yr']=u['ue_rate']-u['ue_prev']
    res=g[['state_name','gdp_growth_3yr','gdp_level_log']]
    res=res.merge(p[['state_name','pop_growth_3yr']],on='state_name',how='left')
    res=res.merge(u[['state_name','ue_rate','ue_change_3yr']],on='state_name',how='left')
    dc=res[res['state_name']=='District of Columbia'].copy(); dc['state_name']='Washington DC'
    return pd.concat([res,dc],ignore_index=True)

def compute_mig(last_yr):
    avail=[y for y in mig['year'].unique() if y<=last_yr]
    if not avail: return None,None
    sub=mig[mig['year']==max(avail)]
    od=sub.groupby(['origin','destination'])['migrants'].sum().reset_index().rename(columns={'migrants':'od_migration'})
    inf=sub.groupby('destination')['migrants'].sum().rename('inflow')
    out=sub.groupby('origin')['migrants'].sum().rename('outflow')
    net=pd.DataFrame({'inflow':inf,'outflow':out}).fillna(0); net['net_migration']=net['inflow']-net['outflow']
    net=net.reset_index().rename(columns={'index':'state_name'})
    return od, net

def add_ext(df, last_yr):
    sf=compute_state_ext(last_yr); od,net=compute_mig(last_yr)
    of=sf.rename(columns={c:f'origin_{c}' for c in sf.columns if c!='state_name'}).rename(columns={'state_name':'origin'})
    df_=df.rename(columns={c:f'dest_{c}'   for c in sf.columns if c!='state_name'}).rename(columns={'state_name':'destination'}) if False else sf.rename(columns={c:f'dest_{c}' for c in sf.columns if c!='state_name'}).rename(columns={'state_name':'destination'})
    feat_df=df.merge(of,on='origin',how='left').merge(df_,on='destination',how='left')
    if od is not None:
        feat_df=feat_df.merge(od,on=['origin','destination'],how='left')
        feat_df['od_migration']=feat_df['od_migration'].fillna(0)
        feat_df['od_migration_log']=np.log1p(feat_df['od_migration'])
        on=net.rename(columns={'state_name':'origin','net_migration':'origin_net_migration'})
        dn=net.rename(columns={'state_name':'destination','net_migration':'dest_net_migration'})
        feat_df=feat_df.merge(on[['origin','origin_net_migration']],on='origin',how='left')
        feat_df=feat_df.merge(dn[['destination','dest_net_migration']],on='destination',how='left')
    return feat_df

INT_F=['tons_lag1','tons_lag2','tons_lag3','tons_mean_3yr','tons_std_3yr','tons_mean_all','tons_cv_all',
       'tons_trend','tons_trend_norm','tons_yoy_last','n_years_hist','n_commodities','modal_dist_band','base_pred_log']
EXT_C=['origin_gdp_growth_3yr','origin_gdp_level_log','origin_pop_growth_3yr','origin_ue_rate','origin_ue_change_3yr',
       'dest_gdp_growth_3yr','dest_gdp_level_log','dest_pop_growth_3yr','dest_ue_rate','dest_ue_change_3yr',
       'od_migration_log','origin_net_migration','dest_net_migration']
ALL_F=INT_F+EXT_C; CAT='modal_dist_band'
LGB=dict(objective='regression',num_leaves=4,min_child_samples=500,learning_rate=0.05,n_estimators=100,
         subsample=0.8,colsample_bytree=0.8,reg_lambda=50.0,reg_alpha=5.0,verbose=-1,random_state=42)

def get_vt_feats(sn, cfg, tgt):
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

def make_samples(train_yrs, ctx_yrs, skip=None, min_fy=None):
    if skip is None: skip=set()
    out=[]
    for fy in sorted(train_yrs):
        if min_fy and fy<min_fy: continue
        ty=fy+3
        if ty in skip: continue
        if ty in train_yrs or ty in ctx_yrs:
            src=df_raw[df_raw['year']<=fy]; act=route_agg(df_raw[df_raw['year']==ty])
            ft=compute_feats(src,fy); ft=add_ext(ft,fy)
            mg=act[['origin','destination','tons']].merge(ft,on=['origin','destination'],how='left')
            mg=mg.rename(columns={'tons':'actual_tons'}); mg['residual']=mg['actual_tons']-mg['base_pred']
            mg['fy']=fy; out.append(mg)
    return pd.concat(out,ignore_index=True) if out else None

# ── val/test feature 캐시 (반복 계산 방지) ────────────────────────────────
print("Computing val/test features (cached)...", flush=True)
vt_cache={}
for sn,cfg in SPLITS_CFG.items():
    vt_cache[(sn,'val')]  = get_vt_feats(sn,cfg,'val')
    vt_cache[(sn,'test')] = get_vt_feats(sn,cfg,'test')
    print(f"  {sn} done", flush=True)

W={s:cfg['weight'] for s,cfg in SPLITS_CFG.items()}

def run(min_fy):
    res={}
    for sn,cfg in SPLITS_CFG.items():
        vf=vt_cache[(sn,'val')]; xf=vt_cache[(sn,'test')]
        skip_t={2020} if sn=='split_3' else set()
        tf=make_samples(cfg['train'],cfg['context'],skip=skip_t,min_fy=min_fy)
        if tf is None or len(tf)==0:
            res[sn]={'val':evaluate(vf['actual_tons'],vf['base_pred'].fillna(0)),
                     'test':evaluate(xf['actual_tons'],xf['base_pred'].fillna(0)),
                     'n':0,'fys':'fallback'}; continue
        tf2,vf2,xf2=encode([tf,vf.copy(),xf.copy()],CAT); ci=[ALL_F.index(CAT)]
        m=lgb.LGBMRegressor(**LGB); m.fit(tf2[ALL_F].fillna(0),tf2['residual'],categorical_feature=ci)
        vp=np.clip(vf2['base_pred'].fillna(0).values+m.predict(vf2[ALL_F].fillna(0)),0,None)
        tp=np.clip(xf2['base_pred'].fillna(0).values+m.predict(xf2[ALL_F].fillna(0)),0,None)
        fys=sorted(tf['fy'].unique())
        res[sn]={'val':evaluate(vf2['actual_tons'],vp),'test':evaluate(xf2['actual_tons'],tp),
                 'n':len(tf),'fys':f"{fys[0]}-{fys[-1]}"}
    vw=sum(W[s]*res[s]['val'] for s in SPLITS_CFG); tw=sum(W[s]*res[s]['test'] for s in SPLITS_CFG)
    return vw,tw,res

# baseline
bv=sum(W[s]*evaluate(vt_cache[(s,'val')]['actual_tons'],vt_cache[(s,'val')]['base_pred'].fillna(0)) for s in SPLITS_CFG)
bt=sum(W[s]*evaluate(vt_cache[(s,'test')]['actual_tons'],vt_cache[(s,'test')]['base_pred'].fillna(0)) for s in SPLITS_CFG)

print(f"\n=== min_fy 실험 결과 ===")
print(f"{'min_fy':<8} {'val_wRMSE':>10} {'test_wRMSE':>11}  split samples")
print("-"*75)
print(f"{'CM3 base':<8} {bv:>10.1f} {bt:>11.1f}  (baseline)")

for min_fy in [None, 2015, 2016, 2017]:
    label=str(min_fy) if min_fy else '2012'
    vw,tw,res=run(min_fy)
    ns=' | '.join(f"{sn}:n={res[sn]['n']}({res[sn]['fys']})" for sn in SPLITS_CFG)
    mark='✅' if vw<bv else '❌'
    print(f"{label:<8} {vw:>10.1f} {tw:>11.1f}  {mark}  {ns}", flush=True)

sys.stdout.flush()
