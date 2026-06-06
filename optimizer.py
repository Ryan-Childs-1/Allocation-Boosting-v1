from __future__ import annotations
import numpy as np
import pandas as pd
from gb_features import build_base, make_matrix


def _candidate_values(row, prob, pred_units, section):
    flm=max(float(row.get('flm',1)),1.0)
    rec_cap=float(row.get('alloc_rec_plus_1flm_cap',0))
    left=float(row.get('dc_pool_est',0))
    max_by_left=int(np.floor(left/flm))
    max_by_rec=int(np.floor(max(rec_cap,0)/flm))
    max_units=max(0,min(max_by_left,max_by_rec, int(np.ceil(max(pred_units+2,1)))))
    vals=[]
    for k in range(1,max_units+1):
        fit=-abs(k-pred_units)*0.45
        need=min(float(row.get('need_units',0)), k)/max(k,1)*0.25
        over=max(0,(float(row.get('supply',0))+k*flm)-float(row.get('demand_basis',0))-flm)/max(flm,1)
        review_bonus=0
        if section=='review':
            review_bonus=(1-float(row.get('item_need_rank_pct',1)))*0.35 + float(row.get('item_need_share',0))*0.2
        val=2.0*prob + fit + need + review_bonus - 0.35*over - 0.08*(k-1)
        vals.append((k, k*flm, val))
    return vals


def predict_with_optimizer(df: pd.DataFrame, bundle, eligible_only: bool=True):
    base=build_base(df)
    if eligible_only:
        mask=base['section_type'].isin(['allocate','review'])
    else:
        mask=pd.Series(True,index=base.index)
    work=base.loc[mask].copy().reset_index(names='orig_index')
    if work.empty:
        out=df.copy(); audit=pd.DataFrame(); return out,audit,{'rows':len(df),'eligible_rows':0,'allocated_rows':0,'total_final_alloc':0}
    X,_=make_matrix(work, bundle.feature_stats['feature_columns'], bundle.feature_stats)
    models=bundle.models
    work['gb_alloc_prob']=0.0; work['gb_pred_units']=0.0; work['gb_overstock_prob']=0.0
    for section,prefix in [('allocate','alloc'),('review','review')]:
        m=work['section_type'].eq(section).to_numpy()
        if m.any():
            work.loc[m,'gb_alloc_prob']=models[f'{prefix}_classifier'].predict_proba(X[m])[:,1]
            work.loc[m,'gb_pred_units']=np.clip(models[f'{prefix}_regressor'].predict(X[m]),0,999)
    if 'overstock_classifier' in models:
        work['gb_overstock_prob']=models['overstock_classifier'].predict_proba(X)[:,1]

    work['predicted_alloc']=0.0; work['predicted_units']=0; work['left_dc_before']=0.0; work['left_dc_after']=0.0; work['reason']='below_threshold'
    remaining={}
    for key,g in work.groupby('class_line_dc_bucket_key',sort=False):
        remaining[str(key)]=float(pd.to_numeric(g['dc_pool_est'],errors='coerce').fillna(0).max())
    thresholds={'allocate': float(bundle.metadata.get('allocate_threshold',0.48)), 'review': float(bundle.metadata.get('review_threshold',0.55))}
    order_sections=['allocate','review']
    for section in order_sections:
        sec=work[work['section_type'].eq(section)]
        for key,g in sec.groupby('class_line_dc_bucket_key',sort=False):
            key=str(key); candidates=[]
            for idx,row in g.iterrows():
                left=remaining.get(key,0.0); work.loc[idx,'left_dc_before']=left
                prob=float(row['gb_alloc_prob'])
                if left<=0:
                    work.loc[idx,'reason']='no_left_dc'; continue
                if prob < thresholds[section]:
                    continue
                for k,qty,val in _candidate_values(row, prob, float(row['gb_pred_units']), section):
                    if qty <= left + 1e-9:
                        # conservative penalty for overstock model
                        val -= float(row.get('gb_overstock_prob',0))*0.55
                        candidates.append((val, idx, k, qty, section, float(row.get('item_need_rank_pct',1))))
            # Review: prioritize item rank within item; Allocate: general value
            if section=='review':
                candidates.sort(key=lambda x:(x[5], -x[0], -x[2]))
            else:
                candidates.sort(key=lambda x:(-x[0], -x[2]))
            used=set()
            for val,idx,k,qty,section,_rank in candidates:
                if idx in used or val<=0: continue
                left=remaining.get(key,0.0)
                if qty <= left + 1e-9:
                    work.loc[idx,'predicted_units']=int(k); work.loc[idx,'predicted_alloc']=float(qty); work.loc[idx,'left_dc_before']=left
                    remaining[key]=max(0.0,left-qty); work.loc[idx,'left_dc_after']=remaining[key]
                    work.loc[idx,'reason']=f'{section}_gb_optimizer_selected'; used.add(idx)
            # one below-FLM leftover to best remaining row, still capped by Alloc Rec + 1 FLM
            left=remaining.get(key,0.0)
            if 0 < left:
                avail=g.loc[work.loc[g.index,'predicted_alloc'].le(0).to_numpy()].copy()
                if not avail.empty:
                    avail=avail[(avail['gb_alloc_prob']>=thresholds[section]) & (avail['alloc_rec_plus_1flm_cap']>=left)]
                    if not avail.empty:
                        score=avail['gb_alloc_prob'].astype(float)+avail['need_units'].astype(float).clip(0,3)*0.05
                        idx=score.idxmax(); flm=max(float(work.loc[idx,'flm']),1.0)
                        if left < flm:
                            work.loc[idx,'predicted_alloc']=float(left); work.loc[idx,'left_dc_before']=left; work.loc[idx,'left_dc_after']=0.0; work.loc[idx,'reason']=f'{section}_partial_leftover'
                            remaining[key]=0.0
    work['final_alloc_prediction']=work['predicted_alloc'].apply(lambda x: '' if pd.isna(x) or float(x)<=0 else int(round(float(x))))
    out=df.copy()
    final_col='Final Alloc.' if 'Final Alloc.' in out.columns else ('Final Alloc' if 'Final Alloc' in out.columns else 'Final Alloc.')
    if final_col not in out.columns: out[final_col]=''
    out[final_col]=out[final_col].astype('object')
    for _,r in work.iterrows():
        out.at[int(r['orig_index']), final_col]=r['final_alloc_prediction']
    work['alloc_rec_cap_violation']=(pd.to_numeric(work['predicted_alloc'],errors='coerce').fillna(0) > work['alloc_rec_plus_1flm_cap']+1e-9).astype(int)
    audit_cols=['orig_index','section_type','site_key','item_key','class_key','line_key','dc_avail_bucket','flm','alloc_rec','proj_demand','left_dc_clean','dc_pool_est','need_units','gb_alloc_prob','gb_pred_units','gb_overstock_prob','predicted_units','predicted_alloc','left_dc_before','left_dc_after','alloc_rec_cap_violation','reason']
    audit=work[[c for c in audit_cols if c in work.columns]].copy()
    total=pd.to_numeric(work['predicted_alloc'],errors='coerce').fillna(0)
    summary={'rows':int(len(df)),'eligible_rows':int(len(work)),'ignored_rows':int(len(df)-len(work)),'allocated_rows':int((total>0).sum()),'total_final_alloc':int(total.sum()),'alloc_rec_cap_violations':int(work['alloc_rec_cap_violation'].sum()),'allocate_rows_allocated':int(((work['section_type']=='allocate')&(total>0)).sum()),'review_rows_allocated':int(((work['section_type']=='review')&(total>0)).sum())}
    return out,audit,summary
