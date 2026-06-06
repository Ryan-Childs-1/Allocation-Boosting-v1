from __future__ import annotations
import hashlib
import numpy as np
import pandas as pd
from schema import build_column_map

NUM_FIELDS = ['department_id','class_id','line_id','mil','flm','dc_flm','l30','d30','d60','lw','ttm','qoh','supply','dc_avail','proj_demand','alloc_rec','final_alloc','left_dc','final_supply','cost','retail','gm_pct']
TXT_FIELDS = ['department_id','department_name','class_id','class_name','line_id','line_name','item','description','site','site_name','region','zone','store_size','rank','flag']


def _num(df,cmap,field,default=0.0):
    col=cmap.get(field)
    if col in df.columns: return pd.to_numeric(df[col], errors='coerce')
    return pd.Series(default,index=df.index,dtype='float64')

def _txt(df,cmap,field,default=''):
    col=cmap.get(field)
    if col in df.columns: return df[col].astype('string').fillna(default).astype(str).str.strip()
    return pd.Series(default,index=df.index,dtype='object')

def safe_div(a,b,default=0.0):
    a=pd.Series(a); b=pd.Series(b)
    out=pd.to_numeric(a,errors='coerce')/pd.to_numeric(b,errors='coerce').replace(0,np.nan)
    return out.replace([np.inf,-np.inf],np.nan).fillna(default)

def stable_hash(x,buckets):
    s='' if x is None else str(x)
    return int.from_bytes(hashlib.blake2b(s.encode('utf-8','ignore'),digest_size=8).digest(),'little')%buckets

def section_from_flag(flag):
    f=flag.astype(str).str.upper().fillna('')
    no=((f.str.contains('NO')&f.str.contains('ALLOC'))|f.str.startswith('Z - NO')|f.str.startswith('Z NO'))
    rev=f.str.contains('REVIEW')
    alloc=f.str.contains('ALLOC') & ~no
    return pd.Series(np.select([alloc,rev,no],['allocate','review','z_no_alloc'],default='other'),index=flag.index)

def dc_avail_bucket_units(dc):
    x=pd.to_numeric(dc,errors='coerce').fillna(0).clip(lower=0)
    bins=[-0.1,0,25,50,100,200,500,1000,np.inf]
    labels=['dc_zero','dc_001_to_025_units','dc_026_to_050_units','dc_051_to_100_units','dc_101_to_200_units','dc_201_to_500_units','dc_501_to_1000_units','dc_1000_plus_units']
    return pd.cut(x,bins=bins,labels=labels,include_lowest=True).astype(str).replace('nan','dc_zero')

def build_base(df: pd.DataFrame) -> pd.DataFrame:
    cmap=build_column_map(df)
    out=pd.DataFrame(index=df.index)
    for f in NUM_FIELDS:
        default=1.0 if f in ['flm','dc_flm'] else 0.0
        if f=='left_dc': default=np.nan
        out[f]=_num(df,cmap,f,default).fillna(default)
    for f in TXT_FIELDS:
        out[f'{f}_txt']=_txt(df,cmap,f,'')
    out['flag_txt']=_txt(df,cmap,'flag','')
    out['section_type']=section_from_flag(out['flag_txt'])
    out['flm']=pd.to_numeric(out['flm'],errors='coerce').fillna(1).replace(0,1).clip(lower=1)
    # demand
    out['d60_per30']=out['d60']/2.0; out['ttm_per30']=out['ttm']/12.0; out['lw_monthly']=out['lw']*4.29
    out['velocity_blend']=0.35*out['l30']+0.25*out['d30']+0.20*out['d60_per30']+0.15*out['lw_monthly']+0.05*out['ttm_per30']
    out['demand_basis']=pd.Series(np.maximum.reduce([out['d60'].values,out['proj_demand'].values,(out['l30']*2).values,(out['d30']*2).values,(out['ttm']/6).values,(out['lw']*8.58).values]),index=df.index).fillna(0)
    out['demand_recent_ratio']=safe_div((out['l30']+out['d30'])/2.0,out['ttm_per30'])
    out['demand_d60_ratio']=safe_div((out['l30']+out['d30'])/2.0,out['d60_per30'])
    windows=pd.concat([out['l30'],out['d30'],out['d60_per30'],out['ttm_per30'],out['lw_monthly']],axis=1)
    out['demand_stability']=safe_div(windows.mean(axis=1),windows.mean(axis=1)+windows.std(axis=1).fillna(0))
    out['need_gap']=(out['demand_basis']-out['supply']).clip(lower=0)
    out['need_units']=safe_div(out['need_gap'],out['flm'])
    out['proj_demand_units']=safe_div(out['proj_demand'],out['flm'])
    out['proj_demand_gap_units']=safe_div((out['proj_demand']-out['supply']).clip(lower=0),out['flm'])
    out['alloc_rec_units']=safe_div(out['alloc_rec'],out['flm'])
    out['alloc_rec_plus_1flm_cap']=out['alloc_rec']+out['flm']
    out['left_dc_clean']=pd.to_numeric(out['left_dc'],errors='coerce')
    out['dc_pool_est']=np.where(out['left_dc_clean'].notna() & (out['left_dc_clean']>=0),out['left_dc_clean'],out['dc_avail']).astype(float)
    out['dc_avail_units']=pd.to_numeric(out['dc_avail'],errors='coerce').fillna(0).clip(lower=0)
    out['dc_avail_bucket']=dc_avail_bucket_units(out['dc_avail_units'])
    out['supply_to_demand']=safe_div(out['supply'],out['demand_basis'])
    out['qoh_to_demand']=safe_div(out['qoh'],out['demand_basis'])
    out['supply_after_rec_to_demand']=safe_div(out['supply']+out['alloc_rec'],out['demand_basis'])
    out['stale_demand']=((out['ttm_per30']>0)&(out['l30']<out['ttm_per30']*0.35)&(out['d30']<=0)).astype(float)
    out['recent_spike']=((out['l30']>out['d60_per30']*1.5)|(out['lw_monthly']>out['l30']*1.5)).astype(float)
    # keys
    cls=out['class_id_txt'].replace('','__missing_class__')+'|'+out['class_name_txt'].replace('','__missing_class_name__')
    line=out['line_id_txt'].replace('','__missing_line__')+'|'+out['line_name_txt'].replace('','__missing_line_name__')
    item=out['item_txt'].replace('','__missing_item__')
    site=out['site_txt'].replace('','__missing_site__')
    out['class_key']=cls; out['line_key']=line; out['item_key']=item; out['site_key']=site
    out['class_line_key']=cls+'|'+line
    out['class_line_dc_bucket_key']=out['class_line_key']+'|'+out['dc_avail_bucket']
    out['item_class_line_dc_bucket_key']=item+'|'+out['class_line_dc_bucket_key']
    out['site_item_key']=site+'|'+item
    # competition/ranks
    def grp_sum(col,key): return out[col].groupby(key).transform('sum')
    def grp_max(col,key): return out[col].groupby(key).transform('max')
    clb=out['class_line_dc_bucket_key']; cl=out['class_line_key']; itemkey=out['item_key']
    out['class_line_bucket_total_need']=grp_sum('need_units',clb)
    out['class_line_bucket_total_rec']=grp_sum('alloc_rec_units',clb)
    out['class_line_bucket_max_dc']=grp_max('dc_pool_est',clb)
    out['class_line_bucket_need_share']=safe_div(out['need_units'],out['class_line_bucket_total_need'])
    out['class_line_bucket_pressure']=safe_div(out['class_line_bucket_total_need'],safe_div(out['class_line_bucket_max_dc'],out['flm']))
    out['class_line_bucket_need_rank_pct']=out['need_units'].groupby(clb).rank(method='average',ascending=False,pct=True).fillna(1)
    out['class_line_need_rank_pct']=out['need_units'].groupby(cl).rank(method='average',ascending=False,pct=True).fillna(1)
    out['class_line_velocity_rank_pct']=out['velocity_blend'].groupby(cl).rank(method='average',ascending=False,pct=True).fillna(1)
    out['item_total_need']=grp_sum('need_units',itemkey)
    out['item_need_share']=safe_div(out['need_units'],out['item_total_need'])
    out['item_need_rank_pct']=out['need_units'].groupby(itemkey).rank(method='average',ascending=False,pct=True).fillna(1)
    top1=out['need_units'].groupby(itemkey).transform('max')
    out['item_top_store_need_share']=safe_div(top1,out['item_total_need'])
    out['item_store_count']=out['need_units'].groupby(itemkey).transform('size').astype(float)
    out['item_demand_concentration']=out['item_top_store_need_share'].clip(0,1)
    out['item_broad_flag']=((out['item_store_count']>=10)&(out['item_demand_concentration']<0.35)).astype(float)
    out['item_concentrated_flag']=(out['item_demand_concentration']>=0.55).astype(float)
    sitekey=out['site_key']
    out['site_total_need']=grp_sum('need_units',sitekey)
    out['site_need_share']=safe_div(out['need_units'],out['site_total_need'])
    out['site_need_rank_pct']=out['need_units'].groupby(sitekey).rank(method='average',ascending=False,pct=True).fillna(1)
    out['one_flm_score']=(0.35*(out['need_units']>=0.75).astype(float)+0.25*(out['alloc_rec_units']>=0.75).astype(float)+0.20*(out['proj_demand_gap_units']>=0.75).astype(float)+0.20*(out['supply_to_demand']<0.85).astype(float))
    out['blank_score']=(0.45*(out['need_units']<0.45).astype(float)+0.35*(out['alloc_rec_units']<=0).astype(float)+0.20*(out['supply_to_demand']>=1.0).astype(float))
    out['multi_flm_score']=(out['need_units']>=1.75).astype(float)*0.5 + (out['alloc_rec_units']>=1.75).astype(float)*0.5
    # hashes categorical into numeric features
    for name,buckets in [('class_hash',257),('line_hash',257),('class_line_hash',521),('site_hash',1009),('item_hash',2003),('dc_bucket_hash',17),('region_hash',97),('zone_hash',97)]:
        if name=='class_hash': src=out['class_key']
        elif name=='line_hash': src=out['line_key']
        elif name=='class_line_hash': src=out['class_line_key']
        elif name=='site_hash': src=out['site_key']
        elif name=='item_hash': src=out['item_key']
        elif name=='dc_bucket_hash': src=out['dc_avail_bucket']
        elif name=='region_hash': src=out['region_txt']
        else: src=out['zone_txt']
        out[name]=src.map(lambda x: stable_hash(x,buckets)).astype(float)
    return out

FEATURE_COLUMNS = [
 'mil','flm','dc_flm','l30','d30','d60','lw','ttm','qoh','supply','dc_avail','proj_demand','alloc_rec','left_dc_clean','final_supply','cost','retail','gm_pct',
 'd60_per30','ttm_per30','lw_monthly','velocity_blend','demand_basis','demand_recent_ratio','demand_d60_ratio','demand_stability','need_gap','need_units','proj_demand_units','proj_demand_gap_units','alloc_rec_units','dc_pool_est','dc_avail_units','supply_to_demand','qoh_to_demand','supply_after_rec_to_demand','stale_demand','recent_spike',
 'class_line_bucket_total_need','class_line_bucket_total_rec','class_line_bucket_max_dc','class_line_bucket_need_share','class_line_bucket_pressure','class_line_bucket_need_rank_pct','class_line_need_rank_pct','class_line_velocity_rank_pct','item_total_need','item_need_share','item_need_rank_pct','item_top_store_need_share','item_store_count','item_demand_concentration','item_broad_flag','item_concentrated_flag','site_total_need','site_need_share','site_need_rank_pct','one_flm_score','blank_score','multi_flm_score',
 'class_hash','line_hash','class_line_hash','site_hash','item_hash','dc_bucket_hash','region_hash','zone_hash'
]

def make_matrix(base: pd.DataFrame, feature_columns=None, stats=None):
    cols=feature_columns or FEATURE_COLUMNS
    X=base.reindex(columns=cols).replace([np.inf,-np.inf],np.nan).fillna(0).astype(float).to_numpy(np.float32)
    if stats is None:
        med=np.nanmedian(X,axis=0); med=np.where(np.isfinite(med),med,0)
        scale=np.nanpercentile(np.abs(X-med),75,axis=0); scale=np.where(scale>1e-6,scale,1.0)
        stats={'median':med.astype(float).tolist(),'scale':scale.astype(float).tolist(),'feature_columns':cols}
    med=np.asarray(stats['median'],dtype=np.float32); scale=np.asarray(stats['scale'],dtype=np.float32)
    X=(X-med)/scale
    return np.nan_to_num(X, nan=0.0, posinf=0.0, neginf=0.0).astype(np.float32), stats

def extract_targets(base: pd.DataFrame) -> pd.DataFrame:
    y=pd.DataFrame(index=base.index)
    flm=base['flm'].replace(0,1)
    final=pd.to_numeric(base['final_alloc'],errors='coerce').fillna(0).clip(lower=0)
    units=np.floor(final/flm).astype(int)
    y['target_units']=units
    y['target_allocated']=(units>0).astype(int)
    y['target_overstock']=((base['supply']+final)>(base['demand_basis']+base['flm'])).astype(int)
    return y
