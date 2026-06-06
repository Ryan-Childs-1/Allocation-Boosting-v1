from __future__ import annotations
import re
from typing import Dict, Iterable, List, Optional
import pandas as pd


def normalize_header(x) -> str:
    text = '' if x is None else str(x)
    text = text.replace('\n',' ').replace('\r',' ').strip().lower()
    text = re.sub(r'[^a-z0-9]+','_', text)
    return re.sub(r'_+','_', text).strip('_')


def excel_col_to_idx(col: str) -> int:
    n=0
    for ch in col.upper().strip():
        if 'A' <= ch <= 'Z':
            n = n*26 + ord(ch)-ord('A')+1
    return n-1


def unique_columns(cols: Iterable) -> List[str]:
    out=[]; seen={}
    for c in cols:
        base = str(c).strip() if str(c).strip() else 'blank'
        if base not in seen:
            seen[base]=0; out.append(base)
        else:
            seen[base]+=1; out.append(f'{base}__{seen[base]+1}')
    return out


def detect_header_row(raw: pd.DataFrame, max_scan: int = 50) -> int:
    expected = {'item','site','flag','final_alloc','alloc_rec','left_dc','flm','d60','ttm','proj_demand','dc_avail'}
    best_i=0; best=-1.0
    for i in range(min(max_scan, len(raw))):
        vals=[normalize_header(v) for v in raw.iloc[i].tolist()]
        score=0.0
        for e in expected:
            if e in vals or any(e in v for v in vals): score+=1
        score += min(sum(bool(v) for v in vals), 25)/100.0
        if score>best:
            best=score; best_i=i
    return best_i

SYNONYMS: Dict[str, List[str]] = {
 'department_id':['department_id','dept_id','department'],
 'department_name':['department_name','dept_name'],
 'class_id':['class_id','class'], 'class_name':['class_name','class_desc','class_description'],
 'line_id':['line_id','line'], 'line_name':['line_name','line_desc','line_description'],
 'item':['item','sku','sku_id','product_id'], 'description':['description','desc','pcode_description'],
 'site':['site','store','store_id'], 'site_name':['site_name','store_name'],
 'region':['region'], 'zone':['zone'], 'store_size':['store_size','store_size_band','size'], 'rank':['rank'],
 'flag':['flag','alloc_flag','allocation_flag'],
 'mil':['mil','minimum_inventory_level','min_inventory_level'], 'flm':['flm','case_pack','pack','pack_size'], 'dc_flm':['dc_flm','dc_pack'],
 'l30':['l30','last_30','sales_l30'], 'd30':['d30','demand_30','demand30'], 'd60':['d60','demand_60','demand60'], 'lw':['lw','last_week','last_wk'], 'ttm':['ttm','trailing_twelve_months'],
 'qoh':['qoh','quantity_on_hand','qty_on_hand'], 'supply':['supply','supply_on_hand','soh'],
 'dc_avail':['dc_avail','dc_available','dc_avail_units','dc_avail_qty','dc_availabile','dc_availabl'],
 'proj_demand':['proj_demand','projected_demand','proj_dmd'], 'alloc_rec':['alloc_rec','allocation_rec','alloc_recommendation'],
 'final_alloc':['final_alloc','final_allocate','final_allocation'], 'left_dc':['left_dc','left_in_dc'], 'final_supply':['final_supply','final_supp'],
 'cost':['cost'], 'retail':['retail','atg_retail'], 'gm_pct':['gm_pct','gm','gross_margin_pct']
}
LETTER_FALLBACKS = {
 'item':'O','site':'X','l30':'AK','d30':'AL','d60':'AM','lw':'AN','ttm':'AO','qoh':'AP','supply':'AQ','dc_avail':'AX',
 'flm':'BK','proj_demand':'BM','alloc_rec':'BN','flag':'BR','final_alloc':'BS','left_dc':'BT','final_supply':'BU'
}


def build_column_map(df: pd.DataFrame) -> Dict[str, Optional[str]]:
    norm_to_cols={}
    for c in df.columns:
        norm_to_cols.setdefault(normalize_header(c), []).append(c)
    cmap={}
    for field, names in SYNONYMS.items():
        found=None
        for name in names:
            n=normalize_header(name)
            if n in norm_to_cols:
                found=norm_to_cols[n][0]; break
        if found is None:
            for norm, cols in norm_to_cols.items():
                if any(normalize_header(name)==norm or normalize_header(name) in norm for name in names):
                    found=cols[0]; break
        if found is None and field in LETTER_FALLBACKS:
            idx=excel_col_to_idx(LETTER_FALLBACKS[field])
            if 0 <= idx < len(df.columns): found=df.columns[idx]
        cmap[field]=found
    return cmap
