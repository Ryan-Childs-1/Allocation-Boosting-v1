from __future__ import annotations
from pathlib import Path
import pandas as pd
from schema import detect_header_row, unique_columns


def _clean(raw: pd.DataFrame) -> pd.DataFrame:
    h = detect_header_row(raw)
    headers = unique_columns(raw.iloc[h].fillna('').astype(str).tolist())
    df = raw.iloc[h+1:].copy().reset_index(drop=True)
    df.columns = headers[:len(df.columns)]
    df = df.dropna(how='all').reset_index(drop=True)
    df['__row_order'] = range(len(df))
    df['__excel_row'] = h + 2 + df['__row_order']
    return df


def read_allocation_file(path: str|Path, sheet_name: str = '3.3 Working Table') -> pd.DataFrame:
    path=Path(path); suf=path.suffix.lower()
    if suf=='.csv':
        raw=pd.read_csv(path, header=None, dtype=object, encoding_errors='replace', low_memory=False)
        return _clean(raw)
    if suf=='.xlsx':
        try: raw=pd.read_excel(path, sheet_name=sheet_name, header=None, dtype=object, engine='openpyxl')
        except Exception: raw=pd.read_excel(path, sheet_name=0, header=None, dtype=object, engine='openpyxl')
        return _clean(raw)
    if suf=='.xlsb':
        from pyxlsb import open_workbook
        rows=[]; max_col=0; blank=0; seen=False
        with open_workbook(str(path)) as wb:
            sname = sheet_name if sheet_name in wb.sheets else wb.sheets[0]
            with wb.get_sheet(sname) as sh:
                for row in sh.rows():
                    vals={}; non=False
                    for cell in row:
                        c=int(getattr(cell,'c',0)); vals[c]=cell.v; max_col=max(max_col,c)
                        if cell.v is not None and str(cell.v).strip()!='': non=True
                    if non: seen=True; blank=0
                    elif seen: blank+=1
                    rows.append([vals.get(i,None) for i in range(max_col+1)])
                    if seen and blank>=2000: break
        while rows and not any(v is not None and str(v).strip()!='' for v in rows[-1]): rows.pop()
        return _clean(pd.DataFrame(rows))
    raise ValueError(f'Unsupported file type: {path.suffix}')


def read_training_folder(folder: str|Path, recursive: bool=False, sheet_name: str='3.3 Working Table') -> pd.DataFrame:
    folder=Path(folder)
    pats=['*.csv','*.xlsx','*.xlsb']
    files=[]
    for p in pats: files.extend(folder.rglob(p) if recursive else folder.glob(p))
    files=[f for f in files if not f.name.startswith('~$')]
    if not files: raise FileNotFoundError(f'No .csv/.xlsx/.xlsb files found in {folder}')
    frames=[]; errors=[]
    for f in sorted(files):
        try:
            df=read_allocation_file(f, sheet_name=sheet_name)
            df['__source_file']=f.name
            frames.append(df)
        except Exception as exc:
            errors.append({'file':str(f),'error':repr(exc)})
    if not frames:
        raise RuntimeError(f'No training files could be read. Errors: {errors[:5]}')
    out=pd.concat(frames, ignore_index=True, sort=False)
    out.attrs['processing_errors']=errors
    return out


def dataframe_to_csv_bytes(df: pd.DataFrame) -> bytes:
    return df.to_csv(index=False).encode('utf-8-sig')
