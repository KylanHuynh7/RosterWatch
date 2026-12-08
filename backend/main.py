import json
import os
from functools import lru_cache
from fastapi import FastAPI, HTTPException, Query
from fastapi.middleware.cors import CORSMiddleware
from . import analytics as a

app = FastAPI(title='RosterWatch API')
allowed_origins = [
    "http://localhost:3000",
    "http://127.0.0.1:3000",
]

allowed_origins.extend(
    origin.strip()
    for origin in os.getenv("CORS_ORIGINS", "").split(",")
    if origin.strip()
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=allowed_origins,
    allow_methods=["GET"],
    allow_headers=["*"],
)

def records(df):
    return json.loads(df.to_json(orient='records'))

@lru_cache(maxsize=8)
def read_usage(path):
    return a.load_data(str(path))

def usage():
    source = next((p for p in a.DATA_PATHS if p.is_file()), None)
    if source is None:
        raise HTTPException(503, 'Weekly usage dataset not found')
    return read_usage(source)

@app.get('/api/health')
def health():
    return {'status':'ok'}

@app.get('/api/seasons')
def seasons():
    return sorted(usage()['season'].unique().tolist(), reverse=True)

@app.get('/api/model1')
def model1(season: int = Query(2025, ge=2022, le=2025), start_week: int = Query(1, ge=1, le=18), end_week: int = Query(18, ge=1, le=18), position: str = 'All Positions'):
    if start_week > end_week or position not in ['All Positions', *a.POSITIONS]:
        raise HTTPException(422, 'Invalid week range or position')
    data = usage(); weekly, _ = a.calculate_volatility(data.loc[data.season.eq(season)])
    weekly = weekly.loc[weekly.week.between(start_week,end_week)].copy()
    if weekly.empty:
        return {'weekly': [], 'summary': [], 'overview': {'records':0,'players':0,'snaps':0,'targets':0}}
    summary = a.summarize_model1_window(weekly)
    if position != 'All Positions':
        weekly = weekly.loc[weekly.position.eq(position)]
        summary = summary.loc[summary.position.eq(position)]
    return {'weekly':records(weekly), 'summary':records(summary), 'overview':{'records':len(weekly),'players':int(weekly.gsis_id.nunique()),'snaps':float(weekly.offense_snaps.sum()),'targets':float(weekly.targets.sum())}}

@app.get('/api/model2')
def model2(season: int = Query(2025, ge=2022, le=2025), week: int = Query(18, ge=1, le=18), position: str = 'All Positions'):
    if position not in ['All Positions', *a.POSITIONS]:
        raise HTTPException(422, 'Invalid position')
    ownership_source = next((p for p in a.OWNERSHIP_PATHS if p.is_file()), None)
    if ownership_source is None:
        raise HTTPException(503, 'ESPN ownership CSV not found')
    ownership = a.load_ownership(str(ownership_source))
    own = ownership.loc[ownership.ownership_season.eq(season), ['gsis_id','percentOwned']].copy()
    own['gsis_id'] = own.gsis_id.astype('string').str.strip()
    eligible = set(own.gsis_id.dropna())
    best = -1; chosen = None; diagnostics = []
    for path in a.DATA_PATHS:
        if not path.is_file(): continue
        try:
            data = read_usage(path)
            scoped = data.loc[data.season.eq(season) & data.week.le(week)]
            last = scoped.sort_values('week').groupby('gsis_id').tail(1)
            matches = len(set(last.loc[last.week.ge(week-1),'gsis_id'].astype('string').str.strip()) & eligible)
            diagnostics.append({'source':str(path.relative_to(a.ROOT)), 'matches':matches})
            if matches > best: best = matches; chosen = path
        except Exception as exc:
            diagnostics.append({'source':str(path.relative_to(a.ROOT)), 'error':str(exc)})
    if chosen is None: raise HTTPException(503,'No readable weekly usage dataset')
    data = read_usage(chosen).copy(); data['gsis_id'] = data.gsis_id.astype('string').str.strip()
    result = a.calculate_waiver_model(data.loc[data.gsis_id.isin(eligible)],season,week,())
    result['gsis_id'] = result.gsis_id.astype('string').str.strip()
    result = result.merge(own,on='gsis_id',how='inner',validate='many_to_one')
    result = result.loc[result.percentOwned.between(0,a.MAX_PERCENT_OWNED)]
    if position != 'All Positions': result = result.loc[result.position.eq(position)]
    return {'players':records(result), 'source':str(chosen.relative_to(a.ROOT)), 'diagnostics':diagnostics, 'ownership_snapshot':True}
