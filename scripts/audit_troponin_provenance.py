from pathlib import Path
import pandas as pd
root=Path.home()/'vault/Sabzevari'
p=root/'data/processed/main'
out=root/'results/main/troponin_time_audit'
c=pd.read_parquet(p/'cohort_final.parquet',columns=['stay_id','subject_id','t_arr','T0','T1','T3','cc_chest_pain','early_troponin','split'])
l=pd.read_parquet(p/'labs_long.parquet',columns=['subject_id','itemid','charttime','storetime','valuenum'])
l=l[l.itemid==51003].copy(); l.storetime=pd.to_datetime(l.storetime); l.charttime=pd.to_datetime(l.charttime)
for h in ['t_arr','T0','T1','T3']: c[h]=pd.to_datetime(c[h])
l['value_key']=l.valuenum.round(5)
source=l[['subject_id','storetime','value_key']].dropna().drop_duplicates()
rows=[]
for h in ['T0','T1','T3']:
 e=pd.read_parquet(p/f'events_{h}.parquet',columns=['stay_id','item','value','available_time','source','is_hist'])
 e=e[(e.item=='troponin_t')&(e.source=='lab')].merge(c[['stay_id','subject_id',h,'split']],on='stay_id',how='inner')
 e['available_time']=pd.to_datetime(e.available_time); e['value_key']=e.value.round(5)
 j=e.merge(source,left_on=['subject_id','available_time','value_key'],right_on=['subject_id','storetime','value_key'],how='left',indicator=True)
 for scope,sub in [('all',j),('val',j[j['split']=='val'])]:
  rows.append({'scope':scope,'horizon':h,'model_cohort_rows':len(sub),'matched_processed_storetime_value':int((sub['_merge']=='both').sum()),'no_matching_storetime_value':int((sub['_merge']!='both').sum()),'recorded_after_horizon':int((sub.available_time>sub[h]).sum())})
pd.DataFrame(rows).to_csv(out/'feature_provenance_checks.csv',index=False)
print('PROVENANCE'); print(pd.DataFrame(rows).to_string(index=False))
m=c[['stay_id','subject_id','t_arr','T0','T1','T3']].merge(l[['subject_id','charttime','storetime']],on='subject_id',how='inner')
m=m[(m.charttime>=m.t_arr)&(m.charttime<=m.t_arr+pd.Timedelta(hours=3))]
sub=c[(c['split']=='val') & (~c.cc_chest_pain.fillna(False).astype(bool)) & c.early_troponin.fillna(False).astype(bool)]
ids=set(sub.stay_id); mr=m[m.stay_id.isin(ids)]
for h in ['T0','T1','T3']:
 chart=set(mr.loc[mr.charttime<=mr[h],'stay_id']); stored=set(mr.loc[mr.storetime<=mr[h],'stay_id'])
 print('VAL_SELECTED_ONLY',h,'total',len(ids),'sample_by_horizon',len(chart),'sample_after_horizon',len(ids-chart),'result_recorded_by_horizon',len(stored),'no_result_recorded_by_horizon',len(ids-stored))
