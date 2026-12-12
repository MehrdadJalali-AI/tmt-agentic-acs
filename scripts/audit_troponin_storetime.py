from pathlib import Path
import pandas as pd

root=Path.home()/'vault/Sabzevari'
p=root/'data/processed/main'
out=root/'results/main/troponin_time_audit'
out.mkdir(parents=True,exist_ok=True)
cohort=pd.read_parquet(p/'cohort_final.parquet',columns=['stay_id','subject_id','t_arr','T0','T1','T3','cc_chest_pain','early_troponin','split'])
labs=pd.read_parquet(p/'labs_long.parquet',columns=['subject_id','itemid','charttime','storetime','valuenum'])
labs=labs[labs.itemid==51003].copy()
for c in ['charttime','storetime']:
 labs[c]=pd.to_datetime(labs[c])
for c in ['t_arr','T0','T1','T3']:
 cohort[c]=pd.to_datetime(cohort[c])
m=cohort[['stay_id','subject_id','t_arr','T0','T1','T3']].merge(labs,on='subject_id',how='inner')
m=m[(m.charttime>=m.t_arr)&(m.charttime<=m.t_arr+pd.Timedelta(hours=3))].copy()
rows=[]
for h in ['T0','T1','T3']:
 valid=m.valuenum.notna()
 chart=m.charttime<=m[h]
 stored=m.storetime.notna() & (m.storetime<=m[h])
 ever=m.storetime.notna()
 masks={'sample_taken_by_horizon':chart,'recorded_by_horizon':stored & chart,'taken_but_recorded_later':chart & ever & (m.storetime>m[h]),'taken_but_storetime_missing':chart & ~ever,'recorded_with_numeric_result_by_horizon':stored & chart & valid}
 ids={k:set(m.loc[v,'stay_id']) for k,v in masks.items()}
 for grp,label in [(cohort,'all'),(cohort[cohort['split']=='val'],'val'),(cohort[(~cohort.cc_chest_pain.fillna(False).astype(bool)) & cohort.early_troponin.fillna(False).astype(bool)],'selected_by_troponin_only')]:
  sid=set(grp.stay_id)
  row={'scope':label,'horizon':h,'stays':len(sid)}
  row.update({k:len(v & sid) for k,v in ids.items()})
  rows.append(row)
summary=pd.DataFrame(rows)
summary.to_csv(out/'troponin_storetime_by_horizon.csv',index=False)
print('COHORT_AUDIT')
print(summary.to_string(index=False))
print('RAW_TROPONIN_RECORDS',len(labs),'MISSING_STORETIME',int(labs.storetime.isna().sum()),'STORETIME_BEFORE_CHARTTIME',int((labs.storetime<labs.charttime).sum()))
checks=[]
for h in ['T0','T1','T3']:
 ev=pd.read_parquet(p/f'events_{h}.parquet',columns=['stay_id','item','available_time','source','is_hist'])
 ev=ev[(ev['item']=='troponin_t') & (ev['source']=='lab')].merge(cohort[['stay_id',h,'split']],on='stay_id',how='left')
 ev['available_time']=pd.to_datetime(ev['available_time'])
 for label,subset in [('all',ev),('val',ev[ev['split']=='val'])]:
  checks.append({'scope':label,'horizon':h,'troponin_event_rows':len(subset),'missing_available_time':int(subset.available_time.isna().sum()),'available_after_horizon':int((subset.available_time>subset[h]).sum()),'missing_horizon':int(subset[h].isna().sum())})
checks=pd.DataFrame(checks)
checks.to_csv(out/'troponin_feature_time_checks.csv',index=False)
print('FEATURE_TIME_CHECKS')
print(checks.to_string(index=False))
print('AUDIT_OUTPUT',out)
