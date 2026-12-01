"""Read-only results viewer for the isolated real-data pilot."""
import json
import os
from pathlib import Path

import pandas as pd
import streamlit as st

st.set_page_config(page_title='Edge AI actuator research',layout='wide')
st.title('Edge AI Based Robotic Actuator Fault Diagnosis and Degradation Prediction')
st.caption('Recorded KUKA event phases. This is not a live motor diagnosis or a remaining-life predictor.')
root=Path(os.environ.get('KUKA_RESEARCH_ARTIFACTS',str(Path(__file__).resolve().parent/'artifacts')))
if not (root/'results.json').exists():
    st.info('The research experiment has not finished. Run the documented pipeline first.')
    st.stop()
report=json.loads((root/'results.json').read_text())
rate=st.sidebar.selectbox('Resampled signal rate',list(report['results']),index=list(report['results']).index('100'))
view=st.sidebar.selectbox('Evaluation',list(report['results'][rate]['slices']))
selected=report['results'][rate]['slices'][view]
first=next(iter(selected.values()))
a,b,c=st.columns(3)
a.metric('Fingerprints',first['records']); b.metric('Healthy phase',first['healthy_records']); c.metric('Event phase',first['event_records'])
st.warning('Healthy and event records come from different periods of one robot. Matching acquisition rates removes one shortcut; temperature and temporal confounds remain.')
rows=[]
for name,metrics in selected.items():
    rows.append({'Method':name,'Macro F1':metrics.get('macro_f1'),'Balanced accuracy':metrics.get('balanced_accuracy'),
                 'Event recall':metrics.get('event_recall'),'Event precision':metrics.get('event_precision'),
                 'Healthy false alarms':metrics.get('false_alarm_fraction'),'Coverage':metrics['coverage']})
frame=pd.DataFrame(rows).set_index('Method')
st.dataframe(frame.style.format('{:.1%}',na_rep='Unavailable'),width='stretch')
st.bar_chart(frame[['Macro F1','Healthy false alarms']])
st.subheader('Sensor availability experiments')
condition=st.selectbox('Synthetic perturbation',list(report['results'][rate]['corruptions']))
corrupted=report['results'][rate]['corruptions'][condition]
st.caption('Perturbations affect extracted feature groups. They do not reproduce all raw-sensor or mechanical fault mechanisms.')
st.dataframe(pd.DataFrame([{'Method':name,'Coverage':item['coverage'],'Event recall on available inputs':item.get('event_recall'),
                            'Healthy false alarms':item.get('false_alarm_fraction')} for name,item in corrupted.items()]).set_index('Method').style.format('{:.1%}',na_rep='Unavailable'),width='stretch')
st.subheader('Interpretation')
st.write('All three sensor types remain in the proposed model. Reliability gating changes availability under sensor loss; with complete inputs it matches the same conditioned fusion weights. Review every comparison, including negative results.')
st.write('The ESP32 artifact replays recorded feature vectors. Physical acquisition, raw DSP and hardware energy/latency validation remain separate experiments.')
st.download_button('Download complete results',json.dumps(report,indent=2),file_name='kuka_research_results.json',mime='application/json')

st.header('Fault diagnosis and degradation prediction')
system_root=root/'diagnosis_forecast'
if not (system_root/'results.json').exists():
    st.info('The diagnosis and condition-forecast extension has not been generated yet.')
else:
    system=json.loads((system_root/'results.json').read_text())
    diagnosis_tab,forecast_tab=st.tabs(['Supported-state diagnosis','Degradation proxy forecast'])
    with diagnosis_tab:
        diagnoses=json.loads((system_root/'diagnosis_predictions.json').read_text())
        tests=[row for row in diagnoses if row['partition'].endswith('_test')]
        chosen=st.selectbox('Routine for state diagnosis',[row['record_id'] for row in tests],index=len(tests)-1)
        result=next(row for row in tests if row['record_id']==chosen)
        state_names={'HEALTHY_REFERENCE_PHASE':'Healthy reference state','POST_CRASH_PHASE':'Post-crash experimental state'}
        if result['state'] is not None:
            st.success(state_names[result['state']])
        else:
            st.warning('The model cannot identify one supported state reliably for this input.')
        st.write('Diagnosis status:',result['status'].replace('_',' ').lower())
        st.caption('These outputs refer to documented experimental states. Bearing wear, imbalance, misalignment and lubrication fault causes are not established by these labels.')
        st.dataframe(pd.DataFrame([{'Experimental state':state_names[name],'Uncalibrated model score':score}
                                   for name,score in result['uncalibrated_class_scores'].items()]),width='stretch')
        summary=system['diagnosis']
        st.write(f"Across {summary['records']} test routines, {summary['singleton_correct_records']} received a correct single-state output; {summary['status_counts']['UNKNOWN_INPUT_STATE']} were unknown. Review coverage together with errors.")
    with forecast_tab:
        folds=system['forecast_folds']
        fold=st.selectbox('Forecast evaluation period',list(folds),index=len(folds)-1)
        forecast_rows=json.loads((system_root/'forecast_predictions.json').read_text())[fold]['test']
        origin=st.selectbox('Forecast origin',[row['origin_record'] for row in forecast_rows],index=len(forecast_rows)-1)
        example=next(row for row in forecast_rows if row['origin_record']==origin)
        history=json.loads((system_root/'condition_history.json').read_text())
        lookup={row['record_id']:row for row in history}
        visible=[lookup[name] for name in example['history_records']]
        st.line_chart(pd.DataFrame({'Time':[pd.to_datetime(row['timestamp']) for row in visible],
                                   'Observed condition index':[row['condition_index'] for row in visible]}).set_index('Time'))
        st.caption('The chart contains only observations available at the forecast origin. The future measurement below is shown solely for recorded-data evaluation.')
        left,right=st.columns(2)
        left.metric('150-minute condition forecast',f"{example['predictions']['ridge']:.3f}")
        right.metric('Recorded future condition index',f"{example['observed_future_index']:.3f}")
        st.write('Forecast origin:',example['origin_timestamp'],'— recorded target:',example['target_timestamp'])
        st.dataframe(pd.DataFrame([{'Model':name,'Test MAE in condition-index units':item['mae_condition_index_units'],
                                   'Test RMSE':item['rmse_condition_index_units'],'Examples':item['examples']}
                                  for name,item in folds[fold]['metrics']['test'].items()]),width='stretch')
        st.warning('The condition index is a degradation proxy, not measured physical wear or remaining life. The learned forecast has not consistently beaten persistence.')
        if system['latest_archived_forecast']['status']=='INSUFFICIENT_USABLE_RECENT_HISTORY':
            st.info('The final archived routine has insufficient contiguous history for a new forecast. Recording gaps are not filled with guessed measurements.')
