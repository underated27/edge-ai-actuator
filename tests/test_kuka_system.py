"""Diagnosis abstention and strictly causal forecast regression checks."""
from datetime import datetime,timedelta
import numpy as np
import pytest

from research.kuka.diagnosis import DiagnosticHead,STATES,calibration_quantile,evaluate_diagnosis
from research.kuka.forecast import (ConditionForecaster,history_features,make_examples,
                                    partition_examples,baseline_predictions)


class IdentityReference:
    def transform(self,values,context):
        return values


class SimpleForest:
    classes_=np.array([0,1])
    def predict_proba(self,values):
        p=np.clip(values[:,0],0,1)
        return np.column_stack([1-p,p])


def diagnostic_fixture():
    x=np.ones((40,6,57))*.01
    x[20:,:,0]=.99
    labels=np.repeat([0,1],20)
    head=DiagnosticHead(IdentityReference(),SimpleForest()).calibrate(x,labels)
    return head,x,labels


def test_supported_diagnoses_unknown_and_sensor_unavailable_are_distinct():
    head,x,_=diagnostic_fixture()
    query=x[[0,20,0,0]].copy(); query[2,:,0]=.5
    q=np.ones((4,6,3)); q[3,:,1]=0
    result=head.predict(query,q)
    assert result[0]['state']==STATES[0] and result[1]['state']==STATES[1]
    assert result[2]['status']=='UNKNOWN_INPUT_STATE' and result[2]['state'] is None
    assert result[3]['status']=='SENSOR_INPUT_UNAVAILABLE'
    assert all(row['root_cause_diagnosis'] is None and row['rul'] is None for row in result)


def test_small_class_calibration_is_ambiguous_instead_of_inventing_confidence():
    assert calibration_quantile([.01],.1)==1
    head=DiagnosticHead(IdentityReference(),SimpleForest()).calibrate(np.ones((2,6,57))*.5,np.array([0,1]))
    result=head.predict(np.ones((1,6,57))*.5,np.ones((1,6,3)))[0]
    assert result['status']=='AMBIGUOUS_SUPPORTED_STATES' and len(result['candidate_states'])==2
    with pytest.raises(ValueError,match='both supported'):
        head.calibrate(np.ones((3,6,57)),np.zeros(3))


def test_diagnostic_metrics_include_abstention_denominators():
    head,x,labels=diagnostic_fixture()
    x[0,:,0]=.5
    predictions=head.predict(x,np.ones((40,6,3)))
    metrics=evaluate_diagnosis(predictions,labels)
    assert metrics['accuracy_on_singletons']==1
    assert metrics['supported_state_coverage']==39/40
    assert metrics['overall_correct_fraction_including_abstentions']==39/40
    assert metrics['status_counts']['UNKNOWN_INPUT_STATE']==1


def records(count=240,spacing=75):
    start=datetime(2022,10,13)
    return [{'record_id':str(i),'timestamp':(start+timedelta(minutes=i*spacing)).isoformat()} for i in range(count)]


def protocol():
    return {'history_records':5,'forecast_horizon_minutes':150,'target_tolerance_minutes':20,'maximum_gap_minutes':180}


def test_forecast_features_use_past_time_units_and_all_sensor_evidence():
    features=history_features([1,2,3,4,5],[0,75,150,225,300],[6,7,8])
    np.testing.assert_allclose(features,[5,3,2,np.std([1,2,3,4,5]),.5,6,7,8])
    with pytest.raises(ValueError,match='chronological'):
        history_features([1,2,3,4,5],[0,75,75,225,300],[6,7,8])


def test_target_changes_cannot_change_forecast_inputs():
    rows=records(40); index=np.linspace(0,2,40); sensors=np.ones((40,3))
    before=make_examples(rows,index,sensors,protocol())
    index[-1]=100
    after=make_examples(rows,index,sensors,protocol())
    for a,b in zip(before,after):
        if a['origin']<39:
            np.testing.assert_array_equal(a['inputs'],b['inputs'])
    assert before[-1]['target']==39 and before[-1]['truth']!=after[-1]['truth']
    assert all(e['target']==e['origin']+2 for e in before)


def test_daily_sparse_references_and_missing_measurements_do_not_bridge_history():
    rows=records(20,1440)
    assert make_examples(rows,np.ones(20),np.ones((20,3)),protocol())==[]
    rows=records(20)
    index=np.ones(20); index[10]=np.nan
    examples=make_examples(rows,index,np.ones((20,3)),protocol())
    assert all(10 not in e['history']+[e['target']] for e in examples)
    bad=protocol(); bad['target_tolerance_minutes']=200
    with pytest.raises(ValueError,match='strictly future'):
        make_examples(rows,index,np.ones((20,3)),bad)


def test_forecast_windows_are_purged_at_every_calendar_boundary():
    rows=records(); examples=make_examples(rows,np.linspace(0,1,len(rows)),np.ones((len(rows),3)),protocol())
    fold={'train_end':'2022-10-18T23:59:59','calibration_end':'2022-10-21T23:59:59','test_end':'2022-10-25T23:59:59'}
    split=partition_examples(examples,rows,fold)
    assert all(split.values())
    assert max(rows[e['target']]['timestamp'] for e in split['train'])<=fold['train_end']
    assert min(rows[e['history'][0]]['timestamp'] for e in split['calibration'])>fold['train_end']
    assert min(rows[e['history'][0]]['timestamp'] for e in split['test'])>fold['calibration_end']


def test_forecast_scaling_and_fit_do_not_see_future_examples():
    rng=np.random.default_rng(42); x=rng.normal(size=(60,8)); y=x[:,0]*.8+x[:,2]*.1+3
    first=ConditionForecaster().fit(x[:40],y[:40])
    x[40:]*=1000; y[40:]+=1000
    second=ConditionForecaster().fit(x[:40],y[:40])
    np.testing.assert_array_equal(first.model[0].mean_,second.model[0].mean_)
    np.testing.assert_array_equal(first.model[1].coef_,second.model[1].coef_)
    result=baseline_predictions(first,x[:3])
    assert set(result)=={'persistence','past_linear_trend','train_mean','ridge'}
    with pytest.raises(ValueError,match='finite'):
        first.predict(np.full((1,8),np.nan))


def test_diagnosis_and_forecast_cpp_export_match_python_with_missing_inputs():
    from sklearn.ensemble import RandomForestClassifier
    from research.kuka.experiment import SensorReference
    from research.kuka.system_export import render_header,verify_header
    rng=np.random.default_rng(9)
    values=rng.normal(12,.3,size=(40,6,57)).astype(np.float32).astype(float)
    values[20:,:,:52]+=2
    context=values[:,:,[53,56]]
    ref=SensorReference().fit(values[:20],context[:20])
    forest=RandomForestClassifier(n_estimators=3,max_depth=3,random_state=42).fit(
        ref.transform(values,context).reshape(-1,57),np.repeat(np.repeat([0,1],20),6))
    head=DiagnosticHead(ref,forest).calibrate(values,np.repeat([0,1],20))
    inputs=rng.normal(size=(40,8))
    forecaster=ConditionForecaster().fit(inputs,np.clip(inputs[:,0]+3,0,50))
    bundle={'diagnosis':head,'indicator_reference':ref,'forecasters':{'later_post_crash':forecaster}}
    quality=np.ones((40,6,3)); values[2,:,42:52]=np.nan; quality[2,:,1]=0
    quality[3,:,1]=.5  # complete-input heads require binary valid flags, not soft reliability weights
    report=verify_header(render_header(bundle),bundle,values,quality,inputs)
    assert report['diagnostic_status_mismatches']==0 and report['history_feature_cases']==2
    assert report['max_forecast_error']<1e-10


def test_extended_dashboard_keeps_original_title_and_separates_forecast_truth(tmp_path,monkeypatch):
    import json
    from pathlib import Path
    from streamlit.testing.v1 import AppTest
    metric={'records':2,'healthy_records':1,'event_records':1,'coverage':1.,'macro_f1':.5,
            'balanced_accuracy':.5,'event_recall':1.,'event_precision':.5,'false_alarm_fraction':1.}
    comparison={'vibration':metric,'conditioned_reliable_fusion':metric}
    (tmp_path/'results.json').write_text(json.dumps({'results':{'100':{'slices':{'test_all_rates':comparison},'corruptions':{'missing_temperature':comparison}}}}))
    root=tmp_path/'diagnosis_forecast';root.mkdir()
    rows=records(5)
    history=[{'record_id':row['record_id'],'timestamp':row['timestamp'],'condition_index':float(i)} for i,row in enumerate(rows)]
    forecast={'origin_record':'4','origin_timestamp':rows[-1]['timestamp'],'target_timestamp':'2022-10-13T07:30:00',
              'history_records':[r['record_id'] for r in rows],'predictions':{'ridge':6.,'persistence':4.},'observed_future_index':7.}
    summary={'diagnosis':{'records':2,'singleton_correct_records':1,'status_counts':{'UNKNOWN_INPUT_STATE':1}},
             'forecast_folds':{'period':{'metrics':{'test':{'ridge':{'mae_condition_index_units':1.,'rmse_condition_index_units':1.,'examples':1}}}}},
             'latest_archived_forecast':{'status':'INSUFFICIENT_USABLE_RECENT_HISTORY'}}
    (root/'results.json').write_text(json.dumps(summary))
    (root/'condition_history.json').write_text(json.dumps(history))
    (root/'forecast_predictions.json').write_text(json.dumps({'period':{'test':[forecast]}}))
    (root/'diagnosis_predictions.json').write_text(json.dumps([{'record_id':'4','partition':'event_test','state':None,
                                                              'status':'UNKNOWN_INPUT_STATE','uncalibrated_class_scores':{STATES[0]:.5,STATES[1]:.5}}]))
    monkeypatch.setenv('KUKA_RESEARCH_ARTIFACTS',str(tmp_path))
    app=AppTest.from_file(str(Path('research/kuka/dashboard.py').resolve()),default_timeout=20).run()
    assert not app.exception
    assert app.title[0].value=='Edge AI Based Robotic Actuator Fault Diagnosis and Degradation Prediction'
    assert {tab.label for tab in app.tabs}=={'Supported-state diagnosis','Degradation proxy forecast'}
    assert any('future measurement below is shown solely' in item.value for item in app.caption)
    assert any('insufficient contiguous history' in item.value for item in app.info)
