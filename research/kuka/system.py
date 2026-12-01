"""Train/calibrate separate diagnosis and causal condition-forecast heads."""
import argparse
from collections import Counter
from datetime import datetime,timedelta
import hashlib
import json
from pathlib import Path

import joblib
import numpy as np

from research.kuka.diagnosis import DiagnosticHead,evaluate_diagnosis
from research.kuka.experiment import SensorReference,sensor_scores,fuse,record_scores
from research.kuka.features import ROOT
from research.kuka.forecast import (ConditionForecaster,FEATURES,make_examples,partition_examples,
                                    baseline_predictions,forecast_metrics,history_features)

PROTOCOL=Path(__file__).with_name('protocol_diagnosis_forecast.json')


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def condition_measurements(reference,values,quality):
    context=values[:,:,[53,56]]
    scores=sensor_scores(reference,values,context)
    index=record_scores(fuse(scores,quality))
    index=np.where((quality==1).all(axis=(1,2)),index,np.nan)
    return index,scores.mean(axis=1)


def run(artifacts,output=None):
    artifacts=Path(artifacts)
    output=Path(output or artifacts/'diagnosis_forecast')
    output.mkdir(parents=True,exist_ok=True)
    protocol=json.loads(PROTOCOL.read_text())
    lock=output/'protocol.lock.json'
    if lock.exists() and json.loads(lock.read_text())!=protocol:
        raise ValueError('protocol changed; use a new output directory')
    lock.write_text(json.dumps(protocol,indent=2)+'\n')
    manifest=json.loads((artifacts/'feature_manifest.json').read_text())
    if digest(artifacts/'features.npz')!=manifest['dataset_sha256']:
        raise ValueError('feature archive hash mismatch')
    prior=joblib.load(artifacts/'models.joblib')
    if prior['manifest']!=manifest:
        raise ValueError('frozen source model and feature manifest disagree')
    records=manifest['records']
    if not {row['phase'] for row in records}.issubset({0,4}):
        raise ValueError('new event phases need a separately specified diagnostic model and protocol')
    variant=manifest['rates'].index(protocol['signal_rate_hz'])
    with np.load(artifacts/'features.npz',allow_pickle=False) as data:
        values=data['values'][:,variant].astype(np.float32).astype(float)
        quality=data['quality'][:,variant]
    ids={row['record_id']:i for i,row in enumerate(records)}
    splits=prior['splits']
    calibration=[ids[name] for key in ['healthy_calibration','event_calibration'] for name in splits[key]]
    test=[ids[name] for key in ['healthy_test','event_test'] for name in splits[key]]
    labels=np.array([int(row['phase']!=0) for row in records])
    baseline=prior['models'][protocol['signal_rate_hz']]
    diagnosis=DiagnosticHead(baseline['raw_reference'],baseline['random_forest']).calibrate(
        values[calibration],labels[calibration],protocol['diagnostic_alpha'])
    predictions=diagnosis.predict(values,quality)
    partition_by_id={name:partition for partition,names in splits.items() for name in names}
    diagnosis_rows=[{**prediction,'record_id':row['record_id'],'timestamp':row['timestamp'],
                     'documented_phase':row['phase'],'partition':partition_by_id[row['record_id']]}
                    for row,prediction in zip(records,predictions)]
    diagnostic_metrics=evaluate_diagnosis([predictions[i] for i in test],labels[test])
    diagnostic_metrics['calibration_counts']=diagnosis.calibration_counts
    diagnostic_metrics['class_set_limits']=diagnosis.limits.tolist()
    reference_ids=[name for name in splits['healthy_train'] if records[ids[name]]['month']=='2022-10']
    reference_indices=[ids[name] for name in reference_ids]
    if not reference_indices or max(records[i]['timestamp'] for i in reference_indices)>protocol['folds'][0]['train_end']:
        raise ValueError('indicator reference would use future observations')
    reference=SensorReference().fit(values[reference_indices],values[reference_indices][:,:,[53,56]])
    index,sensors=condition_measurements(reference,values,quality)
    examples=make_examples(records,index,sensors,protocol)
    forecasts,fold_results,forecasters={}, {}, {}
    for fold in protocol['folds']:
        partitions=partition_examples(examples,records,fold)
        if len(partitions['train'])<protocol['minimum_training_examples'] or len(partitions['calibration'])<protocol['minimum_calibration_examples'] or not partitions['test']:
            raise ValueError(f"{fold['name']}: insufficient valid causal training/calibration/test examples")
        train=partitions['train']
        model=ConditionForecaster().fit(np.stack([e['inputs'] for e in train]),np.array([e['truth'] for e in train]),protocol['ridge_alpha'])
        forecasters[fold['name']]=model
        details,metrics={},{}
        for partition,items in partitions.items():
            inputs=np.stack([item['inputs'] for item in items])
            truth=np.array([item['truth'] for item in items])
            predicted=baseline_predictions(model,inputs)
            metrics[partition]={name:forecast_metrics(truth,point) for name,point in predicted.items()}
            details[partition]=[{'origin_record':records[e['origin']]['record_id'],
                                 'origin_timestamp':records[e['origin']]['timestamp'],
                                 'target_record':records[e['target']]['record_id'],
                                 'target_timestamp':records[e['target']]['timestamp'],
                                 'history_records':[records[i]['record_id'] for i in e['history']],
                                 'actual_horizon_minutes':e['actual_horizon_minutes'],'observed_future_index':e['truth'],
                                 'last_observed_index':float(e['inputs'][0]),'forecast_inputs':e['inputs'].tolist(),
                                 'predictions':{name:float(point[j]) for name,point in predicted.items()}}
                                for j,e in enumerate(items)]
        forecasts[fold['name']]=details
        fold_results[fold['name']]={'boundaries':fold,'counts':{key:len(items) for key,items in partitions.items()},'metrics':metrics,
                                    'training_last_target':max(records[e['target']]['timestamp'] for e in train),
                                    'test_first_history':min(records[e['history'][0]]['timestamp'] for e in partitions['test'])}
    latest=None
    try:
        minutes=np.array([(datetime.fromisoformat(row['timestamp'])-datetime(1970,1,1)).total_seconds()/60 for row in records[-5:]])
        inputs=history_features(index[-5:],minutes,sensors[-1],protocol['forecast_horizon_minutes'],protocol['maximum_gap_minutes'])
        point=float(forecasters[protocol['folds'][-1]['name']].predict(inputs[None,:])[0])
        latest={'origin_timestamp':records[-1]['timestamp'],
                'forecast_timestamp':(datetime.fromisoformat(records[-1]['timestamp'])+timedelta(minutes=protocol['forecast_horizon_minutes'])).isoformat(),
                'last_observed_index':float(index[-1]),'predicted_condition_index':point,'forecast_inputs':inputs.tolist(),
                'status':'POINT_FORECAST_OF_DERIVED_CONDITION_INDEX','future_observation':None,
                'physical_rul':None,'physical_rul_status':protocol['physical_rul_status']}
    except ValueError:
        latest={'status':'INSUFFICIENT_USABLE_RECENT_HISTORY','physical_rul':None,'physical_rul_status':protocol['physical_rul_status']}
    measurements=[{'record_id':row['record_id'],'timestamp':row['timestamp'],'condition_index':float(value),
                   'sensor_scores':dict(zip(['vibration','current','temperature'],sensor.tolist()))}
                  for row,value,sensor in zip(records,index,sensors)]
    bundle={'diagnosis':diagnosis,'indicator_reference':reference,'forecasters':forecasters,'protocol':protocol,
            'reference_record_ids':reference_ids,'source_model_sha256':digest(artifacts/'models.joblib'),
            'source_features_sha256':manifest['dataset_sha256']}
    joblib.dump(bundle,output/'system.joblib',compress=3)
    result={'project_title':protocol['project_title'],'protocol':protocol,'protocol_sha256':digest(PROTOCOL),
            'source_features_sha256':manifest['dataset_sha256'],'source_model_sha256':digest(artifacts/'models.joblib'),
            'implementation_sha256':{name:digest(Path(__file__).with_name(name)) for name in ['system.py','diagnosis.py','forecast.py']},
            'system_model_sha256':digest(output/'system.joblib'),'diagnosis':diagnostic_metrics,
            'indicator_reference_records':len(reference_ids),'forecast_example_count':len(examples),'forecast_folds':fold_results,
            'latest_archived_forecast':latest,'limitations':[
                'Documented experimental states are not confirmed mechanical root causes.',
                'The condition index is a derived proxy, not a measured percentage of physical degradation.',
                'The target time is a nearby recorded observation at 150 +/- 20 minutes; no future value or actual target delay is an input.',
                'Forecast intervals and physical RUL are not validated.',
                'Diagnosis uses the previously inspected retrospective split; forecast folds are temporally ordered but remain development evidence on one asset.']}
    for filename,content in [('results.json',result),('diagnosis_predictions.json',diagnosis_rows),
                             ('condition_history.json',measurements),('forecast_predictions.json',forecasts)]:
        (output/filename).write_text(json.dumps(content,indent=2,allow_nan=False)+'\n')
    print(json.dumps(result,indent=2))
    return result


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--artifacts',type=Path,default=ROOT/'research/kuka/artifacts')
    parser.add_argument('--output',type=Path)
    args=parser.parse_args()
    run(args.artifacts,args.output)
