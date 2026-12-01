"""Causal forecasts of a derived condition index; no invented physical RUL target."""
from datetime import datetime
import numpy as np
from sklearn.linear_model import Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

FEATURES = ('last_index','history_mean','slope_times_horizon','history_std','last_gap_over_horizon',
            'last_vibration_score','last_current_score','last_temperature_score')


def history_features(index, minutes, last_sensor_scores, horizon=150., max_gap=180.):
    index, minutes, sensors = map(lambda x: np.asarray(x,dtype=float), (index,minutes,last_sensor_scores))
    if index.shape != (5,) or minutes.shape != (5,) or sensors.shape != (3,):
        raise ValueError('five history observations and three sensor scores are required')
    gaps = np.diff(minutes)
    if (not all(np.isfinite(x).all() for x in (index,minutes,sensors)) or (gaps <= 0).any()
            or (gaps > max_gap).any() or horizon <= 0):
        raise ValueError('history must be finite, chronological and free from large gaps')
    centered = minutes - minutes.mean()
    slope = float(np.dot(centered,index-index.mean())/np.dot(centered,centered))
    return np.array([index[-1],index.mean(),slope*horizon,index.std(),gaps[-1]/horizon,*sensors],dtype=float)


def make_examples(records,index,sensors,protocol):
    if len(records) != len(index) or np.shape(sensors) != (len(records),3):
        raise ValueError('record, index and sensor lengths must match')
    # Experiment-calendar differences, independent of the execution host timezone.
    times = np.array([(datetime.fromisoformat(row['timestamp'])-datetime(1970,1,1)).total_seconds()/60 for row in records])
    if (np.diff(times) <= 0).any():
        raise ValueError('record timestamps must increase strictly')
    examples=[]
    horizon,tolerance=protocol['forecast_horizon_minutes'],protocol['target_tolerance_minutes']
    if not 0<=tolerance<horizon or protocol.get('history_records',5)!=5:
        raise ValueError('the fixed five-record model requires a strictly future target window')
    for origin in range(4,len(records)-1):
        history=list(range(origin-4,origin+1))
        try:
            inputs=history_features(np.asarray(index)[history],times[history],sensors[origin],horizon,protocol['maximum_gap_minutes'])
        except ValueError:
            continue
        candidates=np.flatnonzero((times>=times[origin]+horizon-tolerance)&(times<=times[origin]+horizon+tolerance))
        if not len(candidates):
            continue
        target=int(candidates[np.argmin(abs(times[candidates]-times[origin]-horizon))])
        if not np.isfinite(index[target]):
            continue
        examples.append({'history':history,'origin':origin,'target':target,'inputs':inputs,
                         'truth':float(index[target]),'actual_horizon_minutes':float(times[target]-times[origin])})
    return examples


def partition_examples(examples,records,fold):
    def partition(timestamp):
        if timestamp<=fold['train_end']: return 'train'
        if timestamp<=fold['calibration_end']: return 'calibration'
        if timestamp<=fold['test_end']: return 'test'
        return None
    result={name:[] for name in ['train','calibration','test']}
    for example in examples:
        indices=example['history']+[example['target']]
        partitions={partition(records[i]['timestamp']) for i in indices}
        if len(partitions)==1 and None not in partitions:
            result[partitions.pop()].append(example)
    return result


class ConditionForecaster:
    def fit(self,inputs,targets,alpha=10.):
        inputs,targets=np.asarray(inputs,dtype=float),np.asarray(targets,dtype=float)
        if inputs.ndim!=2 or inputs.shape[1]!=8 or len(inputs)!=len(targets) or not np.isfinite(inputs).all() or not np.isfinite(targets).all():
            raise ValueError('finite eight-feature training examples are required')
        self.model=make_pipeline(StandardScaler(),Ridge(alpha=alpha))
        self.model.fit(inputs,targets)
        self.train_mean=float(targets.mean())
        return self

    def predict(self,inputs):
        inputs=np.asarray(inputs,dtype=float)
        if inputs.ndim!=2 or inputs.shape[1]!=8 or not np.isfinite(inputs).all():
            raise ValueError('finite eight-feature history inputs are required')
        return np.clip(self.model.predict(inputs),0.,50.)


def baseline_predictions(model,inputs):
    inputs=np.asarray(inputs)
    return {'persistence':np.clip(inputs[:,0],0.,50.),'past_linear_trend':np.clip(inputs[:,0]+inputs[:,2],0.,50.),
            'train_mean':np.full(len(inputs),model.train_mean),'ridge':model.predict(inputs)}


def forecast_metrics(truth,prediction):
    truth,prediction=np.asarray(truth),np.asarray(prediction)
    error=prediction-truth
    return {'examples':len(truth),'mae_condition_index_units':float(abs(error).mean()),
            'rmse_condition_index_units':float(np.sqrt(np.mean(error**2))),
            'mean_error':float(error.mean())}
