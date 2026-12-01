"""Research invariants: provenance, clocks, grouping, train-only fit and availability."""
from datetime import datetime, timedelta
import io
from pathlib import Path
import zipfile

import numpy as np
import pytest
from scipy.io import savemat

from research.kuka.features import (COLUMNS, GROUPS, RATES, acceleration_features, current_features,
                                    extract_record, motion_features, phase, resample)
from research.kuka.experiment import SensorReference, fuse, record_scores, sensor_scores, split_records, metrics
from research.kuka.fetch_reference import RemoteZip


def frame(frequency=20., fs=10240):
    t = np.arange(fs * 2) / fs
    current_t = np.arange(2000) / 1000
    return {"Acc": np.column_stack([np.sin(2 * np.pi * frequency * t + axis * .2) for axis in range(6)]),
            "Curr": np.column_stack([np.sin(2 * np.pi * 20 * current_t), np.cos(2 * np.pi * 20 * current_t), np.ones(2000)]),
            "RTD": np.array([[30, 40, 25], [31, 41, 25]])}


def reference_fixture():
    rng = np.random.default_rng(42)
    context = rng.normal(size=(50, 6, 2)) + np.array([45, 25])
    x = rng.normal(10, 1, size=(50, 6, 57))
    x[:, :, :52] += context[:, :, 0, None] * .8
    return x, context


def test_antialiasing_removes_high_frequencies_before_low_rate_sampling():
    full, _ = acceleration_features(frame(300)["Acc"], 10240, 10240)
    low, _ = acceleration_features(frame(300)["Acc"], 10240, 100)
    assert full[0] == pytest.approx(2 ** -.5)
    assert low[0] < full[0] * .05
    assert len(resample(frame()["Acc"], 10240, 100)) == 200


def test_trigger_current_never_enters_features_even_when_trigger_is_invalid():
    data = frame()
    first = current_features(data["Curr"], 1000, 1000)
    data["Curr"][:, 2] = np.nan
    second = current_features(data["Curr"], 1000, 1000)
    np.testing.assert_array_equal(first[0], second[0])
    assert first[1] == second[1] == 1


def test_schema_and_modality_clocks_preserve_temperature_information():
    values, quality, context = motion_features(frame(), [10240, 1000, 1], 100)
    assert values.shape == (57,) and len(COLUMNS) == 57
    np.testing.assert_allclose(values[52:], [30.5, 40.5, 5.5, 15.5, 25])
    np.testing.assert_allclose(context, [40.5, 25])
    np.testing.assert_array_equal(quality, [1, 1, 1])
    assert not any("trigger" in col or "phase" in col or "date" in col for col in COLUMNS)


def test_missing_vibration_keeps_current_and_temperature_available():
    data = frame()
    data["Acc"][:] = np.nan
    values, quality, _ = motion_features(data, [10240, 1000, 1], 100)
    assert np.isnan(values[:42]).all() and np.isfinite(values[42:]).all()
    np.testing.assert_array_equal(quality, [0, 1, 1])


def test_raw_flatline_is_unusable_and_next_valid_window_can_recover():
    data=frame()
    data['Acc'][:]=1
    _,quality,_=motion_features(data,[10240,1000,1],100)
    assert quality[0]==0 and quality[1:].tolist()==[1,1]
    _,recovered,_=motion_features(frame(),[10240,1000,1],100)
    np.testing.assert_array_equal(recovered,[1,1,1])


def test_mat_adapter_keeps_all_six_motions_in_each_bandwidth_variant(tmp_path):
    path = tmp_path / "F_01_Nov_2022_12_00_00.mat"
    obj = {f"Joint_{joint}": {f"Speed_{speed}": frame(fs=1000) for speed in (10, 50, 100)} for joint in (2, 3)}
    obj["Props"] = np.array([1000, 1000, 1])
    savemat(path, {path.stem: obj})
    x, q, c, rates = extract_record(path)
    assert x.shape == (3, 6, 57) and q.shape == (3, 6, 3) and c.shape == (3, 6, 2)
    np.testing.assert_array_equal(rates, [1000, 1000, 1])
    assert np.isfinite(x).all()


def test_publisher_boundaries_are_event_phases_not_fault_type_labels():
    assert phase("2022-10-13T12:00:00") == 0
    assert phase("2023-02-01T12:00:00") == 1
    assert phase("2023-04-22T12:00:00") == 2
    assert phase("2023-04-25T12:00:00") == 3
    assert phase("2023-06-01T12:00:00") == 4


def test_day_groups_and_file_variants_cannot_cross_partitions():
    rows = []
    for year, month, label in [(2022, 10, 0), (2022, 11, 0), (2023, 6, 4), (2023, 10, 4)]:
        for day in range(1, 11):
            for repeat in range(2):
                rows.append({"month": f"{year}-{month:02d}", "day": f"{year}-{month:02d}-{day:02d}", "phase": label})
    split = split_records(rows)
    groups = {name: {rows[i]['day'] for i in indices} for name, indices in split.items()}
    for a in groups:
        for b in groups:
            if a != b:
                assert groups[a].isdisjoint(groups[b])
    assert sum(map(len, split.values())) == len(rows)
    assert all(i in split["event_test"] for i, row in enumerate(rows) if row["month"] == "2023-10")


def test_training_reference_never_fits_future_or_fault_records():
    values, context = reference_fixture()
    before = SensorReference(True).fit(values[:30], context[:30])
    altered = values.copy()
    altered[30:] *= 1000
    after = SensorReference(True).fit(altered[:30], context[:30])
    for key in ['location', 'scale', 'coefficients', 'context_mean', 'context_scale']:
        np.testing.assert_array_equal(getattr(before, key), getattr(after, key))
    assert np.linalg.norm(before.coefficients[:, 1, :52]) > 0
    np.testing.assert_array_equal(before.coefficients[:, :, 52:], 0)


def test_quality_gating_never_silently_treats_missing_sensors_as_healthy():
    scores = np.array([[[3., 2., 1.], [np.nan, 2., 1.], [np.nan, np.nan, 1.]]])
    quality = np.array([[[1., 1., 1.], [0., 1., 1.], [0., 0., 1.]]])
    gated = fuse(scores, quality, reliable=True)
    fixed = fuse(scores, quality)
    np.testing.assert_allclose(gated[0, :2], [2.3, 1.6])
    assert np.isnan(gated[0, 2]) and np.isnan(fixed[0, 1:]).all()
    assert np.isnan(record_scores(gated)[0])  # complete routine is required
    result = metrics(np.array([0, 1]), np.array([np.nan, 5.]), 2.)
    assert result['coverage'] == .5 and result['available'] == 1 and result['event_recall'] == 1


def test_control_xy_ablation_actually_removes_the_documented_sensor_shift():
    x, context = reference_fixture()
    ref = SensorReference(True).fit(x, context)
    before = sensor_scores(ref, x, context, exclude_control_xy=True)
    x[:, :, :14] *= 1000
    after = sensor_scores(ref, x, context, exclude_control_xy=True)
    np.testing.assert_array_equal(before, after)
    assert np.max(sensor_scores(ref, x, context)[:, :, 0]) > np.max(before[:, :, 0])


def test_remote_zip_range_reader_handles_zip64_style_seeks_without_network():
    data = io.BytesIO()
    with zipfile.ZipFile(data, 'w', zipfile.ZIP_DEFLATED) as archive:
        archive.writestr('F_01_Nov_2022_12_00_00.mat', b'healthy-record' * 100)
    payload = data.getvalue()
    reader = RemoteZip(size=len(payload))
    reader.range_bytes = lambda start, end: payload[start:end + 1]
    with zipfile.ZipFile(reader) as archive:
        assert archive.read(archive.infolist()[0]) == b'healthy-record' * 100
    large = RemoteZip(size=2_000_000)
    with pytest.raises(ValueError, match='unbounded'):
        large.read()


def test_missing_temperature_context_uses_explicit_unconditioned_fallback():
    from sklearn.ensemble import RandomForestClassifier, IsolationForest
    from research.kuka.experiment import predict_scores
    x, context = reference_fixture()
    raw = SensorReference().fit(x, context)
    cond = SensorReference(True).fit(x, context)
    z = raw.transform(x, context).reshape(-1,57)
    forest = RandomForestClassifier(n_estimators=2,random_state=1).fit(z,np.tile([0,1],len(z)//2))
    isolation = IsolationForest(n_estimators=2,random_state=1).fit(z)
    bundle = {'raw_reference':raw,'global_reference':raw,'conditioned_reference':cond,'random_forest':forest,'isolation_forest':isolation}
    damaged,quality=x[:3].copy(),np.ones((3,6,3))
    damaged[:,:,52:]=np.nan; quality[:,:,2]=0
    scores = predict_scores(bundle,damaged,quality,np.full((3,6,2),np.nan))
    assert np.isfinite(scores['conditioned_reliable_fusion']).all()
    assert np.isnan(scores['conditioned_fusion']).all()
    expected = record_scores(fuse(sensor_scores(raw,damaged,np.full((3,6,2),np.nan)),quality,reliable=True))
    np.testing.assert_allclose(scores['conditioned_reliable_fusion'],expected)


def test_export_matches_python_with_sensor_loss_and_unavailable_routines():
    from sklearn.ensemble import RandomForestClassifier, IsolationForest
    from research.kuka.export import NAME, render_header, verify_header
    x, context = reference_fixture()
    # Embedded input context is carried in the named temperature fields.
    x[:,:,53]=context[:,:,0]; x[:,:,56]=context[:,:,1]
    x=x.astype(np.float32).astype(float); context=x[:,:,[53,56]]
    raw=SensorReference().fit(x,context); cond=SensorReference(True).fit(x,context)
    z=raw.transform(x,context).reshape(-1,57)
    bundle={'raw_reference':raw,'global_reference':raw,'conditioned_reference':cond,
            'random_forest':RandomForestClassifier(n_estimators=2,random_state=1).fit(z,np.tile([0,1],len(z)//2)),
            'isolation_forest':IsolationForest(n_estimators=2,random_state=1).fit(z), 'thresholds':{NAME:3.5}}
    quality=np.ones((len(x),6,3))
    x[1,:,0:42]=np.nan; quality[1,:,0]=0
    x[2,:,52:]=np.nan; quality[2,:,2]=0
    x[3,:,:52]=np.nan; quality[3,:,:2]=0
    x[4,0,0]=np.inf  # nonfinite input must be rejected even if a validity flag is stale
    report=verify_header(render_header(bundle),bundle,x,quality)
    assert report['decision_mismatches']==0 and report['fingerprints']==50


def test_full_experiment_freezes_protocol_and_serializes_importable_models(tmp_path):
    import hashlib
    import json
    import joblib
    from research.kuka.experiment import run
    rng=np.random.default_rng(50)
    records=[]
    for month,days,label in [('2022-11',24,0),('2023-06',6,4),('2023-10',6,4)]:
        for day in range(1,days+1):
            records.append({'month':month,'day':f'{month}-{day:02d}', 'phase':label,
                            'record_id':f'{month}-{day:02d}', 'sample_rates_hz':[25600,1000,1]})
    x=rng.normal(5,1,size=(len(records),3,6,57))
    x[:,:,:,53]=rng.normal(45,2,size=x.shape[:3]); x[:,:,:,56]=rng.normal(25,1,size=x.shape[:3])
    x[24:,:,:,:52]+=3
    q=np.ones((len(records),3,6,3)); c=x[:,:,:,[53,56]]
    np.savez_compressed(tmp_path/'features.npz',values=x,quality=q,contexts=c)
    manifest={'records':records,'rates':list(RATES),'dataset_sha256':hashlib.sha256((tmp_path/'features.npz').read_bytes()).hexdigest()}
    (tmp_path/'feature_manifest.json').write_text(json.dumps(manifest))
    report=run(tmp_path)
    assert report['healthy_high_rate_days']==24
    assert report['split_counts']['healthy_train']==14
    assert report['split_counts']['healthy_calibration']==5
    assert report['split_counts']['healthy_test']==5
    saved=joblib.load(tmp_path/'models.joblib')
    assert type(saved['models'][100]['raw_reference']).__module__=='research.kuka.experiment'
    assert len(report['results'][100]['slices']['test_matched_25_6khz'])==10
    assert report['results'][100]['corruptions']['missing_temperature']['conditioned_reliable_fusion']['coverage']==1
    lock=json.loads((tmp_path/'protocol.lock.json').read_text()); lock['seed']=999
    (tmp_path/'protocol.lock.json').write_text(json.dumps(lock))
    with pytest.raises(ValueError,match='protocol changed'):
        run(tmp_path)


def test_research_dashboard_shows_counts_and_switches_bandwidth_and_sensor_loss(tmp_path,monkeypatch):
    import json
    from streamlit.testing.v1 import AppTest
    values={'records':15,'healthy_records':5,'event_records':10,'coverage':1.,'macro_f1':.8,
            'balanced_accuracy':.8,'event_recall':.9,'event_precision':.8,'false_alarm_fraction':.2}
    comparison={name:dict(values) for name in ['vibration','current','temperature','conditioned_reliable_fusion']}
    report={'results':{str(rate):{'slices':{'test_matched_25_6khz':comparison},
                               'corruptions':{'missing_vibration':comparison,'missing_temperature':comparison}}
                       for rate in [10240,100]}}
    (tmp_path/'results.json').write_text(json.dumps(report))
    monkeypatch.setenv('KUKA_RESEARCH_ARTIFACTS',str(tmp_path))
    app=AppTest.from_file(str(Path('research/kuka/dashboard.py').resolve()),default_timeout=20).run()
    assert not app.exception
    assert {metric.label:metric.value for metric in app.metric}=={'Fingerprints':'15','Healthy phase':'5','Event phase':'10'}
    assert any('temporal confounds remain' in item.value for item in app.warning)
    app.sidebar.selectbox[0].select('10240').run()
    next(item for item in app.selectbox if item.label=='Synthetic perturbation').select('missing_temperature').run()
    assert not app.exception
