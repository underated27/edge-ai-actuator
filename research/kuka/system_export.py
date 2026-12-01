"""C++ diagnosis, measured-index and forecast heads with host parity checks."""
import argparse
import hashlib
import json
from pathlib import Path
import subprocess
import tempfile

import joblib
import numpy as np

from research.kuka.diagnosis import STATES
from research.kuka.export import declaration
from research.kuka.features import ROOT
from research.kuka.system import condition_measurements
from research.kuka.forecast import history_features


def render_header(bundle):
    head=bundle['diagnosis']; reference=bundle['indicator_reference']
    forecaster=bundle['forecasters']['later_post_crash'].model
    nodes,roots=[],[]
    for estimator in head.forest.estimators_:
        tree=estimator.tree_; offset=len(nodes); roots.append(offset)
        for i in range(tree.node_count):
            if tree.children_left[i]<0:
                p=float(tree.value[i,0,1]/tree.value[i,0].sum())
                nodes.append(f'{{0.,-1,-1,-1,{p:.17g}}}')
            else:
                nodes.append(f'{{{tree.threshold[i]:.17g},{offset+tree.children_left[i]},{offset+tree.children_right[i]},{tree.feature[i]},0.}}')
    if len(nodes)>=32767:
        raise ValueError('forest exceeds embedded node index range')
    lines=['// Generated supported-state and degradation-proxy research heads.\n#pragma once\n',
           '#include <cmath>\n#include <cstdint>\n#include <limits>\nnamespace actuator_system {\n',
           'static const unsigned kFeatureCount=57, kMotionCount=6;\n',
           declaration('kDiagnosisLocation',head.reference.location),declaration('kDiagnosisScale',head.reference.scale),
           declaration('kStateLimits',head.limits),declaration('kIndexLocation',reference.location),
           declaration('kIndexScale',reference.scale),declaration('kForecastMean',forecaster[0].mean_),
           declaration('kForecastScale',forecaster[0].scale_),declaration('kForecastCoefficient',forecaster[1].coef_),
           f'static const double kForecastIntercept={float(forecaster[1].intercept_):.17g};\n',
           'struct Node { double threshold; int16_t left,right,feature; double event; };\n',
           'static const Node kNodes[]={'+','.join(nodes)+'};\n',
           'static const unsigned kRoots[]={'+','.join(map(str,roots))+'};\n',
           f'static const unsigned kTreeCount={len(roots)};\n']
    lines.append(r'''
inline bool complete(const float values[6][57],const float quality[6][3]) {
    if (!values || !quality) return false;
    for (unsigned m=0;m<6;++m) {
        for (unsigned f=0;f<57;++f) if (!std::isfinite(values[m][f])) return false;
        for (unsigned g=0;g<3;++g) if (!std::isfinite(quality[m][g]) || quality[m][g]!=1.f) return false;
    }
    return true;
}
// 0 healthy-reference state, 1 post-crash state; -1 sensor unavailable,
// -2 unknown, -3 ambiguous. These are event states, not physical fault causes.
inline int diagnose(const float values[6][57],const float quality[6][3],double scores[2]) {
    if (!scores) return -1;
    scores[0]=scores[1]=std::numeric_limits<double>::quiet_NaN();
    if (!complete(values,quality)) return -1;
    double event=0.;
    for (unsigned m=0;m<6;++m) {
        float scaled[57];
        for (unsigned f=0;f<57;++f)
            scaled[f]=static_cast<float>((static_cast<double>(values[m][f])-kDiagnosisLocation[m][f])/kDiagnosisScale[m][f]);
        double subtotal=0.;
        for (unsigned tree=0;tree<kTreeCount;++tree) {
            int node=kRoots[tree];
            while (kNodes[node].feature>=0)
                node=static_cast<double>(scaled[kNodes[node].feature])<=kNodes[node].threshold ? kNodes[node].left : kNodes[node].right;
            subtotal+=kNodes[node].event;
        }
        event+=subtotal/kTreeCount;
    }
    scores[1]=event/6.; scores[0]=1.-scores[1];
    const bool healthy=1.-scores[0]<=kStateLimits[0]+1e-12;
    const bool post=1.-scores[1]<=kStateLimits[1]+1e-12;
    return healthy && post ? -3 : healthy ? 0 : post ? 1 : -2;
}
inline double condition_index(const float values[6][57],const float quality[6][3],double sensor_mean[3]) {
    if (!sensor_mean) return std::numeric_limits<double>::quiet_NaN();
    for (unsigned g=0;g<3;++g) sensor_mean[g]=0.;
    if (!complete(values,quality)) return std::numeric_limits<double>::quiet_NaN();
    const unsigned begin[3]={0,42,52},end[3]={42,52,57};
    const double base[3]={.5,.3,.2};
    double maximum=0.;
    for (unsigned m=0;m<6;++m) {
        double fused=0.;
        for (unsigned g=0;g<3;++g) {
            double score=0.;
            for (unsigned f=begin[g];f<end[g];++f) {
                const double z=(static_cast<double>(values[m][f])-kIndexLocation[m][f])/kIndexScale[m][f];
                score+=std::fmin(std::fabs(z),50.);
            }
            score/=(end[g]-begin[g]);
            sensor_mean[g]+=score/6.;
            fused+=base[g]*score;
        }
        if (fused>maximum) maximum=fused;
    }
    return maximum;
}
inline bool forecast_features(const double index[5],const double minutes[5],const double sensor_last[3],double output[8]) {
    if (!index || !minutes || !sensor_last || !output) return false;
    double mean=0.,mean_time=0.;
    for (unsigned i=0;i<5;++i) {
        if (!std::isfinite(index[i]) || !std::isfinite(minutes[i])) return false;
        if (i && (minutes[i]<=minutes[i-1] || minutes[i]-minutes[i-1]>180.)) return false;
        mean+=index[i]/5.; mean_time+=minutes[i]/5.;
    }
    double covariance=0.,variance_time=0.,variance=0.;
    for (unsigned i=0;i<5;++i) {
        const double dt=minutes[i]-mean_time,dy=index[i]-mean;
        covariance+=dt*dy; variance_time+=dt*dt; variance+=dy*dy/5.;
    }
    output[0]=index[4]; output[1]=mean; output[2]=covariance/variance_time*150.;
    output[3]=std::sqrt(variance); output[4]=(minutes[4]-minutes[3])/150.;
    for (unsigned i=0;i<3;++i) {
        if (!std::isfinite(sensor_last[i])) return false;
        output[5+i]=sensor_last[i];
    }
    return true;
}
inline double forecast(const double inputs[8]) {
    if (!inputs) return std::numeric_limits<double>::quiet_NaN();
    double result=kForecastIntercept;
    for (unsigned i=0;i<8;++i) {
        if (!std::isfinite(inputs[i])) return std::numeric_limits<double>::quiet_NaN();
        result+=(inputs[i]-kForecastMean[i])/kForecastScale[i]*kForecastCoefficient[i];
    }
    return std::fmin(50.,std::fmax(0.,result));
}
} // namespace actuator_system
''')
    return ''.join(lines)


DRIVER=r'''
#include "system_model.h"
#include <iostream>
#include <iomanip>
#include <cstdlib>
#include <string>
int main() {
    char mode; std::string token;
    while (std::cin>>mode) {
        if (mode=='D') {
            float x[6][57],q[6][3];
            for(unsigned m=0;m<6;++m) {
                for(unsigned f=0;f<57;++f) { if(!(std::cin>>token))return 2; x[m][f]=std::strtof(token.c_str(),nullptr); }
                for(unsigned g=0;g<3;++g) { if(!(std::cin>>token))return 2; q[m][g]=std::strtof(token.c_str(),nullptr); }
            }
            double scores[2],sensors[3]; const int state=actuator_system::diagnose(x,q,scores);
            const double index=actuator_system::condition_index(x,q,sensors);
            std::cout<<std::setprecision(17)<<state<<" "<<scores[0]<<" "<<scores[1]<<" "<<index;
            for(unsigned g=0;g<3;++g)std::cout<<" "<<sensors[g]; std::cout<<"\n";
        } else if (mode=='F') {
            double inputs[8]; for(unsigned i=0;i<8;++i) { if(!(std::cin>>token))return 2; inputs[i]=std::strtod(token.c_str(),nullptr); }
            std::cout<<std::setprecision(17)<<actuator_system::forecast(inputs)<<"\n";
        } else if(mode=='H') {
            double history[5],minutes[5],sensors[3],features[8];
            for(unsigned i=0;i<5;++i)std::cin>>history[i];
            for(unsigned i=0;i<5;++i)std::cin>>minutes[i];
            for(unsigned i=0;i<3;++i)std::cin>>sensors[i];
            const bool valid=actuator_system::forecast_features(history,minutes,sensors,features);
            std::cout<<valid;
            if(valid)for(unsigned i=0;i<8;++i)std::cout<<" "<<std::setprecision(17)<<features[i];
            std::cout<<"\n";
        } else return 3;
    }
}
'''


def verify_header(header,bundle,values,quality,forecast_inputs):
    values=values.astype(np.float32).astype(float)
    expected=bundle['diagnosis'].predict(values,quality)
    status_codes={'SENSOR_INPUT_UNAVAILABLE':-1,'UNKNOWN_INPUT_STATE':-2,'AMBIGUOUS_SUPPORTED_STATES':-3}
    states=np.array([STATES.index(row['state']) if row['state'] else status_codes[row['status']] for row in expected])
    point,sensors=condition_measurements(bundle['indicator_reference'],values,quality)
    lines=['D '+' '.join(format(float(v),'.9g') for v in row) for row in np.concatenate([values,quality],axis=2).reshape(len(values),-1)]
    lines+=['F '+' '.join(format(float(v),'.17g') for v in row) for row in forecast_inputs]
    lines+=['H 1 2 3 4 5 0 75 150 225 300 6 7 8','H 1 2 3 4 5 0 75 75 225 300 6 7 8']
    with tempfile.TemporaryDirectory(prefix='actuator-heads-') as tmp:
        p=Path(tmp); (p/'system_model.h').write_text(header); (p/'driver.cpp').write_text(DRIVER)
        subprocess.run(['c++','-std=c++11','-O2','-fno-fast-math','-ffp-contract=off',str(p/'driver.cpp'),'-o',str(p/'predict')],check=True,capture_output=True,text=True)
        result=subprocess.run([str(p/'predict')],input='\n'.join(lines)+'\n',check=True,capture_output=True,text=True)
    output=result.stdout.splitlines()
    actual=np.array([[float(v) for v in line.split()] for line in output[:len(values)]])
    np.testing.assert_array_equal(actual[:,0],states)
    finite=np.isfinite(point)
    np.testing.assert_array_equal(np.isfinite(actual[:,3]),finite)
    np.testing.assert_allclose(actual[finite,3],point[finite],atol=1e-10,rtol=1e-10)
    np.testing.assert_allclose(actual[finite,4:],sensors[finite],atol=1e-10,rtol=1e-10)
    expected_scores=np.array([[row['uncalibrated_class_scores'].get(state,np.nan) for state in STATES] for row in expected])
    np.testing.assert_allclose(actual[:,1:3],expected_scores,atol=1e-12,rtol=1e-12,equal_nan=True)
    expected_forecast=bundle['forecasters']['later_post_crash'].predict(forecast_inputs)
    actual_forecast=np.array([float(line) for line in output[len(values):len(values)+len(forecast_inputs)]])
    np.testing.assert_allclose(actual_forecast,expected_forecast,atol=1e-9,rtol=1e-10)
    history_result=np.fromstring(output[-2],sep=' ')
    assert history_result[0]==1 and output[-1]=='0'
    np.testing.assert_allclose(history_result[1:],history_features([1,2,3,4,5],[0,75,150,225,300],[6,7,8]),atol=1e-10)
    return {'routine_inputs':len(values),'diagnostic_status_mismatches':0,
            'max_condition_index_error':float(np.max(abs(actual[finite,3]-point[finite]))),
            'forecast_inputs':len(forecast_inputs),'max_forecast_error':float(np.max(abs(actual_forecast-expected_forecast))),
            'history_feature_cases':2}


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--artifacts',type=Path,default=ROOT/'research/kuka/artifacts')
    args=parser.parse_args(); root=args.artifacts/'diagnosis_forecast'
    bundle=joblib.load(root/'system.joblib')
    results=json.loads((root/'results.json').read_text())
    if results['system_model_sha256']!=hashlib.sha256((root/'system.joblib').read_bytes()).hexdigest():
        raise ValueError('system model hash mismatch')
    with np.load(args.artifacts/'features.npz',allow_pickle=False) as data:
        values=data['values'][:,2].astype(np.float32).astype(float);quality=data['quality'][:,2]
    missing=values.copy(); missing[:,:,42:52]=np.nan; bad_quality=quality.copy(); bad_quality[:,:,1]=0
    rows=json.loads((root/'forecast_predictions.json').read_text())
    inputs=np.array([row['forecast_inputs'] for split in rows['later_post_crash'].values() for row in split])
    header=render_header(bundle)
    report=verify_header(header,bundle,np.concatenate([values,missing]),np.concatenate([quality,bad_quality]),inputs)
    path=root/'system_model.h'; path.write_text(header)
    report.update(header_sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
                  system_model_sha256=results['system_model_sha256'],scope='Feature-input host parity and condition-index forecast. No raw DSP, physical fault cause or RUL validation.')
    (root/'export_report.json').write_text(json.dumps(report,indent=2)+'\n')
    examples=rows['later_post_crash']['test'][-4:]
    (root/'forecast_replay.h').write_text('#pragma once\n'+declaration('kForecastExamples',np.array([row['forecast_inputs'] for row in examples])))
    print(json.dumps(report,indent=2))


if __name__=='__main__':
    main()
