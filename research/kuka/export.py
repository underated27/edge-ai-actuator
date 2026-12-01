"""Export the predefined reliable detector; verify score/decision parity on host.

Exports a feature-input model. Raw acquisition and DSP are not claimed to run on
the MCU. The 100 Hz export is a predefined deployment candidate, not a test winner.
"""
import argparse
import hashlib
import json
from pathlib import Path
import subprocess
import tempfile

import joblib
import numpy as np

from research.kuka.experiment import ALARM_EPSILON, predict_scores
from research.kuka.features import GROUPS, ROOT

NAME = "conditioned_reliable_fusion"


def declaration(name, values):
    a = np.asarray(values)
    shape = ''.join(f'[{n}]' for n in a.shape)
    def render(item):
        return '{' + ','.join(render(v) for v in item) + '}' if np.ndim(item) else format(float(item), '.17g')
    return f'static const double {name}{shape} = {render(a)};\n'


def render_header(bundle):
    raw, cond = bundle['raw_reference'], bundle['conditioned_reference']
    header = ['// Generated KUKA research model. Feature-input replay, not live physical fault validation.\n',
              '#pragma once\n#include <cmath>\n#include <limits>\nnamespace kuka_model {\n',
              f'static const double kThreshold = {bundle["thresholds"][NAME]:.17g};\n',
              f'static const double kMargin = {ALARM_EPSILON:.17g};\n']
    for name, value in [('kRawLocation', raw.location), ('kRawScale', raw.scale),
                        ('kLocation', cond.location), ('kScale', cond.scale),
                        ('kCoefficients', cond.coefficients), ('kContextMean', cond.context_mean), ('kContextScale', cond.context_scale)]:
        header.append(declaration(name, value))
    header.append(r'''
inline double score_motion(const float* values, const float* quality, unsigned motion) {
    if (!values || !quality || motion >= 6) return std::numeric_limits<double>::quiet_NaN();
    const bool corrected = quality[2] > 0 && std::isfinite(values[53]) && std::isfinite(values[56]);
    double context[3] = {1., 0., 0.};
    if (corrected) {
        context[1] = (static_cast<double>(values[53]) - kContextMean[motion][0]) / kContextScale[motion][0];
        context[2] = (static_cast<double>(values[56]) - kContextMean[motion][1]) / kContextScale[motion][1];
    }
    const unsigned begin[3] = {0,42,52}, end[3] = {42,52,57};
    const double base[3] = {.5,.3,.2};
    double total = 0., weighted = 0.;
    unsigned usable = 0;
    for (unsigned group=0; group<3; ++group) {
        bool valid = std::isfinite(quality[group]) && quality[group] > 0;
        double score = 0.;
        for (unsigned feature=begin[group]; feature<end[group]; ++feature) {
            if (!std::isfinite(values[feature])) { valid = false; break; }
            double expected = 0.;
            if (corrected)
                for (unsigned j=0;j<3;++j) expected += context[j] * kCoefficients[motion][j][feature];
            const double location = corrected ? kLocation[motion][feature] : kRawLocation[motion][feature];
            const double scale = corrected ? kScale[motion][feature] : kRawScale[motion][feature];
            const double z = (static_cast<double>(values[feature]) - expected - location) / scale;
            score += std::fmin(std::fabs(z),50.);
        }
        if (valid) {
            const double weight = base[group] * std::fmin(quality[group],1.);
            weighted += weight * score / (end[group]-begin[group]);
            total += weight; ++usable;
        }
    }
    return usable >= 2 && total > 0 ? weighted/total : std::numeric_limits<double>::quiet_NaN();
}
inline double score_fingerprint(const float values[6][57], const float quality[6][3]) {
    double result = 0.;
    for (unsigned motion=0;motion<6;++motion) {
        const double score = score_motion(values[motion],quality[motion],motion);
        if (!std::isfinite(score)) return std::numeric_limits<double>::quiet_NaN();
        if (score > result) result = score;
    }
    return result;
}
inline int predict(double score) {
    return std::isfinite(score) ? (score > kThreshold+kMargin ? 1 : 0) : -1;
}
} // namespace kuka_model
''')
    return ''.join(header)


DRIVER = r'''
#include "model.h"
#include <cstdlib>
#include <iomanip>
#include <iostream>
#include <string>
int main() {
    float x[6][57], q[6][3]; std::string token;
    while (std::cin >> token) {
        x[0][0]=std::strtof(token.c_str(),nullptr);
        for (unsigned m=0;m<6;++m) {
            for (unsigned f=(m==0 ? 1:0);f<57;++f) {
                if (!(std::cin >> token)) return 2;
                x[m][f]=std::strtof(token.c_str(),nullptr);
            }
            for (unsigned g=0;g<3;++g) {
                if (!(std::cin >> token)) return 2;
                q[m][g]=std::strtof(token.c_str(),nullptr);
            }
        }
        const double score=kuka_model::score_fingerprint(x,q);
        std::cout << std::setprecision(17) << score << " " << kuka_model::predict(score) << "\n";
    }
}
'''


def verify_header(header, bundle, values, quality):
    values = values.astype(np.float32).astype(float)
    context = values[:, :, [53,56]]
    expected = predict_scores(bundle, values, quality, context)[NAME]
    rows = np.concatenate([values, quality], axis=2).reshape(len(values), -1)
    inputs = '\n'.join(' '.join(format(float(v),'.9g') for v in row) for row in rows) + '\n'
    with tempfile.TemporaryDirectory(prefix='kuka-parity-') as tmp:
        tmp = Path(tmp)
        (tmp/'model.h').write_text(header)
        (tmp/'driver.cpp').write_text(DRIVER)
        subprocess.run(['c++','-std=c++11','-O2','-fno-fast-math','-ffp-contract=off',str(tmp/'driver.cpp'),'-o',str(tmp/'predict')],check=True,capture_output=True,text=True)
        result = subprocess.run([str(tmp/'predict')],input=inputs,check=True,capture_output=True,text=True)
    actual = np.array([[float(value) for value in line.split()] for line in result.stdout.splitlines()])
    finite = np.isfinite(expected)
    np.testing.assert_array_equal(np.isfinite(actual[:,0]), finite)
    np.testing.assert_allclose(actual[finite,0],expected[finite],rtol=1e-10,atol=1e-10)
    labels = np.where(finite,(expected > bundle['thresholds'][NAME]+ALARM_EPSILON).astype(int),-1)
    np.testing.assert_array_equal(actual[:,1],labels)
    return {'fingerprints':len(values),'motion_vectors':len(values)*6,'decision_mismatches':0,
            'max_score_error':float(np.max(abs(actual[finite,0]-expected[finite]))) if finite.any() else 0.}


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--artifacts',type=Path,default=ROOT/'research/kuka/artifacts')
    args=parser.parse_args()
    saved=joblib.load(args.artifacts/'models.joblib')
    reports={}
    with np.load(args.artifacts/'features.npz',allow_pickle=False) as data:
        for variant,rate in enumerate(saved['manifest']['rates']):
            bundle=saved['models'][rate]
            header=render_header(bundle)
            x,q=data['values'][:,variant].copy(),data['quality'][:,variant].copy()
            # Test complete data, each single-sensor loss, and loss of two sensors.
            cases,qualities=[x],[q]
            for groups in [(0,),(1,),(2,),(0,1)]:
                damaged,flags=x.copy(),q.copy()
                for group in groups:
                    damaged[:,:,GROUPS[group]]=np.nan; flags[:,:,group]=0
                cases.append(damaged);qualities.append(flags)
            reports[rate]=verify_header(header,bundle,np.concatenate(cases),np.concatenate(qualities))
            path=args.artifacts/f'kuka_model_{rate}.h'
            path.write_text(header)
            reports[rate]['header_sha256']=hashlib.sha256(path.read_bytes()).hexdigest()
    # Embedded replay includes a small fixed selection of held-out fingerprints.
    records=saved['manifest']['records']
    healthy_ids={row['record_id'] for row in records if row['sample_rates_hz'][0]>20000}
    late_ids={row['record_id'] for row in records if row['month']=='2023-10'}
    test_ids=[name for name in saved['splits']['healthy_test'] if name in healthy_ids][:2]+[name for name in saved['splits']['event_test'] if name in late_ids][:2]
    if len(test_ids)!=4:
        raise ValueError('four suitable held-out replay fingerprints are required')
    selected=[next(i for i,r in enumerate(records) if r['record_id']==name) for name in test_ids]
    with np.load(args.artifacts/'features.npz',allow_pickle=False) as data:
        fixtures='#pragma once\n'+declaration('kReplayFeatures',data['values'][selected,2].astype(np.float32))
        fixtures+=declaration('kReplayQuality',data['quality'][selected,2])
    (args.artifacts/'replay_cases.h').write_text(fixtures)
    report={'model':NAME,'scope':'Host C++ parity on identical feature inputs. No raw-DSP, hardware latency, energy or physical fault validation.',
            'variants':reports,'replay_record_ids':test_ids,'model_joblib_sha256':hashlib.sha256((args.artifacts/'models.joblib').read_bytes()).hexdigest()}
    (args.artifacts/'export_report.json').write_text(json.dumps(report,indent=2)+'\n')
    print(json.dumps(report,indent=2))


if __name__=='__main__':
    main()
