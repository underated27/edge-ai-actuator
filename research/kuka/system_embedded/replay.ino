#include <Arduino.h>
#include "../artifacts/diagnosis_forecast/system_model.h"
#include "../artifacts/diagnosis_forecast/forecast_replay.h"
#include "../artifacts/replay_cases.h"

void setup() {
  Serial.begin(115200); delay(500);
  Serial.println("EDGE AI ACTUATOR: recorded supported-state and degradation-proxy replay");
  Serial.println("State codes: 0=healthy-reference phase, 1=post-crash phase, -1=unavailable, -2=unknown, -3=ambiguous");
  for(unsigned record=0;record<4;++record) {
    float values[6][57],quality[6][3];
    for(unsigned m=0;m<6;++m) {
      for(unsigned f=0;f<57;++f)values[m][f]=kReplayFeatures[record][m][f];
      for(unsigned g=0;g<3;++g)quality[m][g]=kReplayQuality[record][m][g];
    }
    double scores[2],sensors[3];
    const unsigned long started=micros();
    const int state=actuator_system::diagnose(values,quality,scores);
    const double index=actuator_system::condition_index(values,quality,sensors);
    const unsigned long elapsed=micros()-started;
    Serial.print("{\"source\":\"recorded_feature_replay\",\"routine\":");Serial.print(record);
    Serial.print(",\"supported_state_code\":");Serial.print(state);
    Serial.print(",\"derived_condition_index\":");Serial.print(index,8);
    Serial.print(",\"diagnosis_index_us\":");Serial.print(elapsed);Serial.println("}");
  }
  for(unsigned example=0;example<4;++example) {
    const unsigned long started=micros();
    const double point=actuator_system::forecast(kForecastExamples[example]);
    const unsigned long elapsed=micros()-started;
    Serial.print("{\"source\":\"recorded_history_replay\",\"example\":");Serial.print(example);
    Serial.print(",\"horizon_minutes\":150,\"predicted_condition_index\":");Serial.print(point,8);
    Serial.print(",\"forecast_us\":");Serial.print(elapsed);
    Serial.println(",\"physical_rul\":null}");
  }
}
void loop() {delay(1000);}
