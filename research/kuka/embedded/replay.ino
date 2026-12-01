#include <Arduino.h>
#include "../artifacts/kuka_model_100.h"
#include "../artifacts/replay_cases.h"

// Offline feature replay only. No motor pins or physical life estimate.
void setup() {
  Serial.begin(115200);
  delay(500);
  Serial.println("KUKA RESEARCH: recorded feature replay, not live sensor diagnosis");
  for (unsigned record=0; record<4; ++record) {
    float values[6][57], quality[6][3];
    for (unsigned m=0;m<6;++m) {
      for (unsigned f=0;f<57;++f) values[m][f]=kReplayFeatures[record][m][f];
      for (unsigned g=0;g<3;++g) quality[m][g]=kReplayQuality[record][m][g];
    }
    const unsigned long started=micros();
    const double score=kuka_model::score_fingerprint(values,quality);
    const unsigned long elapsed=micros()-started;
    Serial.print("{\"source\":\"feature_replay\",\"record\":"); Serial.print(record);
    Serial.print(",\"score\":"); Serial.print(score,8);
    Serial.print(",\"event_phase_prediction\":"); Serial.print(kuka_model::predict(score));
    Serial.print(",\"feature_inference_us\":"); Serial.print(elapsed);
    Serial.println("}");
  }
}
void loop() { delay(1000); }
