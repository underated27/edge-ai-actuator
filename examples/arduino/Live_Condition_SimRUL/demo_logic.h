#ifndef LIVE_CONDITION_SIMRUL_LOGIC_H
#define LIVE_CONDITION_SIMRUL_LOGIC_H
#include <cmath>

namespace demo {
enum Risk { RISK_WAIT, RISK_LOW, RISK_MEDIUM, RISK_HIGH, RISK_FAULT };
inline const char* name(Risk r) {
  switch (r) {
    case RISK_LOW: return "LOW"; case RISK_MEDIUM: return "MED";
    case RISK_HIGH: return "HIGH"; case RISK_FAULT: return "FAULT";
    default: return "WAIT";
  }
}
inline float severity(float value, float warning, float high) {
  if (value <= warning) return 0.4f * std::fmax(value, 0.0f) / warning;
  return std::fmin(1.0f, 0.4f + 0.6f * (value-warning)/(high-warning));
}
struct State {
  Risk risk = RISK_WAIT;
  float filteredScore = 0;
  int condition = -1;
  double damage = 0;
  bool scoreReady = false;
  void unavailable(bool fault) {
    risk = fault ? RISK_FAULT : RISK_WAIT; condition = -1;
    scoreReady = false; filteredScore = 0;
  }
  void observe(float score) {
    if (!std::isfinite(score)) { unavailable(true); return; }
    score = std::fmax(0.0f, std::fmin(1.0f, score));
    filteredScore = scoreReady ? filteredScore + 0.45f*(score-filteredScore) : score;
    scoreReady = true;
    if (risk == RISK_HIGH) {
      if (filteredScore < 0.30f) risk = RISK_LOW;
      else if (filteredScore < 0.80f) risk = RISK_MEDIUM;
    } else if (risk == RISK_MEDIUM) {
      if (filteredScore >= 0.95f) risk = RISK_HIGH;
      else if (filteredScore < 0.30f) risk = RISK_LOW;
    } else {
      risk = filteredScore >= 0.95f ? RISK_HIGH : filteredScore >= 0.40f ? RISK_MEDIUM : RISK_LOW;
    }
    condition = int(std::lround(100.0f*(1.0f-filteredScore)));
  }
  // Illustrative exposure model, not learned or physically calibrated.
  // The displayed SIM-RUL assumes future operation at the LOW-risk rate.
  void advance(double seconds, double nominalLifeMinutes) {
    if (!std::isfinite(seconds) || seconds <= 0 ||
        !std::isfinite(nominalLifeMinutes) || nominalLifeMinutes <= 0) return;
    double multiplier = risk == RISK_HIGH ? 15.0 : risk == RISK_MEDIUM ? 5.0 : risk == RISK_LOW ? 1.0 : 0.0;
    damage = std::fmin(1.0, damage + seconds*multiplier/(nominalLifeMinutes*60.0));
  }
  double remainingMinutes(double nominalLifeMinutes) const {
    return std::fmax(0.0, 1.0-damage)*nominalLifeMinutes;
  }
};
}
#endif
