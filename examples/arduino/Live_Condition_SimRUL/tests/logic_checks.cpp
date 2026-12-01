#include "demo_logic.h"
#include <cassert>
#include <limits>
#include <iostream>
int main() {
  demo::State s;
  s.advance(60,120); assert(s.damage==0); // WAIT does not invent exposure.
  s.observe(0.1f); assert(s.risk==demo::RISK_LOW);
  s.advance(60,120); assert(std::fabs(s.remainingMinutes(120)-119)<1e-9);
  for(int i=0;i<20;i++) s.observe(1);
  assert(s.risk==demo::RISK_HIGH);
  double before=s.damage;
  s.advance(10,120); assert(std::fabs(s.damage-before-150.0/7200)<1e-9);
  before=s.damage;
  for(int i=0;i<20;i++) s.observe(0);
  assert(s.risk==demo::RISK_LOW && s.damage==before); // Recovery is NOT repair.
  s.observe(std::numeric_limits<float>::quiet_NaN());
  assert(s.risk==demo::RISK_FAULT && s.condition==-1);
  s.advance(100,120); assert(s.damage==before);
  s.unavailable(false); s.advance(100,120); assert(s.damage==before);
  // Hysteresis: MED retained at 0.35, although LOW would not enter MED there.
  demo::State h; h.observe(0.45f);
  for(int i=0;i<30;i++) h.observe(0.35f);
  assert(h.risk==demo::RISK_MEDIUM);
  demo::State low; low.observe(0.35f); assert(low.risk==demo::RISK_LOW);
  for(int i=0;i<30;i++) h.observe(0.2f);
  assert(h.risk==demo::RISK_LOW);
  h.advance(1e9,120); assert(h.damage==1 && h.remainingMinutes(120)==0);
  std::cout << "PASS: hysteresis, risk recovery, non-repair, missing-data freeze, exposure rates, exhaustion\n";
}
