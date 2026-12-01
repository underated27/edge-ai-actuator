// Exercise the real sketch, replacing only peripheral I/O with test doubles.
#define ACTUATOR_LIVE_HARDWARE
#include "actuator_monitor.ino"
#include <cassert>
#include <iostream>
#include <string>

void normalRunning() {
    motorOn=true; motorAt=0; fakeNow=10000;
    referenceOK=true; capturingReference=false;
    referenceVibration=0.1f; referenceCurrent=0.2f;
    vibrationRMS=0.1f; currentA=0.2f; temperatureC=30.0f;
    unavailable(RISK_WAIT);
}

void window(bool valid=true) {
    fakeNow+=1000;
    adcCount=vibCount=100;
    voltsSum=100*(1.25+0.2*ADC_VOLTS_PER_AMP);
    vibrationSquares=100*0.01;
    adcBad=accelBad=accelClipped=false;
    tempOK=valid;
    reportSensors();
}

const char* expectedHealth(const char* narrow,const char* wide) {
    return actuator_hardware::kLcdColumns==20?wide:narrow;
}

void screen(const char* title) {
    showLCD();
    std::cout<<title<<"\n|"<<lcd.rows[0]<<"|\n|"<<lcd.rows[1]<<"|\n";
}

int main(int argc,char** argv) {
    assert(argc==2);
    const std::string test=argv[1];
    setup();
    if(test=="boot") {
        assert(calibrated && !motorOn);
        assert(fakePins[PWMA]==LOW && fakePins[STBY]==LOW);
        assert(lcd.columns==actuator_hardware::kLcdColumns && !lcd.overflow);
        assert(lcd.rows[0].find(expectedHealth("H:NA R:WAIT","Health:NA Risk:WAIT"))==0);
        assert(lcd.rows[1].find("RUL:STOPPED")==0);
    } else if(test=="acquisition") {
        fakeNow+=1000; updateTemperature();
        assert(tempOK && temperatureC==fakeTemperature);
        fakeTemperature=DEVICE_DISCONNECTED_C; fakeNow+=1000; updateTemperature();
        assert(!tempOK && std::isnan(temperatureC));
        resetWindow(); sampleAt=fakeNow; fakeNow+=10; sampleSensors();
        assert(adcCount==1 && vibCount==1);
        assert(accelerationZ==fakeAccelZ);
        fakeAccelX=39; fakeNow+=10; sampleSensors();
        assert(accelClipped && vibCount==1);
    } else if(test=="risk") {
        normalRunning(); assess(true,true);
        assert(healthIndex==100 && risk==RISK_LOW);
        currentA=2.0f; scoreReady=false; assess(true,true);
        assert(healthIndex==0 && risk==RISK_HIGH);
        currentA=0.2f; temperatureC=45; scoreReady=false; assess(true,true);
        assert(healthIndex==60 && risk==RISK_MEDIUM);
        temperatureC=30; currentA=-0.2f; scoreReady=false; assess(true,true);
        assert(healthIndex==100 && risk==RISK_LOW);
        assess(true,false); assert(healthIndex<0 && risk==RISK_WAIT);
        showLCD(); assert(lcd.rows[0].find(expectedHealth("H:NA R:WAIT","Health:NA Risk:WAIT"))==0);
    } else if(test=="reference") {
        startMotor(); fakeNow+=4000; captureReference();
        temperatureC=30;
        for(int i=0;i<7;++i) window();
        assert(!referenceOK && referenceCount==7);
        window(false); assert(referenceCount==0 && capturingReference);
        for(int i=0;i<8;++i) window();
        assert(referenceOK && !capturingReference && healthIndex>=0);
        assert(std::fabs(referenceCurrent-0.2)<1e-5);
        stopMotor(); assert(!trendStarted && !motorOn);
    } else if(test=="trend") {
        normalRunning();
        for(int minute=0;minute<5;++minute) {
            fakeNow=10000+minute*60000;
            filteredScore=minute*0.01f; healthIndex=100-minute; risk=RISK_LOW;
            updateTrend();
        }
        assert(trendStarted && trendResult.samples_used==5);
        assert(std::strcmp(trendResult.rul_status,"AVAILABLE")==0);
        assert(std::fabs(trendResult.rul_cycles-76.0)<1e-4);
        showLCD();
        assert(lcd.rows[0].find(expectedHealth("H: 96.0% R:LOW","Health:96% Risk:LOW"))==0);
        assert(lcd.rows[1].find("RUL~76.0 min")==0);
        fakeNow+=30000; updateTrend(); assert(trendResult.samples_used==5);
        showLCD(); assert(lcd.rows[1].find("RUL~75.5 min")==0);
        unavailable(RISK_SENSOR_FAULT); showLCD();
        assert(!trendStarted && lcd.rows[0].find(expectedHealth("H:NA R:FAULT","Health:NA Risk:FAULT"))==0);
        assert(lcd.rows[1].find("RUL:SENSOR FAULT")==0);
        filteredScore=0; healthIndex=100; risk=RISK_LOW; updateTrend();
        assert(trendResult.samples_used==1);
        showLCD(); assert(lcd.rows[1].find("RUL:NEED HISTORY")==0);
    } else if(test=="timing") {
        normalRunning();
        for(int minute=0;minute<5;++minute) {
            fakeNow=10000+minute*90000;
            filteredScore=minute*0.015f; healthIndex=100;
            updateTrend();
        }
        assert(std::fabs(trendMinutes-6.0)<1e-10);
        assert(std::fabs(trendResult.rul_cycles-74.0)<1e-4);
        // millis rollover must not create a backwards trend timestamp.
        resetTrend(); fakeNow=UINT32_MAX-30000; filteredScore=0; updateTrend();
        fakeNow=29999; filteredScore=0.01f; updateTrend();
        assert(std::fabs(trendMinutes-1.0)<1e-10);
    } else if(test=="current_fault") {
        normalRunning(); calibrated=true; zeroVolts=1.25f; reportAt=fakeNow;
        window(); assert(currentOK && risk==RISK_LOW);
        fakeNow+=1000; adcCount=vibCount=100;
        voltsSum=250; vibrationSquares=1; adcBad=true;
        reportSensors(); assert(!currentOK && healthIndex<0 && !trendStarted);
        assert(lcd.rows[1].find("RUL:SENSOR FAULT")==0);
    } else if(test=="dataset" || test=="dataset_fault") {
        normalRunning(); calibrated=true; zeroVolts=1.25f; reportAt=fakeNow;
        Serial.input="j"; commands(); assert(datasetOutputEnabled && motorOn);
        Serial.output.str(""); Serial.output.clear();
        window(test=="dataset");
        std::string output=Serial.output.str();
        std::size_t start=output.find("{\"record_type\":\"motor5v_window\"");
        assert(start!=std::string::npos);
        std::cout<<output.substr(start,output.find('\n',start)-start)<<'\n';
        Serial.input="q"; commands(); assert(!datasetOutputEnabled && motorOn);
    } else if(test=="lcd_screens") {
        screen("BOOT / MOTOR STOPPED");
        normalRunning(); referenceOK=false; screen("RUNNING / REFERENCE NEEDED");
        capturingReference=true; referenceCount=3; screen("CAPTURING REFERENCE");
        capturingReference=false; referenceOK=true; assess(true,true); updateTrend();
        screen("NORMAL / COLLECTING HISTORY");
        trendResult.rul_status="FLAT_TREND"; screen("STABLE HEALTH");
        filteredScore=0.35f; healthIndex=65; risk=RISK_MEDIUM;
        trendResult.rul_status="AVAILABLE"; trendResult.rul_cycles=12.3;
        screen("DECLINING HEALTH / EXAMPLE PROJECTION");
        filteredScore=0.7f; healthIndex=30; risk=RISK_HIGH; screen("HIGH RISK");
        filteredScore=0.9f; healthIndex=10; screen("HEALTH THRESHOLD REACHED");
        unavailable(RISK_SENSOR_FAULT); screen("SENSOR FAULT");
    } else if(test=="lcd_messages") {
        char line[21];
        const char* statuses[]={"INSUFFICIENT_DATA","FLAT_TREND","IMPROVING_TREND",
                               "LOW_CONFIDENCE","ALREADY_FAILED","UNAVAILABLE"};
        actuator_firmware::Assessment result={};
        for(const char* status:statuses) {
            result.rul_status=status;
            actuator_lcd::rul(line,sizeof(line),result,0,"min");
            assert(std::strlen(line)<=16);
        }
        result.rul_status="AVAILABLE";
        for(double value:{0.0,12.3,9999.99,99999.0,1000000.0}) {
            result.rul_cycles=value; actuator_lcd::rul(line,sizeof(line),result,0,"min");
            assert(std::strlen(line)<=16);
        }
        normalRunning(); filteredScore=0.9f; healthIndex=10; risk=RISK_HIGH; showLCD();
        assert(lcd.rows[1].find("RUL~0.0 min")==0);
        assert(lcd.rows[0].find(expectedHealth("H: 10.0% R:HIGH","Health:10% Risk:HIGH"))==0);
        filteredScore=0.7f; healthIndex=30; showLCD();
        assert(lcd.rows[0].find(expectedHealth("H: 30.0% R:HIGH","Health:30% Risk:HIGH"))==0);
    } else return 2;
    assert(!lcd.overflow);
    std::cout<<test<<": passed ("<<lcd.columns<<"x2)\n";
}
