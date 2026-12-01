#pragma once
#include <string>
class hd44780_I2Cexp {public:
 std::string rows[2]; int columns=0,row=0; bool overflow=false;
 int begin(int cols,int count){columns=cols;overflow=count!=2;rows[0]=rows[1]=std::string(cols,' ');return 0;}
 void backlight(){} void setCursor(int col,int r){row=r;if(col!=0||r<0||r>1)overflow=true;}
 void print(const char* s){if(row<0||row>1){overflow=true;return;}
  std::string text(s); if(text.size()!=static_cast<unsigned>(columns))overflow=true;
  rows[row]=text;
 }
};
