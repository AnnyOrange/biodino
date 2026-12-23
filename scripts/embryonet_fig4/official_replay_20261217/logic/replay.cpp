#include "EmbryoLogic.h"
#include <fstream>
#include <iostream>
int main(int argc, char **argv) {
 if (argc!=2) return 1;
 nlohmann::json conf;
 std::ifstream(argv[1]) >> conf;
 auto cfg=conf.at("Algorithm").at("logic");
 cfg["classes"]=conf.at("classes");
 std::map<int,std::vector<FrameShot>> wells;
 int well,frame,track,out;
 while(std::cin>>well>>frame>>track>>out) {
  if(frame<1 || frame>450 || out<0 || out>2) return 2;
  auto &frames=wells[well];
  frames.resize(450);
  EmbryoData x{};
  x.trackID=track; x.classID=out; x.severity=100;
  // feed() uses only argmax; the input here is the official 8-view argmax.
  x.classificationResult.assign(4,0);
  x.classificationResult.at(out)=1;
  frames[frame-1].embryoDatas.push_back(x);
 }
 for(auto &w:wells) {
  EmbryoLogic logic(cfg);
  unsigned int t=0;
  for(auto &f:w.second) {
   f.frameId=t++;
   logic.feed(f);
  }
  for(const auto &f:logic.getFilteredDataByModels())
   for(const auto &e:f.embryoDatas)
    std::cout<<w.first<<" "<<f.frameId+1<<" "<<e.trackID<<" "<<e.classID<<"\n";
 }
}
