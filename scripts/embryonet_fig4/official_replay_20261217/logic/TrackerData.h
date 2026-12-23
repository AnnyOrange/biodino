// Stand-alone build of the upstream class-state logic. The two geometry
// types below are only copied as opaque data, never read by EmbryoLogic.
#pragma once
#include <algorithm>
#include <map>
#include <string>
#include <vector>
namespace CVUtils { struct BBoxf { float x,y,w,h; }; }
namespace cv { struct Size { int width,height; }; }
