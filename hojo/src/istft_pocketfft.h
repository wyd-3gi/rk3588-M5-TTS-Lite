#pragma once
#include <memory>
#include <vector>
struct PocketIstft {
 struct Impl;
 std::unique_ptr<Impl> impl;
 PocketIstft();
 ~PocketIstft();
 std::vector<float> run(const std::vector<float>& magnitude,const std::vector<float>& phase);
 std::vector<float> crop(const std::vector<float>& magnitude, const std::vector<float>& phase, int begin, int end);
};
