#include "istft_pocketfft.h"
#define POCKETFFT_CACHE_SIZE 16
#include "pocketfft/pocketfft_hdronly.h"
#include <algorithm>
#include <cmath>
#include <complex>
#include <stdexcept>

std::vector<float> PocketIstft::crop(const std::vector<float>& magnitude,
                                    const std::vector<float>& phase,
                                    int begin, int end) {
    constexpr int bins = 961, fft = 1920, hop = 480, trim = 720, block = 16;
    const int frames = magnitude.size() / bins;
    if (magnitude.size() != phase.size() || magnitude.size() % bins ||
        begin < 0 || begin >= end || end > frames)
        throw std::runtime_error("Invalid spectrum crop");
    const int left = begin * hop + trim, right = end * hop + trim;
    const int first = std::max(0, (left - fft + hop) / hop);
    const int stop = std::min(frames, (right + hop - 1) / hop);
    const auto window = [] {
        std::vector<double> values(fft);
        for (int j = 0; j < fft; ++j)
            values[j] = .5 - .5 * std::cos(2 * 3.14159265358979323846 * j / fft);
        return values;
    };
    static const auto hann = window();
    std::vector<double> values(right-left), energy(right-left), time(block*fft);
    std::vector<std::complex<double>> spectrum(block*bins);
    for (int base = first; base < stop; base += block) {
        const int batch = std::min(block, stop-base);
        int bad = 0;
        #pragma omp parallel for num_threads(4) reduction(|:bad)
        for (int m = 0; m < batch; ++m) {
            for (int b = 0; b < bins; ++b) {
                const size_t at = size_t(b)*frames + base + m;
                const float v = std::min(100.f, std::max(1e-12f, magnitude[at]));
                const float a = phase[at];
                if (!std::isfinite(v) || !std::isfinite(a)) bad = 1;
                spectrum[size_t(m)*bins+b] = {v*std::cos(a), v*std::sin(a)};
            }
        }
        if (bad) throw std::runtime_error("Non-finite spectrum");
        pocketfft::c2r({size_t(batch),fft}, {bins*sizeof(std::complex<double>),sizeof(std::complex<double>)},
                      {fft*sizeof(double),sizeof(double)}, size_t(1), false,
                      spectrum.data(), time.data(), 1., 4);
        for (int m = 0; m < batch; ++m) {
            const int pos = (base+m)*hop;
            for (int j = std::max(0,left-pos); j < std::min(fft,right-pos); ++j) {
                values[pos+j-left] += time[size_t(m)*fft+j]/fft*hann[j];
                energy[pos+j-left] += hann[j]*hann[j];
            }
        }
    }
    std::vector<float> out(values.size());
    for (size_t i = 0; i < out.size(); ++i) out[i] = values[i]/std::max(energy[i],1e-11);
    return out;
}
