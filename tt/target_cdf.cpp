// SPDX-License-Identifier: MIT
// Host-side sampling for the P150 target. Each BF16 word addresses a table
// measured on the device, including the target softcap and its saturation.
#include <cstddef>
#include <cstdint>
#include <cmath>

extern "C" int first_max(const uint16_t* words, const float* score,
                         int rows, int pitch, int width, int* output) {
    if (!words || !score || !output || rows < 1 || rows > 32 ||
            width < 1 || width > 1048576 || pitch < width || pitch > 1048576)
        return -1;
    for (int r = 0; r < rows; ++r) {
        const auto* x = words + static_cast<size_t>(r) * pitch;
        int idx = 0;
        float best = score[x[0]];
        for (int j = 1; j < width; ++j) {
            float v = score[x[j]];
            if (v > best) { best = v; idx = j; }
        }
        output[r] = idx;
    }
    return 0;
}

extern "C" int categorical(const uint16_t* x, const double* mass,
                           int width, double u) {
    // At most 32 KiB of stack. Store block masses to keep the second
    // pass short. No raw logits, probabilities or per-row RNG state are
    // stored beyond this call.
    if (!x || !mass || width < 1 || width > 1048576 || !(u >= 0. && u < 1.))
        return -1;
    constexpr int block = 256;
    double sums[1048576 / block];
    double all = 0.;
    const int blocks = (width + block - 1) / block;
    for (int b = 0; b < blocks; ++b) {
        double a=0, c=0, d=0, e=0;
        const int hi = (b+1)*block < width ? (b+1)*block : width;
        int i = b*block;
        for (; i+3 < hi; i+=4) {
            a+=mass[x[i]];
            c+=mass[x[i+1]];
            d+=mass[x[i+2]];
            e+=mass[x[i+3]];
        }
        double subtotal = (a+c)+(d+e);
        for (; i < hi; ++i) subtotal+=mass[x[i]];
        sums[b] = all += subtotal;
    }
    if (!std::isfinite(all) || !(all > 0.)) return -1;
    const double point = u * all;
    int b = 0;
    while (b+1 < blocks && point >= sums[b]) ++b;
    const double rest = point - (b ? sums[b-1] : 0.);
    const int hi = (b+1)*block < width ? (b+1)*block : width;
    double prefix = 0.;
    for (int j = b*block; j < hi; ++j) {
        prefix += mass[x[j]];
        if (rest < prefix) return j;
    }
    // A final multiply or prefix sum can round to its upper endpoint.
    return hi - 1;
}

// Sample from the maximal coupling of a full target and a two-point
// proposal. The proposal draw has already been consumed. This draw uses
// independent randomness. If it rejects, rescale the unused part of the
// interval and invert the residual CDF. All normalizers use doubles.
extern "C" int coupled(const uint16_t* x, const double* mass, int width,
                       double u, int a, int b, double qa, int token) {
    if (!x || !mass || width < 2 || width > 1048576 ||
        !(u >= 0. && u < 1.) || !(qa > 0. && qa <= 1.) ||
        a < 0 || a >= width || b < 0 || b >= width || a == b ||
        (token != a && token != b) || (token == b && qa == 1.))
        return -1;
    constexpr int block = 256;
    double sums[1048576/block];
    const int blocks=(width + block-1)/block;
    double all=0.;
    for (int k=0;k<blocks;++k) {
        const int hi=(k+1)*block<width ? (k+1)*block : width;
        int i=k*block;
        double v=0.,w=0.,s=0.,t=0.;
        for (;i+3 < hi;i+=4) {
            v+=mass[x[i]];
            w+=mass[x[i+1]];
            s+=mass[x[i+2]];
            t+=mass[x[i+3]];
        }
        double total=(v+w)+(s+t);
        for (;i<hi;++i) total+=mass[x[i]];
        sums[k]=total;
        all+=total;
    }
    if (!std::isfinite(all) || !(all>0.)) return -1;
    const double beta=mass[x[token]] / ((token==a ? qa : (1.-qa))*all);
    if (u < beta) return token;
    // Rebuild just the one or two relevant blocks. Subtracting two very
    // large nearly equal masses would destroy extremely small residuals.
    const double wa=(token==a) ? 0. : std::fmax(mass[x[a]]-qa*all,0.);
    const double wb=(token==b) ? 0. : std::fmax(mass[x[b]]-(1.-qa)*all,0.);
    auto residual=[&](int i) { return i==a?wa:(i==b?wb:mass[x[i]]); };
    double sum=0.;
    for (int k=0;k<blocks;++k) {
        if (k==a/block || k==b/block) {
            double total=0.;
            for (int i=k*block;i<width && i<(k+1)*block;++i) total+=residual(i);
            sums[k]=total;
        }
        sum+=sums[k];
    }
    if (!(sum>0.)) return -1;
    double point=(u-beta)/(1.-beta)*sum;
    if (point>=sum) point=std::nextafter(sum,0.);
    int last=-1;
    double prefix=0.;
    for (int k=0;k<blocks;++k) {
        if (sums[k]>0.) last=k;
        if (point < prefix+sums[k]) {
            int backup=-1;
            for (int i=k*block;i<width && i<(k+1)*block;++i) {
                const double amount=residual(i);
                if (amount>0.) backup=i;
                prefix+=amount;
                if (point<prefix) return i;
            }
            return backup;
        }
        prefix+=sums[k];
    }
    for (int i=width-1;i>=0 && i>=last*block;--i) {
        if (residual(i)>0.) return i;
    }
    return -1;
}
