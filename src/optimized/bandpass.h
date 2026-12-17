#pragma once
#include <vector>

// Apply the default 41-tap bandpass filter.
void apply_fir_bp41(std::vector<float>& x);

// Design and apply a bandpass FIR using the supplied frequencies.
void apply_dynamic_fir(std::vector<float>& x,
                       float fs, float f1, float f2);

// Filter each RF trace in the [tx][rx][sample] cube.
void bandpass_apply_all(
    std::vector<std::vector<std::vector<float>>>& rf,
    int Nchan, int Nsample,
    float fs_MHz,
    bool has_bp, float bp_low_MHz, float bp_high_MHz);

