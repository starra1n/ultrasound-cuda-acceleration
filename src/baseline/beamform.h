#pragma once
#include <vector>
#include "params.h"

// Beamform bandpass-filtered RF data arranged as [tx][rx][sample].
void run_beamform(
    const std::vector<std::vector<std::vector<float>>>& rf,
    const BFParams& p,
    const char* beamfile);
