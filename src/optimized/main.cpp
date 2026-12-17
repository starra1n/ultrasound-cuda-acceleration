#include <iostream>
#include <fstream>
#include <vector>

#include "params.h"
#include "bandpass.h"
#include "beamform.h"
#include "scan_convert.h"

using namespace std;

// Load RF samples into a float cube without amplitude normalization.
static vector<vector<vector<float>>> load_rf_cube(
    const char* filename,
    const BFParams& p)
{
    int Nchan   = p.Nchan;
    int Nsample = p.Nsample;
    int bps     = p.bytes_per_sample;

    vector<vector<vector<float>>> rf(
        Nchan, vector<vector<float>>(Nchan, vector<float>(Nsample, 0.0f))
    );

    ifstream fin(filename, ios::binary | ios::ate);
    if (!fin) {
        cerr << "[RF] Cannot open " << filename << endl;
        exit(1);
    }

    streamsize fsize = fin.tellg();
    fin.seekg(0);

    long long expected = (long long)Nchan * Nchan * Nsample * bps;
    if (fsize != expected) {
        cerr << "[RF] File size mismatch: got " << fsize
             << ", expected " << expected << endl;
        // Report the mismatch but continue loading the file.
    }

    cout << "[RF] Reading " << filename
         << " as " << (bps == 2 ? "int16" : "float")
         << " RF data...\n";

    if (bps == 2) {
        vector<short> tmp(Nsample);
        for (int tx = 0; tx < Nchan; ++tx) {
            for (int rx = 0; rx < Nchan; ++rx) {
                fin.read((char*)tmp.data(), Nsample * sizeof(short));
                for (int i = 0; i < Nsample; ++i)
                    rf[tx][rx][i] = (float)tmp[i];
            }
        }
    }else if (bps == 4) {
        vector<int32_t> tmp(Nsample);
        for (int tx = 0; tx < Nchan; ++tx) {
            for (int rx = 0; rx < Nchan; ++rx) {
                fin.read((char*)tmp.data(), Nsample * sizeof(int32_t));
                for (int i = 0; i < Nsample; ++i)
                    rf[tx][rx][i] = (float)tmp[i];   // Convert int32 samples to float.
            }
        }
    }else {
        cerr << "[RF] Unsupported bytes_per_sample = " << bps << endl;
        exit(1);
    }

    fin.close();
    return rf;
}

int main(int argc, char** argv)
{
    if (argc != 5) {
        cout << "Usage: ultrasound input.dat params.txt beamout.dat output.png\n";
        return -1;
    }

    const char* rf_file   = argv[1];
    const char* txt_file  = argv[2];
    const char* beam_file = argv[3];
    const char* png_file  = argv[4];

    // Load reconstruction parameters.
    BFParams p = load_params(txt_file);

    // Load RF data and convert integer samples to float.
    auto rf = load_rf_cube(rf_file, p);

    // Apply the configured bandpass filter.
    cout << "[Main] Applying 41-tap bandpass...\n";
    bandpass_apply_all(rf, p.Nchan, p.Nsample,
                   p.fs,                 // MHz
                   p.has_bp,
                   p.bp_low,            // MHz
                   p.bp_high);

    // Form the focused beams.
    run_beamform(rf, p, beam_file);

    // Convert the beams to a scan-converted B-mode image.
    run_scan_conversion(beam_file, p, png_file);

    cout << "All done." << endl;
    return 0;
}
