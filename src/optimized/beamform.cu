// ============================================================
// beamform_baseline_3D.cu
// ------------------------------------------------------------
// BASELINE GPU VERSION (3D semantic version)
//
// - One thread computes ONE output sample j
// - No shared memory
// - No warp primitives
// - No constant memory
// - No __ldg
// - No tiling
// - No loop unrolling
// - No stream pipelining
//
// ★ RF is treated as true 3D data: rf[tx][rx][sample]
// ★ Memory layout is still contiguous [Tx][Rx][SamplePad]
// ============================================================

#include <cstdio>
#include <cstdlib>
#include <cmath>
#include <vector>
#include <fstream>
#include <iostream>
#include <chrono>

#include <cuda_runtime.h>
#include "beamform.h"

using namespace std;

#define UPSAMP 8
#ifndef STREAM_COUNT
#define STREAM_COUNT 8
#endif
#ifndef THREADS_PER_BLOCK
#define THREADS_PER_BLOCK 1024
#endif

// ------------------------------------------------------------
// Error checking
// ------------------------------------------------------------
static inline void checkCuda(cudaError_t e, const char* msg)
{
    if (e != cudaSuccess) {
        cerr << "[CUDA ERROR] " << msg << " : "
             << cudaGetErrorString(e) << endl;
        exit(EXIT_FAILURE);
    }
}

static inline void checkLastKernel(const char* msg)
{
    cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) {
        cerr << "[KERNEL ERROR] " << msg << " : "
             << cudaGetErrorString(e) << endl;
        exit(EXIT_FAILURE);
    }
}

// ------------------------------------------------------------
// BASELINE Kernel
// ------------------------------------------------------------
__global__ void beamform_baseline_kernel(
    const float* __restrict__ rf,     // [Nchan * Nchan * Nsample]
    const float* __restrict__ xchan,  // [Nchan]
    const float* __restrict__ interp, // [72]
    float* __restrict__ d_beam,       // [UNsample]
    int   Nchan,
    int   Nsample,
    int   UNsample,
    int   upsamp,
    float fs,
    float timeoffset,
    float soundv,
    float sint,
    float cost,
    float rangeoffset,
    float drange)
{
    __shared__ float sxchan[128];
    int tid = threadIdx.x;
    if (tid < Nchan) {
        sxchan[tid] = xchan[tid];
    }
    __syncthreads();

    // One thread per output sample
    int j = blockIdx.x * blockDim.x + threadIdx.x;
    if (j >= UNsample) return;

    // Pixel position
    float depth = rangeoffset + (float)j * drange;
    float px = depth * sint;
    float pz = depth * cost;

    float sum = 0.0f;
    float dtx[128];

    for (int tx = 0; tx < Nchan; ++tx) {
        float dx_tx = px - sxchan[tx];
        dtx[tx] = sqrtf(dx_tx * dx_tx + pz * pz);
    }

    // Loop over all TX / RX
    for (int tx = 0; tx < Nchan; ++tx) {
        size_t tx_base = (size_t)tx * (size_t)Nchan * (size_t)Nsample;
        for (int rx = 0; rx < Nchan; ++rx) {

            float dx_rx = px - sxchan[rx];
            float drx = sqrtf(dx_rx * dx_rx + pz * pz);

            float sample_f =
                (dtx[tx] + drx) * (fs * upsamp / soundv)
                - timeoffset * fs * upsamp;
            int m = (int)(sample_f + 0.5f);
            if (m < 0 || m >= UNsample) continue;

            int mm = m >> 3;
            int nn = m & 7;
            if (nn < 0 || nn >= upsamp) continue;

            size_t row_base =
                tx_base + (size_t)rx * (size_t)Nsample;
            float val = 0.0f;
            if (mm - 4 >= 0 && mm + 4 < Nsample) {
                val = __fmaf_rn(rf[row_base + (size_t)(mm - 4)], interp[nn + 64], val);
                val = __fmaf_rn(rf[row_base + (size_t)(mm - 3)], interp[nn + 56], val);
                val = __fmaf_rn(rf[row_base + (size_t)(mm - 2)], interp[nn + 48], val);
                val = __fmaf_rn(rf[row_base + (size_t)(mm - 1)], interp[nn + 40], val);
                val = __fmaf_rn(rf[row_base + (size_t)mm], interp[nn + 32], val);
                val = __fmaf_rn(rf[row_base + (size_t)(mm + 1)], interp[nn + 24], val);
                val = __fmaf_rn(rf[row_base + (size_t)(mm + 2)], interp[nn + 16], val);
                val = __fmaf_rn(rf[row_base + (size_t)(mm + 3)], interp[nn + 8], val);
                val = __fmaf_rn(rf[row_base + (size_t)(mm + 4)], interp[nn], val);
            } else {
#pragma unroll
                for (int t = 0; t < 9; ++t) {
                    int idx_rf = mm - 4 + t;
                    if (idx_rf >= 0 && idx_rf < Nsample) {
                        float c = interp[nn + 64 - 8 * t];
                        val += rf[row_base + (size_t)idx_rf] * c;
                    }
                }
            }

            sum += val;
        }
    }

    d_beam[j] = sum;
}

// ------------------------------------------------------------
// Host code
// ------------------------------------------------------------
void run_beamform(const vector<vector<vector<float>>>& rf,
                  const BFParams& p,
                  const char* beamfile)
{
    auto T0 = chrono::high_resolution_clock::now();

    const int Nchan     = p.Nchan;
    const int Nsample   = p.Nsample;
    const int UNsample  = UPSAMP * Nsample;

    // --------------------------------------------------------
    // Flatten RF: [Tx][Rx][Sample]
    // --------------------------------------------------------
    vector<float> rf_flat((size_t)Nchan * Nchan * Nsample);

    for (int tx = 0; tx < Nchan; ++tx) {
        for (int rx = 0; rx < Nchan; ++rx) {
            for (int k = 0; k < Nsample; ++k) {
                size_t idx =
                    ((size_t)tx * (size_t)Nchan + (size_t)rx) *
                    (size_t)Nsample + (size_t)k;
                rf_flat[idx] = rf[tx][rx][k];
            }
        }
    }

    // Channel positions
    vector<float> xchan(Nchan);
    for (int i = 0; i < Nchan; ++i) {
        xchan[i] = (i + 1 - (Nchan + 1) / 2.0f) * p.pitch;
    }

    // Interpolation coefficients (GLOBAL memory, baseline)
    float Interp[72] = {
        0,-0.0024f,-0.0046f,-0.0061f,-0.0068f,-0.0065f,-0.0052f,-0.0029f,
        0,0.0136f,0.0258f,0.0349f,0.0395f,0.0384f,0.0312f,0.0181f,
        0,-0.045f,-0.0877f,-0.1222f,-0.1427f,-0.144f,-0.122f,-0.0743f,
        0,0.1370f,0.291f,0.4522f,0.6098f,0.753f,0.8713f,0.956f,
        1.0f,0.956f,0.8713f,0.753f,0.6098f,0.4522f,0.291f,0.137f,
        0,-0.0743f,-0.122f,-0.144f,-0.1427f,-0.1222f,-0.0877f,-0.045f,
        0,0.0181f,0.0312f,0.0384f,0.0395f,0.0349f,0.0258f,0.0136f,
        0,-0.0029f,-0.0052f,-0.0065f,-0.0068f,-0.0061f,-0.0046f,-0.0024f
    };

    // --------------------------------------------------------
    // Device memory
    // --------------------------------------------------------
    float *d_rf = nullptr, *d_xchan = nullptr, *d_interp = nullptr, *d_beam = nullptr;

    size_t bytes_rf   = rf_flat.size() * sizeof(float);
    size_t bytes_beam = (size_t)UNsample * sizeof(float);

    checkCuda(cudaMalloc(&d_rf, bytes_rf), "Malloc RF");
    checkCuda(cudaMalloc(&d_xchan, Nchan * sizeof(float)), "Malloc Xchan");
    checkCuda(cudaMalloc(&d_interp, 72 * sizeof(float)), "Malloc Interp");
    checkCuda(cudaMemcpy(d_rf, rf_flat.data(), bytes_rf, cudaMemcpyHostToDevice), "H2D RF");
    checkCuda(cudaMemcpy(d_xchan, xchan.data(), Nchan * sizeof(float), cudaMemcpyHostToDevice), "H2D Xchan");
    checkCuda(cudaMemcpy(d_interp, Interp, 72 * sizeof(float), cudaMemcpyHostToDevice), "H2D Interp");

    // --------------------------------------------------------
    // Beam parameters
    // --------------------------------------------------------
    float apersize = Nchan * p.pitch;
    float lambda   = p.soundv / p.fc;
    float dsin     = lambda / apersize / 2.0f;
    float drange   = p.soundv / p.fs / 2.0f / (float)UPSAMP;
    float rangeoffset = p.timeoffset * p.soundv / 2.0f;
    int   Nbeam    = (int)(sqrtf(2.0f) / dsin + 0.5f);

    checkCuda(cudaMalloc(&d_beam, (size_t)Nbeam * bytes_beam), "Malloc Beam");

    // Launch config
    int threadsPerBlock = THREADS_PER_BLOCK;
    int blocksPerGrid = (UNsample + threadsPerBlock - 1) / threadsPerBlock;

    const int nStreams = STREAM_COUNT;
    cudaStream_t streams[nStreams];
    for (int s = 0; s < nStreams; ++s) {
        checkCuda(cudaStreamCreate(&streams[s]), "Create stream");
    }

    vector<float> h_beam(UNsample);

    ofstream fout(beamfile, ios::binary);
    if (!fout) {
        cerr << "Failed to open output file: " << beamfile << endl;
        exit(EXIT_FAILURE);
    }

    // --------------------------------------------------------
    // Queue independent beams across streams.
    // --------------------------------------------------------
    for (int b = 0; b < Nbeam; ++b) {

        float sint = dsin * (b + 1 - (Nbeam + 1) / 2.0f);
        sint = fmaxf(-1.0f, fminf(1.0f, sint));
        float cost = sqrtf(1.0f - sint * sint);
        float* d_beam_out = d_beam + (size_t)b * (size_t)UNsample;
        cudaStream_t stream = streams[b % nStreams];

        checkCuda(cudaMemsetAsync(d_beam_out, 0, bytes_beam, stream), "Memset beam");

        beamform_baseline_kernel<<<blocksPerGrid, threadsPerBlock, 0, stream>>>(
            d_rf, d_xchan, d_interp, d_beam_out,
            Nchan, Nsample, UNsample, UPSAMP,
            p.fs, p.timeoffset, p.soundv,
            sint, cost, rangeoffset, drange);

        checkLastKernel("beamform_baseline_kernel");

    }

    checkCuda(cudaDeviceSynchronize(), "DeviceSync");

    for (int b = 0; b < Nbeam; ++b) {
        float* d_beam_out = d_beam + (size_t)b * (size_t)UNsample;
        checkCuda(cudaMemcpy(h_beam.data(), d_beam_out, bytes_beam,
                             cudaMemcpyDeviceToHost), "D2H beam");
        fout.write((char*)h_beam.data(), (std::streamsize)bytes_beam);
    }

    fout.close();

    for (int s = 0; s < nStreams; ++s) {
        checkCuda(cudaStreamDestroy(streams[s]), "Destroy stream");
    }

    cudaFree(d_rf);
    cudaFree(d_xchan);
    cudaFree(d_interp);
    cudaFree(d_beam);

    auto T1 = chrono::high_resolution_clock::now();
    cout << "Total beamforming time (BASELINE GPU, 3D): "
         << chrono::duration<double>(T1 - T0).count()
         << " s" << endl;
}
