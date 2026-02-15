
#include <cstdint>
#include <cmath>
#include <cstring>
#include <cfloat>
#include <algorithm>
#include <thread>
#include <vector>
#include <functional>

extern "C" {

// ====================== PARALLEL HELPER ======================
// Simple static-schedule parallel_for using std::thread (no OpenMP needed)
// Splits [start, end) into chunks, one per hardware thread.

static void parallel_for(int32_t start, int32_t end,
                         const std::function<void(int32_t, int32_t)>& body) {
    int32_t total = end - start;
    if (total <= 0) return;
    int nt = (int)std::thread::hardware_concurrency();
    if (nt < 1) nt = 4;
    if (total < nt) nt = total;
    if (nt <= 1) { body(start, end); return; }

    std::vector<std::thread> threads;
    threads.reserve(nt);
    int32_t block = total / nt;
    int32_t rem   = total % nt;
    int32_t cur   = start;

    for (int i = 0; i < nt; ++i) {
        int32_t chunk = block + (i < rem ? 1 : 0);
        int32_t c_end = cur + chunk;
        threads.emplace_back([=, &body]() { body(cur, c_end); });
        cur = c_end;
    }
    for (auto& t : threads) t.join();
}

// ====================== UTILITY ======================

void vec_add_inplace_f32(float* dst, const float* src, int32_t len) {
    parallel_for(0, len, [&](int32_t s, int32_t e) {
        for (int32_t i = s; i < e; ++i) dst[i] += src[i];
    });
}

void vec_zero_f32(float* dst, int32_t len) {
    std::memset(dst, 0, sizeof(float) * (size_t)len);
}

// ====================== MATMUL ======================

void matmul2d_forward_f32(
    const float* A, const float* B, float* Y,
    int32_t N, int32_t K, int32_t M)
{
    // Parallel over rows of output (N)
    parallel_for(0, N, [&](int32_t n0, int32_t n1) {
        for (int32_t n = n0; n < n1; ++n) {
            const int64_t y_base = (int64_t)n * M;
            const int64_t a_base = (int64_t)n * K;
            std::memset(Y + y_base, 0, sizeof(float) * M);
            // n-k-m order: A[n,k] is reused across m (good cache for B row)
            for (int32_t k = 0; k < K; ++k) {
                const float a_nk = A[a_base + k];
                const int64_t b_base = (int64_t)k * M;
                for (int32_t m = 0; m < M; ++m) {
                    Y[y_base + m] += a_nk * B[b_base + m];
                }
            }
        }
    });
}

void matmul2d_backward_f32(
    const float* A, const float* B, const float* dY,
    float* dA, float* dB,
    int32_t N, int32_t K, int32_t M)
{
    // dA = dY @ B^T  ->  parallel over N
    parallel_for(0, N, [&](int32_t n0, int32_t n1) {
        for (int32_t n = n0; n < n1; ++n) {
            const int64_t da_base = (int64_t)n * K;
            const int64_t dy_base = (int64_t)n * M;
            std::memset(dA + da_base, 0, sizeof(float) * K);
            for (int32_t k = 0; k < K; ++k) {
                float acc = 0.0f;
                for (int32_t m = 0; m < M; ++m) {
                    acc += dY[dy_base + m] * B[(int64_t)k * M + m];
                }
                dA[da_base + k] = acc;
            }
        }
    });

    // dB = A^T @ dY  ->  parallel over K
    parallel_for(0, K, [&](int32_t k0, int32_t k1) {
        for (int32_t k = k0; k < k1; ++k) {
            const int64_t db_base = (int64_t)k * M;
            std::memset(dB + db_base, 0, sizeof(float) * M);
            for (int32_t n = 0; n < N; ++n) {
                const float a_nk = A[(int64_t)n * K + k];
                const int64_t dy_base = (int64_t)n * M;
                for (int32_t m = 0; m < M; ++m) {
                    dB[db_base + m] += a_nk * dY[dy_base + m];
                }
            }
        }
    });
}

// ====================== RELU ======================

void relu_forward_f32(const float* x, float* y, float* mask, int32_t len) {
    parallel_for(0, len, [&](int32_t s, int32_t e) {
        for (int32_t i = s; i < e; ++i) {
            bool pos = x[i] > 0.0f;
            y[i]    = pos ? x[i] : 0.0f;
            mask[i] = pos ? 1.0f : 0.0f;
        }
    });
}

void relu_backward_f32(const float* dy, const float* mask, float* dx, int32_t len) {
    parallel_for(0, len, [&](int32_t s, int32_t e) {
        for (int32_t i = s; i < e; ++i) dx[i] = dy[i] * mask[i];
    });
}

// ====================== ADD_BIAS2D ======================

void add_bias2d_forward_f32(const float* x, const float* bias, float* y,
                            int32_t N, int32_t M) {
    parallel_for(0, N, [&](int32_t n0, int32_t n1) {
        for (int32_t n = n0; n < n1; ++n) {
            const int64_t base = (int64_t)n * M;
            for (int32_t m = 0; m < M; ++m)
                y[base + m] = x[base + m] + bias[m];
        }
    });
}

void add_bias2d_backward_f32(const float* dy, float* dx, float* dbias,
                             int32_t N, int32_t M) {
    std::memcpy(dx, dy, sizeof(float) * (int64_t)N * M);
    std::memset(dbias, 0, sizeof(float) * M);
    for (int32_t n = 0; n < N; ++n) {
        const int64_t base = (int64_t)n * M;
        for (int32_t m = 0; m < M; ++m)
            dbias[m] += dy[base + m];
    }
}

// ====================== CROSS ENTROPY ======================

void cross_entropy_forward_f32(
    const float* logits, const int32_t* targets,
    float* probs, float* loss_out,
    int32_t N, int32_t C)
{
    std::vector<float> per_loss(N, 0.0f);
    parallel_for(0, N, [&](int32_t n0, int32_t n1) {
        for (int32_t n = n0; n < n1; ++n) {
            const int64_t base = (int64_t)n * C;
            float row_max = -FLT_MAX;
            for (int32_t c = 0; c < C; ++c)
                if (logits[base + c] > row_max) row_max = logits[base + c];
            float s = 0.0f;
            for (int32_t c = 0; c < C; ++c) {
                float e = std::exp(logits[base + c] - row_max);
                probs[base + c] = e;
                s += e;
            }
            float inv = 1.0f / s;
            for (int32_t c = 0; c < C; ++c) probs[base + c] *= inv;
            float p = probs[base + targets[n]];
            if (p < 1e-12f) p = 1e-12f;
            per_loss[n] = -std::log(p);
        }
    });
    float total = 0.0f;
    for (float l : per_loss) total += l;
    *loss_out = total / (float)N;
}

void cross_entropy_backward_f32(
    const float* probs, const int32_t* targets,
    float* dlogits, float upstream_grad,
    int32_t N, int32_t C)
{
    float scale = upstream_grad / (float)N;
    parallel_for(0, N, [&](int32_t n0, int32_t n1) {
        for (int32_t n = n0; n < n1; ++n) {
            const int64_t base = (int64_t)n * C;
            int32_t t = targets[n];
            for (int32_t c = 0; c < C; ++c) {
                float g = probs[base + c];
                if (c == t) g -= 1.0f;
                dlogits[base + c] = g * scale;
            }
        }
    });
}

// ====================== SGD ======================

void sgd_step_f32(
    float* param, float* grad, float* velocity,
    int32_t len, float lr, float momentum, float weight_decay)
{
    parallel_for(0, len, [&](int32_t s, int32_t e) {
        for (int32_t i = s; i < e; ++i) {
            float g = grad[i];
            if (weight_decay != 0.0f) {
                g += weight_decay * param[i];
                grad[i] = g;
            }
            if (velocity && momentum > 0.0f) {
                velocity[i] = momentum * velocity[i] + g;
                param[i] -= lr * velocity[i];
            } else {
                param[i] -= lr * g;
            }
        }
    });
}

// ====================== CONV2D ======================

void conv2d_forward_f32(
    const float* x, const float* w, const float* b,
    float* y,
    int32_t N, int32_t Cin, int32_t H, int32_t W,
    int32_t Cout, int32_t KH, int32_t KW,
    int32_t stride, int32_t pad)
{
    const int32_t Hout = (H + 2*pad - KH) / stride + 1;
    const int32_t Wout = (W + 2*pad - KW) / stride + 1;

    // Parallelize N * Cout (flattened)
    const int32_t NC = N * Cout;
    parallel_for(0, NC, [&](int32_t nc0, int32_t nc1) {
        for (int32_t nc = nc0; nc < nc1; ++nc) {
            const int32_t n  = nc / Cout;
            const int32_t co = nc % Cout;
            const float bias_val = b ? b[co] : 0.0f;

            for (int32_t ho = 0; ho < Hout; ++ho) {
                const int32_t hi0 = ho * stride - pad;
                for (int32_t wo = 0; wo < Wout; ++wo) {
                    const int32_t wi0 = wo * stride - pad;
                    float acc = bias_val;

                    for (int32_t ci = 0; ci < Cin; ++ci) {
                        for (int32_t kh = 0; kh < KH; ++kh) {
                            const int32_t hi = hi0 + kh;
                            if (hi < 0 || hi >= H) continue;
                            for (int32_t kw = 0; kw < KW; ++kw) {
                                const int32_t wi = wi0 + kw;
                                if (wi < 0 || wi >= W) continue;
                                acc += x[((int64_t)(n*Cin+ci)*H + hi)*W + wi]
                                     * w[((int64_t)(co*Cin+ci)*KH + kh)*KW + kw];
                            }
                        }
                    }
                    y[((int64_t)(n*Cout+co)*Hout + ho)*Wout + wo] = acc;
                }
            }
        }
    });
}

void conv2d_backward_f32(
    const float* x, const float* w,
    const float* dY,
    float* dX, float* dW, float* dB,
    int32_t N, int32_t Cin, int32_t H, int32_t W,
    int32_t Cout, int32_t KH, int32_t KW,
    int32_t stride, int32_t pad)
{
    const int32_t Hout = (H + 2*pad - KH) / stride + 1;
    const int32_t Wout = (W + 2*pad - KW) / stride + 1;

    std::memset(dX, 0, sizeof(float) * (int64_t)N * Cin * H * W);
    std::memset(dW, 0, sizeof(float) * (int64_t)Cout * Cin * KH * KW);
    if (dB) std::memset(dB, 0, sizeof(float) * Cout);

    // --- Pass 1: dB (parallel Cout) ---
    if (dB) {
        parallel_for(0, Cout, [&](int32_t co0, int32_t co1) {
            for (int32_t co = co0; co < co1; ++co) {
                float acc = 0.0f;
                for (int32_t n = 0; n < N; ++n) {
                    const int64_t base = ((int64_t)n*Cout + co)*Hout*Wout;
                    for (int32_t hw = 0; hw < Hout*Wout; ++hw)
                        acc += dY[base + hw];
                }
                dB[co] = acc;
            }
        });
    }

    // --- Pass 2: dW (parallel Cout, race-free) ---
    parallel_for(0, Cout, [&](int32_t co0, int32_t co1) {
        for (int32_t co = co0; co < co1; ++co) {
            for (int32_t ci = 0; ci < Cin; ++ci) {
                for (int32_t kh = 0; kh < KH; ++kh) {
                    for (int32_t kw = 0; kw < KW; ++kw) {
                        float acc = 0.0f;
                        for (int32_t n = 0; n < N; ++n) {
                            for (int32_t ho = 0; ho < Hout; ++ho) {
                                const int32_t hi = ho*stride - pad + kh;
                                if (hi < 0 || hi >= H) continue;
                                const int64_t dy_row = ((int64_t)n*Cout+co)*Hout*Wout + ho*Wout;
                                const int64_t x_row  = ((int64_t)(n*Cin+ci)*H + hi)*W;
                                for (int32_t wo = 0; wo < Wout; ++wo) {
                                    const int32_t wi = wo*stride - pad + kw;
                                    if (wi < 0 || wi >= W) continue;
                                    acc += dY[dy_row + wo] * x[x_row + wi];
                                }
                            }
                        }
                        dW[((int64_t)(co*Cin+ci)*KH + kh)*KW + kw] = acc;
                    }
                }
            }
        }
    });

    // --- Pass 3: dX (parallel N, race-free) ---
    parallel_for(0, N, [&](int32_t n0, int32_t n1) {
        for (int32_t n = n0; n < n1; ++n) {
            for (int32_t co = 0; co < Cout; ++co) {
                for (int32_t ho = 0; ho < Hout; ++ho) {
                    const int32_t hi0 = ho*stride - pad;
                    for (int32_t wo = 0; wo < Wout; ++wo) {
                        const int32_t wi0 = wo*stride - pad;
                        const float g = dY[((int64_t)(n*Cout+co)*Hout+ho)*Wout+wo];
                        for (int32_t ci = 0; ci < Cin; ++ci) {
                            for (int32_t kh = 0; kh < KH; ++kh) {
                                const int32_t hi = hi0 + kh;
                                if (hi < 0 || hi >= H) continue;
                                for (int32_t kw = 0; kw < KW; ++kw) {
                                    const int32_t wi = wi0 + kw;
                                    if (wi < 0 || wi >= W) continue;
                                    dX[((int64_t)(n*Cin+ci)*H+hi)*W+wi]
                                        += w[((int64_t)(co*Cin+ci)*KH+kh)*KW+kw] * g;
                                }
                            }
                        }
                    }
                }
            }
        }
    });
}

// ====================== MAXPOOL2D ======================

void maxpool2d_forward_f32(
    const float* x, float* y, int32_t* idx,
    int32_t N, int32_t C, int32_t H, int32_t W, int32_t K)
{
    const int32_t Hout = H / K;
    const int32_t Wout = W / K;

    parallel_for(0, N * C, [&](int32_t nc0, int32_t nc1) {
        for (int32_t nc = nc0; nc < nc1; ++nc) {
            const int32_t n = nc / C;
            const int32_t c = nc % C;
            for (int32_t ho = 0; ho < Hout; ++ho) {
                const int32_t hi0 = ho * K;
                for (int32_t wo = 0; wo < Wout; ++wo) {
                    const int32_t wi0 = wo * K;
                    float best = -FLT_MAX;
                    int32_t best_i = 0;
                    for (int32_t kh = 0; kh < K; ++kh) {
                        for (int32_t kw = 0; kw < K; ++kw) {
                            int32_t i = (hi0+kh)*W + (wi0+kw);
                            float v = x[((int64_t)nc)*H*W + i];
                            if (v > best) { best = v; best_i = i; }
                        }
                    }
                    const int64_t oi = ((int64_t)nc)*Hout*Wout + ho*Wout + wo;
                    y[oi] = best;
                    idx[oi] = best_i;
                }
            }
        }
    });
}

void maxpool2d_backward_f32(
    const float* dY, const int32_t* idx,
    float* dX,
    int32_t N, int32_t C, int32_t H, int32_t W, int32_t K)
{
    const int32_t Hout = H / K;
    const int32_t Wout = W / K;
    std::memset(dX, 0, sizeof(float) * (int64_t)N * C * H * W);

    parallel_for(0, N * C, [&](int32_t nc0, int32_t nc1) {
        for (int32_t nc = nc0; nc < nc1; ++nc) {
            for (int32_t hw = 0; hw < Hout*Wout; ++hw) {
                const int64_t oi = ((int64_t)nc)*Hout*Wout + hw;
                dX[((int64_t)nc)*H*W + idx[oi]] += dY[oi];
            }
        }
    });
}

} // extern "C"
