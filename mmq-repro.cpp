// mmq-repro: run one big quantized MUL_MAT many times on the Vulkan device with IDENTICAL inputs and compare every
// result with a CPU reference. Reports, per failing iteration, how many output elements are wrong and where
// (rows / columns / batches), to tell a race (varies run to run) from a deterministic shader bug.
//   mmq-repro <type=q4_K> <m> <n> <k> <batches> <iters> [device=Vulkan0]
#include "ggml.h"
#include "ggml-alloc.h"
#include "ggml-backend.h"
#include "ggml-cpu.h"
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <cmath>
#include <random>
#include <vector>
#include <set>
#include <algorithm>
#include <utility>
#include <string>

static ggml_type parse(const char * s) {
    for (int t = 0; t < GGML_TYPE_COUNT; t++) if (!strcmp(ggml_type_name((ggml_type) t), s)) return (ggml_type) t;
    fprintf(stderr, "unknown type %s\n", s); exit(1);
}

int main(int argc, char ** argv) {
    if (argc < 7) { fprintf(stderr, "usage: %s type m n k batches iters [dev]\n", argv[0]); return 1; }
    ggml_type type = parse(argv[1]);
    int64_t m = atoll(argv[2]), n = atoll(argv[3]), k = atoll(argv[4]), nb = atoll(argv[5]); int iters = atoi(argv[6]);
    const char * devname = argc > 7 ? argv[7] : "Vulkan0";
    ggml_backend_load_all();
    ggml_backend_dev_t dev = ggml_backend_dev_by_name(devname);
    if (!dev) { fprintf(stderr, "no device %s\n", devname); return 1; }
    ggml_backend_t be = ggml_backend_dev_init(dev, NULL), cpu = ggml_backend_cpu_init();
    ggml_backend_cpu_set_n_threads(cpu, 4);

    auto build = [&](ggml_backend_t b, ggml_context *& ctx, ggml_tensor *& a, ggml_tensor *& bb, ggml_tensor *& out, ggml_cgraph *& g, ggml_backend_buffer_t & buf) {
        ggml_init_params ip = { ggml_tensor_overhead() * 8 + ggml_graph_overhead(), nullptr, true };
        ctx = ggml_init(ip);
        a  = ggml_new_tensor_3d(ctx, type, k, m, nb);
        bb = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, k, n, nb);
        out = ggml_mul_mat(ctx, a, bb);
        g = ggml_new_graph(ctx); ggml_build_forward_expand(g, out);
        buf = ggml_backend_alloc_ctx_tensors(ctx, b);
    };
    ggml_context *c1, *c2; ggml_tensor *a1, *b1, *o1, *a2, *b2, *o2; ggml_cgraph *g1, *g2; ggml_backend_buffer_t buf1, buf2;
    build(be, c1, a1, b1, o1, g1, buf1); build(cpu, c2, a2, b2, o2, g2, buf2);

    std::mt19937 rng(1234); std::normal_distribution<float> nd(0.f, 1.f);
    std::vector<float> fa(k * m * nb), fb(k * n * nb);
    for (auto & x : fa) x = nd(rng); for (auto & x : fb) x = nd(rng);
    std::vector<uint8_t> qa(ggml_nbytes(a1));
    if (type == GGML_TYPE_F32) memcpy(qa.data(), fa.data(), qa.size());
    else { ggml_quantize_init(type); for (int64_t r = 0; r < m * nb; r++) ggml_quantize_chunk(type, fa.data() + r * k, qa.data() + r * ggml_row_size(type, k), 0, 1, k, nullptr); }
    ggml_backend_tensor_set(a1, qa.data(), 0, qa.size()); ggml_backend_tensor_set(a2, qa.data(), 0, qa.size());
    ggml_backend_tensor_set(b1, fb.data(), 0, ggml_nbytes(b1)); ggml_backend_tensor_set(b2, fb.data(), 0, ggml_nbytes(b2));
    ggml_backend_graph_compute(cpu, g2);
    std::vector<float> ref(m * n * nb), got(m * n * nb), first_bad;
    ggml_backend_tensor_get(o2, ref.data(), 0, ggml_nbytes(o2));

    int bad_iters = 0; std::set<size_t> hashes;
    for (int it = 0; it < iters; it++) {
        ggml_backend_graph_compute(be, g1);
        ggml_backend_tensor_get(o1, got.data(), 0, ggml_nbytes(o1));
        double num = 0, den = 0; int64_t nbad = 0, nnan = 0; int64_t rmin = m, rmax = -1, cmin = n, cmax = -1; std::set<int64_t> bs, rows, cols;
        for (int64_t b = 0; b < nb; b++) for (int64_t c = 0; c < n; c++) for (int64_t r = 0; r < m; r++) {
            size_t i = (b * n + c) * m + r; double d = (double) got[i] - ref[i]; num += d * d; den += (double) ref[i] * ref[i];
            if (!std::isfinite(got[i])) nnan++;
            if (fabs(d) > 0.25 + 0.05 * fabs(ref[i])) { nbad++; bs.insert(b); rows.insert(r); cols.insert(c); rmin = std::min(rmin, r); rmax = std::max(rmax, r); cmin = std::min(cmin, c); cmax = std::max(cmax, c); }
        }
        double nmse = num / den;
        if (nmse > 5e-4 || nnan) {
            bad_iters++;
            printf("iter %d: NMSE %.4g wrong=%lld/%lld nan=%lld batches=%zu rows=%zu [%lld..%lld] cols=%zu [%lld..%lld]\n", it, nmse, (long long) nbad, (long long) got.size(), (long long) nnan, bs.size(), rows.size(), (long long) rmin, (long long) rmax, cols.size(), (long long) cmin, (long long) cmax);
            fflush(stdout);
            if (getenv("DUMP") && bad_iters <= 4) {
                double rms = sqrt(den / ref.size()); std::vector<std::pair<double, size_t>> big;
                for (size_t i = 0; i < got.size(); i++) { double d = fabs((double) got[i] - ref[i]); if (d > 0.5 * rms || !std::isfinite(got[i])) big.push_back({d, i}); }
                std::sort(big.begin(), big.end(), [](auto & x, auto & y) { return x.first > y.first; });
                printf("   rms(ref)=%.3g, elements off by > 0.5*rms: %zu\n", rms, big.size());
                for (size_t q = 0; q < big.size() && q < 12; q++) { size_t i = big[q].second; int64_t r = i % m, c = (i / m) % n, b = i / (m * n);
                    printf("   b=%lld c=%lld r=%lld (r%%128=%lld c%%128=%lld) got=%g ref=%g\n", (long long) b, (long long) c, (long long) r, (long long) (r % 128), (long long) (c % 128), got[i], ref[i]); }
                std::set<int64_t> br, bc; for (auto & e : big) { br.insert((e.second % m) / 128); bc.insert(((e.second / m) % n) / 128); }
                printf("   distinct 128-row tiles: %zu, 128-col tiles: %zu\n", br.size(), bc.size());
            }
        }
    }
    printf("%s m=%lld n=%lld k=%lld batches=%lld: %d/%d iterations wrong\n", ggml_type_name(type), (long long) m, (long long) n, (long long) k, (long long) nb, bad_iters, iters);
    return 0;
}
