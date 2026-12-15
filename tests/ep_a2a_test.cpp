/* ep_a2a_test.cpp -- 4-rank P2P/reference all-to-all EP dispatch & combine verification.
 *
 * Exercises:
 *   1. Asymmetric per-rank batches T = {3, 0, 5, 2} (including an idle DP rank T=0).
 *   2. Token deduplication when multiple top-k slots of a token route to the same owner rank.
 *   3. Exact round-trip weighted combination vs direct ground truth for both act="sigmoid" and
 *      act="none" with shared-expert fold in bf16.
 *   4. Cross-backend parity between libref and libavx at world_size=1.
 */
#include "rad_test.h"
#include "rad_plugin.h"
#include "plugin/registry.h"

#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <string>
#include <thread>
#include <vector>

using namespace rad;

namespace {

std::string kernel_dir() {
    const char* h = std::getenv("RADIANCE_HOME");
    if (h && *h) return std::string(h) + "/kernels";
    return std::string(RAD_DEFAULT_HOME) + "/kernels";
}

bool load_lib(Registry& reg, const char* name) {
    return reg.load_dir(kernel_dir(), { name }) == RAD_OK && reg.plugin(name) != nullptr;
}

struct TensorBuf {
    std::vector<uint8_t> mem;
    RadTensor t{};

    TensorBuf() = default;
    TensorBuf(uint32_t dt, std::initializer_list<int64_t> dims) {
        t.dtype = dt;
        t.rank = (uint32_t)dims.size();
        int64_t n = 1;
        size_t i = 0;
        for (int64_t d : dims) { t.shape[i++] = d; n *= d; }
        int64_t st = 1;
        for (int k = (int)t.rank - 1; k >= 0; --k) { t.stride[k] = st; st *= t.shape[k]; }
        const int64_t nb = n > 0 ? rad_dtype_bytes(dt, n) : 0;
        mem.assign((size_t)nb + 64, 0);
        t.data = mem.data();
    }
    void set_zero_rows(uint32_t dt, int64_t d1) {
        t = RadTensor{};
        t.dtype = dt;
        t.rank = 2;
        t.shape[0] = 0;
        t.shape[1] = d1;
        t.stride[0] = d1;
        t.stride[1] = 1;
        t.data = nullptr;
    }
    int8_t*   i8()   { return reinterpret_cast<int8_t*>(mem.data()); }
    int32_t*  i32()  { return reinterpret_cast<int32_t*>(mem.data()); }
    float*    f32()  { return reinterpret_cast<float*>(mem.data()); }
    uint16_t* u16()  { return reinterpret_cast<uint16_t*>(mem.data()); }
};

void run_roundtrip(Registry& reg, const int W, const int64_t ne, const int64_t nexp,
                   const int64_t K, const int64_t grp, const int64_t Ts[4], const char* act,
                   std::vector<std::vector<float>>* out_y, std::vector<std::vector<float>>* want_y) {
    int64_t Mw = 0;
    for (int r = 0; r < W; ++r) Mw += Ts[r];
    if (Mw <= 0) Mw = 1;

    Geometry pm_d;
    pm_d.set_i("world_size", W);
    pm_d.set_i("M", Mw);
    pm_d.set_i("n_embd", ne);
    pm_d.set_i("n_expert", nexp);
    pm_d.set_i("top_k", K);
    pm_d.set_i("group", grp);
    pm_d.set_s("dtype", "i8");
    pm_d.set_i("slot_tok", Mw);
    pm_d.set_i("overlap", 0);
    pm_d.set_i("lane", 0);
    const auto sd = reg.resolve("ep_a2a_dispatch", pm_d, RAD_DOMAIN_HOST);
    REQUIRE(sd.row != nullptr && sd.row->info != nullptr && sd.row->info->launch != nullptr);

    Geometry pm_c;
    pm_c.set_i("world_size", W);
    pm_c.set_i("M", Mw);
    pm_c.set_i("n_embd", ne);
    pm_c.set_i("top_k", K);
    pm_c.set_s("dtype", "bf16");
    pm_c.set_s("act", act);
    pm_c.set_i("slot_tok", Mw);
    pm_c.set_i("overlap", 0);
    pm_c.set_i("lane", 1);
    const auto sc = reg.resolve("ep_a2a_combine", pm_c, RAD_DOMAIN_HOST);
    REQUIRE(sc.row != nullptr && sc.row->info != nullptr && sc.row->info->launch != nullptr);

    const std::vector<RadParam> dp = {
        RAD_INT("world_size", W), RAD_INT("M", Mw), RAD_INT("n_embd", ne),
        RAD_INT("n_expert", nexp), RAD_INT("top_k", K), RAD_INT("group", grp),
        RAD_STR("dtype", "i8"), RAD_INT("slot_tok", Mw), RAD_INT("overlap", 0), RAD_INT("lane", 0)
    };
    const std::vector<RadParam> cp = {
        RAD_INT("world_size", W), RAD_INT("M", Mw), RAD_INT("n_embd", ne),
        RAD_INT("top_k", K), RAD_STR("dtype", "bf16"), RAD_STR("act", act),
        RAD_INT("slot_tok", Mw), RAD_INT("overlap", 0), RAD_INT("lane", 1)
    };

    std::vector<void*> inst_d((size_t)W, nullptr);
    std::vector<void*> inst_c((size_t)W, nullptr);
    for (int r = 0; r < W; ++r) {
        if (sd.row->info->init)
            REQUIRE_EQ(sd.row->info->init(dp.data(), (int)dp.size(), r, W, &inst_d[(size_t)r]), RAD_OK);
        if (sc.row->info->init)
            REQUIRE_EQ(sc.row->info->init(cp.data(), (int)cp.size(), r, W, &inst_c[(size_t)r]), RAD_OK);
    }

    struct RankState {
        TensorBuf x, scale, ids, ew, recv_x, recv_s, sorted, eoff, ecnt, recv_ew, meta, edn;
        TensorBuf sh, sgate, y;
    };
    std::vector<RankState> rs((size_t)W);
    want_y->assign((size_t)W, {});
    const bool sig = std::strcmp(act, "none") != 0;

    for (int r = 0; r < W; ++r) {
        const int64_t T = Ts[r];
        auto& S = rs[(size_t)r];
        if (T > 0) {
            S.x = TensorBuf(RAD_I8, { T, ne });
            S.scale = TensorBuf(RAD_F32, { T, ne / grp });
            S.ids = TensorBuf(RAD_I32, { T, K });
            S.ew = TensorBuf(RAD_F32, { T, K });
            S.sh = TensorBuf(RAD_BF16, { T, ne });
            S.sgate = TensorBuf(RAD_BF16, { T, 1 });
            S.y = TensorBuf(RAD_BF16, { T, ne });
            (*want_y)[(size_t)r].assign((size_t)(T * ne), 0.0f);
            for (int64_t t = 0; t < T; ++t) {
                for (int64_t c = 0; c < ne; ++c) {
                    const int8_t qv = (int8_t)(((r * 13 + t * 7 + c * 3) % 41) - 20);
                    S.x.i8()[t * ne + c] = qv;
                }
                for (int64_t g = 0; g < ne / grp; ++g)
                    S.scale.f32()[t * (ne / grp) + g] = 0.05f * (float)(1 + (r + t + g) % 5);
                for (int64_t k = 0; k < K; ++k) {
                    /* Force duplicate owner hits on token 0 when K >= 2. */
                    const int32_t gid = (k < 2)
                        ? (int32_t)(((t + r) % W) * nexp + (t + k) % nexp)
                        : (int32_t)(((r + t + k) % W) * nexp + (k * 2 + r) % nexp);
                    S.ids.i32()[t * K + k] = gid;
                    S.ew.f32()[t * K + k] = 0.25f + 0.125f * (float)k;
                }
                const float g0 = -0.3f + 0.4f * (float)((r + t) % 4);
                S.sgate.u16()[t] = rad_f32_to_bf16(g0);
                const float g_bf = rad_bf16_to_f32(S.sgate.u16()[t]);
                const float gf = sig ? (1.0f / (1.0f + std::exp(-g_bf))) : g_bf;
                for (int64_t c = 0; c < ne; ++c) {
                    const float shv = 0.1f * (float)((r + t + c) % 5);
                    S.sh.u16()[t * ne + c] = rad_f32_to_bf16(shv);
                    const float sh_bf = rad_bf16_to_f32(S.sh.u16()[t * ne + c]);
                    float routed = 0.0f;
                    for (int64_t k = 0; k < K; ++k) {
                        const int32_t gid = S.ids.i32()[t * K + k];
                        const float scv = S.scale.f32()[t * (ne / grp) + c / grp];
                        const float xv = (float)S.x.i8()[t * ne + c] * scv;
                        const float exp_out = rad_bf16_to_f32(rad_f32_to_bf16(xv * (1.0f + 0.1f * (float)gid)));
                        routed += S.ew.f32()[t * K + k] * exp_out;
                    }
                    const float r_bf = rad_bf16_to_f32(rad_f32_to_bf16(routed));
                    const float s_bf = rad_bf16_to_f32(rad_f32_to_bf16(sh_bf * gf));
                    (*want_y)[(size_t)r][(size_t)(t * ne + c)] = r_bf + s_bf;
                }
            }
        } else {
            S.x.set_zero_rows(RAD_I8, ne);
            S.scale.set_zero_rows(RAD_F32, ne / grp);
            S.ids.set_zero_rows(RAD_I32, K);
            S.ew.set_zero_rows(RAD_F32, K);
            S.sh.set_zero_rows(RAD_BF16, ne);
            S.sgate.set_zero_rows(RAD_BF16, 1);
            S.y.set_zero_rows(RAD_BF16, ne);
        }
        S.recv_x = TensorBuf(RAD_I8, { Mw, ne });
        S.recv_s = TensorBuf(RAD_F32, { Mw, ne / grp });
        S.sorted = TensorBuf(RAD_I32, { Mw * K });
        S.eoff = TensorBuf(RAD_I32, { nexp + 1 });
        S.ecnt = TensorBuf(RAD_I32, { nexp });
        S.recv_ew = TensorBuf(RAD_F32, { Mw * K });
        S.meta = TensorBuf(RAD_I32, { 32 + Mw * (W + K + 1) });
        S.edn = TensorBuf(RAD_BF16, { Mw * K, ne });
    }

    std::vector<int> rc((size_t)W, RAD_OK);
    auto body = [&](int r) {
        auto& S = rs[(size_t)r];
        const RadTensor td[11] = { S.x.t, S.scale.t, S.ids.t, S.ew.t, S.recv_x.t, S.recv_s.t,
                                   S.sorted.t, S.eoff.t, S.ecnt.t, S.recv_ew.t, S.meta.t };
        RadArgs ad{};
        ad.t = td; ad.n_t = 11; ad.p = dp.data(); ad.n_p = (int)dp.size();
        ad.instance = inst_d[(size_t)r]; ad.rank = r; ad.world_size = W;
        int st = sd.row->info->launch(&ad, nullptr);
        if (st != RAD_OK) { rc[(size_t)r] = st; return; }

        /* Simulate local whole-expert computation in sorted order: y = x_rec * (1 + 0.1 * gid). */
        const int64_t tot_rows = S.eoff.i32()[nexp];
        for (int64_t e = 0; e < nexp; ++e) {
            const int32_t gid = r * (int32_t)nexp + (int32_t)e;
            for (int32_t p = S.eoff.i32()[e]; p < S.eoff.i32()[e + 1]; ++p) {
                const int32_t tok_slot = S.sorted.i32()[p];
                const int64_t u = tok_slot / K;
                for (int64_t c = 0; c < ne; ++c) {
                    const float xv = (float)S.recv_x.i8()[u * ne + c] *
                                     S.recv_s.f32()[u * (ne / grp) + c / grp];
                    S.edn.u16()[p * ne + c] = rad_f32_to_bf16(xv * (1.0f + 0.1f * (float)gid));
                }
            }
        }
        (void)tot_rows;

        const RadTensor tc[6] = { S.edn.t, S.recv_ew.t, S.meta.t, S.sh.t, S.sgate.t, S.y.t };
        RadArgs ac{};
        ac.t = tc; ac.n_t = 6; ac.p = cp.data(); ac.n_p = (int)cp.size();
        ac.instance = inst_c[(size_t)r]; ac.rank = r; ac.world_size = W;
        rc[(size_t)r] = sc.row->info->launch(&ac, nullptr);
    };

    std::vector<std::thread> th;
    for (int r = 0; r < W; ++r) th.emplace_back(body, r);
    for (auto& t : th) t.join();
    for (int r = 0; r < W; ++r) CHECK_EQ(rc[(size_t)r], RAD_OK);

    out_y->assign((size_t)W, {});
    for (int r = 0; r < W; ++r) {
        const int64_t T = Ts[r];
        (*out_y)[(size_t)r].resize((size_t)(T * ne));
        for (int64_t i = 0; i < T * ne; ++i)
            (*out_y)[(size_t)r][(size_t)i] = rad_bf16_to_f32(rs[(size_t)r].y.u16()[i]);
    }

    for (int r = 0; r < W; ++r) {
        if (sd.row->info->fini && inst_d[(size_t)r]) sd.row->info->fini(inst_d[(size_t)r]);
        if (sc.row->info->fini && inst_c[(size_t)r]) sc.row->info->fini(inst_c[(size_t)r]);
    }
}

}  /* namespace */

TEST(ep_a2a_4rank_asymmetric_with_idle_rank_and_shared_gate) {
    Registry reg;
    REQUIRE(load_lib(reg, "libref"));
    const int64_t Ts[4] = { 3, 0, 5, 2 };
    for (const char* act : { "sigmoid", "none" }) {
        std::vector<std::vector<float>> out_y, want_y;
        run_roundtrip(reg, 4, 128, 4, 3, 128, Ts, act, &out_y, &want_y);
        for (int r = 0; r < 4; ++r) {
            REQUIRE_EQ(out_y[(size_t)r].size(), want_y[(size_t)r].size());
            for (size_t i = 0; i < out_y[(size_t)r].size(); ++i) {
                const float err = std::fabs(out_y[(size_t)r][i] - want_y[(size_t)r][i]);
                const float tol = 0.05f * (1.0f + std::fabs(want_y[(size_t)r][i]));
                CHECK(err <= tol);
            }
        }
    }
}

TEST(ep_a2a_world1_matches_between_libref_and_libavx) {
    Registry ref_reg, avx_reg;
    REQUIRE(load_lib(ref_reg, "libref"));
    REQUIRE(load_lib(avx_reg, "libavx"));
    const int64_t Ts[4] = { 4, 0, 0, 0 };
    std::vector<std::vector<float>> ref_y, avx_y, ref_w, avx_w;
    run_roundtrip(ref_reg, 1, 128, 6, 3, 128, Ts, "sigmoid", &ref_y, &ref_w);
    run_roundtrip(avx_reg, 1, 128, 6, 3, 128, Ts, "sigmoid", &avx_y, &avx_w);
    REQUIRE_EQ(ref_y[0].size(), avx_y[0].size());
    for (size_t i = 0; i < ref_y[0].size(); ++i) {
        const float err = std::fabs(ref_y[0][i] - avx_y[0][i]);
        CHECK(err <= 1e-4f);
    }
}
