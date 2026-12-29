/* rad_block_wide_resid.h -- NemoChonk's wide ("shortcut") residual: three copies of the hidden
 * state in one packed row, read through learned per-stream gains and written back with retention
 * (nemochonk-ref spec/skeleton.md §3; vLLM's mistral_large5 wide_residual.py is the reference).
 *
 *   state    S = [S_0 | S_1 | S_2]               [T, 3 n], stream k at columns [k n, (k+1) n),
 *                                                bf16 (the release sets no residual_in_fp32)
 *   enter    S_k = e                             the embedding copied into every stream (hc_enter)
 *   read     x = RMSNorm(sum_k sigmoid(r_k) S_k; g)        wres_read, then the port's norm
 *   write    S_k = (1 - m sigmoid(-rho_k)) S_k + 2 sigmoid(w_k) U      wres_write, in place
 *   readout  h = RMSNorm(sum_k sigmoid(r_out,k) S_k; norm)  the final read port and norm
 *
 * The read gains are independent sigmoids (not a softmax, not normalised). Every coefficient is a
 * constant of the layer, so the ops take the logits as weights and compute the gains themselves
 * (libref/ref_wres.cpp holds the rounding rules). m is `max_forget` (0.1); U is the branch output,
 * the same for every stream.
 *
 * A port's norm is a separate op over the read's bf16 output, as in the reference (the read rounds
 * once, then the norm reads it); NormQuant also writes the codes the next linear reads when the
 * trunk is quantised. Every rank holds the whole stream and runs the ports redundantly: the branch
 * outputs a port writes are already summed over the ranks by the block that made them, so the
 * streams stay identical across ranks with no collective here.
 *
 * Who reads where (skeleton.md §3.5): a mixer reads through `attention_connection.reader` and
 * `attention_norm` and writes through `attention_connection.writer`; a dense FFN or the shortcut
 * MoE's shared expert reads through `ffn_connection.reader` and `ffn_norm` after the mixer's write;
 * the shortcut MoE's routed arm reads the BLOCK INPUT (before the mixer writes) through
 * `shortcut_moe_reader` and `shortcut_moe_pre_norm`, which has no write port of its own: the
 * routed and shared outputs are summed (in bf16) and written once through `ffn_connection.writer`
 * (wres_write's optional `u2`).
 *
 * Rounding against the reference's torch path: the norm here is Radiance's `rmsnorm` (one rounding
 * of x * rsqrt * g) where torch's RMSNorm rounds x * rsqrt to bf16 before the gain; a one-ulp class
 * difference. The ops follow the torch path elsewhere (ref_wres.cpp). */
#ifndef RAD_NEMOCHONK_WIDE_RESID_H
#define RAD_NEMOCHONK_WIDE_RESID_H

#include <arch/rad_linear.h>

#include <cmath>

namespace rad {
namespace arch {

struct WideResid {
    struct Config {
        int64_t streams    = 3;     /* residual.wide_residual.num_residuals */
        double  max_forget = 0.1;   /* residual.wide_residual.retention.max_forget */
    };
    static bool config_ok(const Config& c) {
        return c.streams >= 1 && c.streams <= 8 && std::isfinite(c.max_forget) &&
               c.max_forget >= 0.0 && c.max_forget <= 1.0;
    }
};

/* The stream's first value: `streams` copies of the embedding (hc_enter). */
struct WideEnter {
    rad_op op = 0;
    int declare(RadBuilder* b, const Geom& g, const WideResid::Config& c, rad_buf e, rad_buf S) {
        if (!WideResid::config_ok(c) || !e || !S) return RAD_E_INVAL;
        /* hc_enter takes hc > 1; one stream is a plain copy. */
        if (c.streams == 1) {
            op = cast_op(b, g.max_tok, g.n_embd, "bf16", "bf16", e, S);
        } else {
            op = rw(b, RAD_OP(b, "hc_enter",
                              RAD_PARAMS(RAD_RANGE("M", 1, g.max_tok), RAD_INT("n", g.n_embd),
                                         RAD_INT("hc", c.streams), RAD_STR("dtype", "bf16")),
                              RAD_NOWEIGHTS),
                    { e }, { S });
        }
        return op ? RAD_OK : RAD_E_INVAL;
    }
    void step(RadCtx* c, rad_buf e, rad_buf S, int64_t T) const {
        RAD_ISSUE_N(c, op, T, brows(e, T), brows(S, T));
    }
};

/* One read port and its RMSNorm: `x` (an ActQ, so the next linear's codes are written too) from
 * the streams. `rd` is the read's bf16 output, a scratch every port may share: each port's norm
 * consumes it before the next port writes it. */
struct WideRead {
    struct Src {
        const char* logit = nullptr;   /* checkpoint: `...reader.read_logit` [streams] */
        const char* gain  = nullptr;   /* checkpoint: the port's RMSNorm weight [n] */
    };
    WideResid::Config cfg{};
    rad_weight logit = 0, gain = 0;
    rad_op     op_read = 0, op_fused = 0;
    NormQuant  norm{};
    ActQ       out_act{};
    rad_buf    S = 0, rd = 0;

    /* `name` is the declared stem ("blk.3.attn_read"); the logit is declared `<name>.logit` and
     * the gain `<name>_norm.weight`. Weights can be declared alone (`declare_weights`) so a
     * WideJunction may fuse this port with the preceding write, or together with its ops via
     * `declare`. */
    int declare_weights(RadBuilder* b, Names& nm, const Geom& g, const WideResid::Config& c,
                        int layer, const char* name, const Src& src, rad_buf streams,
                        rad_buf scratch, const ActQ& out) {
        cfg = c;
        S = streams;
        rd = scratch;
        out_act = out;
        op_read = op_fused = 0;
        if (!WideResid::config_ok(c) || !name || !src.logit || !src.gain || !S || !rd || !out.x)
            return RAD_E_INVAL;
        const char* ln = nm.f("%s.logit", name);
        const char* gn = nm.f("%s_norm.weight", name);
        RAD_ARCH_TRY(map_copy(b, ln, src.logit));
        RAD_ARCH_TRY(map_copy(b, gn, src.gain));
        logit = decl_w(b, ln, RAD_F32, { c.streams }, RAD_ACCESS_PER_TOKEN, RAD_SHARD_NONE,
                       grp_layer(layer));
        gain = decl_w(b, gn, RAD_F32, { g.n_embd }, RAD_ACCESS_PER_TOKEN, RAD_SHARD_NONE,
                      grp_layer(layer));
        return logit && gain ? RAD_OK : RAD_E_INVAL;
    }
    bool i8g_fusable(const Geom& g) const {
        return out_act.q8_fed && out_act.q8_rot && out_act.cq() && out_act.cs() &&
               (out_act.cg() == 128 || out_act.cg() == 256) &&
               (g.n_embd % out_act.cg()) == 0;
    }
    /* The junction can fuse this port: its norm writes a bf16 plane alone, with no `1 + w`. */
    bool fusable(const Geom& g) const {
        return out_act.x && !out_act.cq() && !out_act.cs() && g.wadd == 0.0f;
    }
    bool fusable_hq8(const Geom& g) const {
        return out_act.x && out_act.q8_fed && out_act.q8_rot && out_act.q8 && out_act.s8 &&
               (out_act.g8 == 128 || out_act.g8 == 256) && g.n_embd % out_act.g8 == 0 &&
               g.wadd == 0.0f;
    }
    rad_buf y() const { return out_act.x; }
    int declare_ops(RadBuilder* b, const Geom& g) {
        op_read = op_fused = 0;
        if (out_act.q8_fed && out_act.q8_rot && out_act.cq() && out_act.cs() &&
            (out_act.cg() == 128 || out_act.cg() == 256) && (g.n_embd % out_act.cg()) == 0 &&
            rad_op_declared(b, "wres_read_had_quant_i8g")) {
            op_fused = rw(b, RAD_OP_OPT(b, "wres_read_had_quant_i8g",
                                        RAD_PARAMS(RAD_RANGE("M", 1, g.max_tok), RAD_INT("n", g.n_embd),
                                                   RAD_INT("streams", cfg.streams),
                                                   RAD_F64("eps", g.eps), RAD_F64("wadd", g.wadd),
                                                   RAD_INT("group", out_act.cg()),
                                                   RAD_STR("dtype", "bf16")),
                                        RAD_WEIGHTS(logit, gain)),
                          { S }, { out_act.cq(), out_act.cs(), out_act.x });
            if (op_fused) return RAD_OK;
        }
        op_read = rw(b, RAD_OP(b, "wres_read",
                               RAD_PARAMS(RAD_RANGE("M", 1, g.max_tok), RAD_INT("n", g.n_embd),
                                          RAD_INT("streams", cfg.streams),
                                          RAD_STR("dtype", "bf16")),
                               RAD_WEIGHTS(logit)),
                     { S }, { rd });
        if (!op_read) return RAD_E_INVAL;
        return norm.declare(b, g, gain, rd, out_act, g.n_embd);
    }
    int declare(RadBuilder* b, Names& nm, const Geom& g, const WideResid::Config& c, int layer,
                const char* name, const Src& src, rad_buf streams, rad_buf scratch,
                const ActQ& out) {
        RAD_ARCH_TRY(declare_weights(b, nm, g, c, layer, name, src, streams, scratch, out));
        return declare_ops(b, g);
    }
    void step(RadCtx* c, int64_t T) const {
        if (op_fused) {
            RAD_ISSUE_N(c, op_fused, T, brows(S, T), RAD_W(logit), RAD_W(gain),
                        brows(out_act.cq(), T), brows(out_act.cs(), T),
                        out_act.x ? brows(out_act.x, T) : RAD_NONE);
            return;
        }
        RAD_ISSUE_N(c, op_read, T, brows(S, T), RAD_W(logit), brows(rd, T));
        norm.step(c, T);
    }
};

/* Two WideRead ports over the same wide-residual state `S` fused into one launch
 * (`wres_read_had_quant_i8g_dual`), used on shortcut MoE blocks where both the mixer and
 * router read the pre-mixer streams back-to-back. */
struct WideReadDual {
    WideResid::Config cfg{};
    rad_weight logit0 = 0, gain0 = 0, logit1 = 0, gain1 = 0;
    rad_op     op = 0;
    ActQ       out0{}, out1{};
    rad_buf    S = 0;

    static bool can_fuse(RadBuilder* b, const Geom& g, const WideResid::Config& c,
                         const ActQ& a0, const ActQ& a1) {
        return WideResid::config_ok(c) && a0.q8_fed && a0.q8_rot && a0.cq() && a0.cs() &&
               (a0.cg() == 128 || a0.cg() == 256) && a1.q8_fed && a1.q8_rot && a1.cq() && a1.cs() &&
               a1.cg() == a0.cg() && (g.n_embd % a0.cg()) == 0 &&
               rad_op_declared(b, "wres_read_had_quant_i8g_dual") != 0;
    }

    bool active() const { return op != 0; }

    int declare(RadBuilder* b, Names& nm, const Geom& g, const WideResid::Config& c, int layer,
                const char* name0, const WideRead::Src& src0, const ActQ& o0,
                const char* name1, const WideRead::Src& src1, const ActQ& o1, rad_buf streams) {
        cfg = c;
        S = streams;
        out0 = o0;
        out1 = o1;
        op = 0;
        if (!can_fuse(b, g, c, o0, o1) || !name0 || !name1 || !src0.logit || !src0.gain ||
            !src1.logit || !src1.gain || !S || !o0.x || !o1.x)
            return RAD_E_INVAL;
        const char* ln0 = nm.f("%s.logit", name0);
        const char* gn0 = nm.f("%s_norm.weight", name0);
        const char* ln1 = nm.f("%s.logit", name1);
        const char* gn1 = nm.f("%s_norm.weight", name1);
        RAD_ARCH_TRY(map_copy(b, ln0, src0.logit));
        RAD_ARCH_TRY(map_copy(b, gn0, src0.gain));
        RAD_ARCH_TRY(map_copy(b, ln1, src1.logit));
        RAD_ARCH_TRY(map_copy(b, gn1, src1.gain));
        logit0 = decl_w(b, ln0, RAD_F32, { c.streams }, RAD_ACCESS_PER_TOKEN, RAD_SHARD_NONE,
                        grp_layer(layer));
        gain0  = decl_w(b, gn0, RAD_F32, { g.n_embd }, RAD_ACCESS_PER_TOKEN, RAD_SHARD_NONE,
                        grp_layer(layer));
        logit1 = decl_w(b, ln1, RAD_F32, { c.streams }, RAD_ACCESS_PER_TOKEN, RAD_SHARD_NONE,
                        grp_layer(layer));
        gain1  = decl_w(b, gn1, RAD_F32, { g.n_embd }, RAD_ACCESS_PER_TOKEN, RAD_SHARD_NONE,
                        grp_layer(layer));
        if (!logit0 || !gain0 || !logit1 || !gain1) return RAD_E_INVAL;
        op = rw(b, RAD_OP(b, "wres_read_had_quant_i8g_dual",
                          RAD_PARAMS(RAD_RANGE("M", 1, g.max_tok), RAD_INT("n", g.n_embd),
                                     RAD_INT("streams", c.streams),
                                     RAD_F64("eps", g.eps), RAD_F64("wadd", g.wadd),
                                     RAD_INT("group", o0.cg()),
                                     RAD_STR("dtype", "bf16")),
                          RAD_WEIGHTS(logit0, gain0, logit1, gain1)),
                { S }, { o0.cq(), o0.cs(), o0.x, o1.cq(), o1.cs(), o1.x });
        return op ? RAD_OK : RAD_E_INVAL;
    }

    void step(RadCtx* c, int64_t T) const {
        RAD_ISSUE_N(c, op, T, brows(S, T),
                    RAD_W(logit0), RAD_W(gain0), RAD_W(logit1), RAD_W(gain1),
                    brows(out0.cq(), T), brows(out0.cs(), T), brows(out0.x, T),
                    brows(out1.cq(), T), brows(out1.cs(), T), brows(out1.x, T));
    }
};


/* One write port with retention: S_k = gamma_k S_k + beta_k U, U = u (+ u2).
 * When `reduce` is true and two-rank exact `ar_wres_write` is available, fuses the branch
 * all-reduce (and optional local bf16 u + u2) into the wide-residual write in one launch. */
struct WideWrite {
    struct Src {
        const char* write_logit     = nullptr;   /* `...writer.write_logit` [streams] */
        const char* retention_logit = nullptr;   /* `...writer.discount.retention_logit` */
    };
    WideResid::Config cfg{};
    rad_weight wl = 0, rl = 0;
    rad_op     op = 0, op_add = 0, op_ar = 0;
    rad_buf    S = 0, u = 0, u2 = 0;
    int64_t    n_embd = 0;
    /* `u` or `u2` when it is still this rank's partial and the junction sums it over the ranks
     * (the producing block's reduction off); 0 when both are already summed. Set after declare. */
    rad_buf    red = 0;
    /* Steps of at most this many rows bring `red` already summed: its producer reduced it with a
     * message of its own (NemoChonkMoe's all_reduce2). Set after declare, before the junction. */
    int64_t    red_done = 0;

    bool       reduce = false;
    bool       fused_ar = false;

    static bool can_fuse_ar(RadBuilder* b, const Geom& g, const WideResid::Config& c) {
        if (g.world == 2)
            return g.wire_exact && (g.n_embd & 7) == 0 && c.streams >= 1 && c.streams <= 8 &&
                   rad_op_declared(b, "ar_wres_write") != 0;
        if (g.world == 4)
            return g.wire_exact && (g.n_embd & 63) == 0 && c.streams >= 1 && c.streams <= 8 &&
                   rad_op_declared(b, "ar_wres_write") != 0;
        return false;
    }

    /* `u2` 0 for a plain branch; the shortcut MoE passes its shared expert's output there.
     * Weights can be declared alone (`declare_weights`) so a WideJunction may fuse this write
     * with the following read port(s), or together with its op via `declare`. */
    int declare_weights(RadBuilder* b, Names& nm, const Geom& g, const WideResid::Config& c,
                        int layer, const char* name, const Src& src, rad_buf branch,
                        rad_buf branch2, rad_buf streams, bool reduce_in = false,
                        rad_buf red_buf = 0, int64_t red_done_in = 0) {
        (void)g;
        cfg = c;
        S = streams;
        u = branch;
        u2 = branch2;
        reduce = reduce_in;
        red = red_buf;
        red_done = red_done_in;
        op = 0;
        fused_ar = false;
        if (!WideResid::config_ok(c) || !name || !src.write_logit || !src.retention_logit || !S ||
            !u || u == S || u2 == S)
            return RAD_E_INVAL;
        const char* wn = nm.f("%s.write_logit", name);
        const char* rn = nm.f("%s.retention_logit", name);
        RAD_ARCH_TRY(map_copy(b, wn, src.write_logit));
        RAD_ARCH_TRY(map_copy(b, rn, src.retention_logit));
        wl = decl_w(b, wn, RAD_F32, { c.streams }, RAD_ACCESS_PER_TOKEN, RAD_SHARD_NONE,
                    grp_layer(layer));
        rl = decl_w(b, rn, RAD_F32, { c.streams }, RAD_ACCESS_PER_TOKEN, RAD_SHARD_NONE,
                    grp_layer(layer));
        return wl && rl ? RAD_OK : RAD_E_INVAL;
    }
    int declare_ops(RadBuilder* b, const Geom& g) {
        n_embd = g.n_embd;
        op = 0;
        op_add = 0;
        op_ar = 0;
        fused_ar = false;
        const rad_weight ws[] = { wl, rl };
        if (reduce && (!u2 || !red) && red_done == 0 && can_fuse_ar(b, g, cfg)) {
            const RadParam ps[] = { RAD_RANGE("M", 1, g.max_tok), RAD_INT("n", g.n_embd),
                                    RAD_INT("streams", cfg.streams),
                                    RAD_F64("max_forget", cfg.max_forget),
                                    RAD_INT("world_size", g.world), RAD_STR("dtype", "bf16") };
            op = rad_decl_op_optional(b, "ar_wres_write", ps, (int)(sizeof ps / sizeof ps[0]), ws, 2);
            if (op) {
                fused_ar = true;
            } else {
                if (u2) {
                    op_add = rw(b, RAD_OP(b, "add",
                                          RAD_PARAMS(RAD_RANGE("M", 1, g.max_tok),
                                                     RAD_INT("n", g.n_embd),
                                                     RAD_STR("dtype", "bf16")),
                                          RAD_NOWEIGHTS),
                                { u, u2 }, { u });
                    if (!op_add) return RAD_E_INVAL;
                }
                op_ar = decl_all_reduce(b, g, u);
                if (!op_ar) return RAD_E_INVAL;
                const RadParam wps[] = { RAD_RANGE("M", 1, g.max_tok), RAD_INT("n", g.n_embd),
                                         RAD_INT("streams", cfg.streams),
                                         RAD_F64("max_forget", cfg.max_forget),
                                         RAD_STR("dtype", "bf16") };
                op = rad_decl_op(b, "wres_write", wps, (int)(sizeof wps / sizeof wps[0]), ws, 2);
            }
        } else {
            if (reduce && !red) return RAD_E_UNSUPPORTED;
            const RadParam ps[] = { RAD_RANGE("M", 1, g.max_tok), RAD_INT("n", g.n_embd),
                                    RAD_INT("streams", cfg.streams),
                                    RAD_F64("max_forget", cfg.max_forget),
                                    RAD_STR("dtype", "bf16") };
            op = rad_decl_op(b, "wres_write", ps, (int)(sizeof ps / sizeof ps[0]), ws, 2);
        }
        if (u2 && !op_ar) op = rw(b, op, { u, u2, S }, { S });
        else              op = rw(b, op, { u, S }, { S });
        return op ? RAD_OK : RAD_E_INVAL;
    }
    int declare(RadBuilder* b, Names& nm, const Geom& g, const WideResid::Config& c, int layer,
                const char* name, const Src& src, rad_buf branch, rad_buf branch2,
                rad_buf streams, bool reduce_in = false, rad_buf red_buf = 0,
                int64_t red_done_in = 0) {
        RAD_ARCH_TRY(declare_weights(b, nm, g, c, layer, name, src, branch, branch2, streams,
                                     reduce_in, red_buf, red_done_in));
        return declare_ops(b, g);
    }
    void step(RadCtx* c, int64_t T) const {
        if (op_add) RAD_ISSUE_N(c, op_add, T, brows(u, T), brows(u2, T), brows(u, T));
        if (op_ar)  RAD_ISSUE_N(c, op_ar, T * n_embd, brows(u, T), RAD_NONE);
        RAD_ISSUE_N(c, op, T, brows(u, T), (u2 && !op_ar) ? brows(u2, T) : RAD_NONE,
                    RAD_W(wl), RAD_W(rl), brows(S, T));
    }
};

/* The final read port and the model's norm, into the plain bf16 plane the head gathers from. */
struct WideReadout {
    WideResid::Config cfg{};
    rad_weight logit = 0, gain = 0;
    rad_op     op_read = 0, op_norm = 0;
    rad_buf    S = 0, rd = 0, out = 0;

    int declare_weights(RadBuilder* b, Names& nm, const Geom& g, const WideResid::Config& c,
                         const char* logit_src, const char* gain_src, rad_buf streams,
                         rad_buf scratch, rad_buf hidden) {
        cfg = c;
        S = streams;
        rd = scratch;
        out = hidden;
        op_read = op_norm = 0;
        if (!WideResid::config_ok(c) || !logit_src || !gain_src || !S || !rd || !out)
            return RAD_E_INVAL;
        const char* ln = nm.f("output_read.logit");
        const char* gn = nm.f("output_norm.weight");
        RAD_ARCH_TRY(map_copy(b, ln, logit_src));
        RAD_ARCH_TRY(map_copy(b, gn, gain_src));
        logit = decl_w(b, ln, RAD_F32, { c.streams }, RAD_ACCESS_PER_TOKEN, RAD_SHARD_NONE,
                       grp_model());
        gain = decl_w(b, gn, RAD_F32, { g.n_embd }, RAD_ACCESS_PER_TOKEN, RAD_SHARD_NONE,
                      grp_model());
        return logit && gain ? RAD_OK : RAD_E_INVAL;
    }
    int declare_ops(RadBuilder* b, const Geom& g) {
        op_read = op_norm = 0;
        op_read = rw(b, RAD_OP(b, "wres_read",
                               RAD_PARAMS(RAD_RANGE("M", 1, g.max_tok), RAD_INT("n", g.n_embd),
                                          RAD_INT("streams", cfg.streams),
                                          RAD_STR("dtype", "bf16")),
                               RAD_WEIGHTS(logit)),
                     { S }, { rd });
        op_norm = rmsnorm_op(b, g.max_tok, g.n_embd, g.eps, gain, rd, out);
        return op_read && op_norm ? RAD_OK : RAD_E_INVAL;
    }
    int declare(RadBuilder* b, Names& nm, const Geom& g, const WideResid::Config& c,
                const char* logit_src, const char* gain_src, rad_buf streams, rad_buf scratch,
                rad_buf hidden) {
        RAD_ARCH_TRY(declare_weights(b, nm, g, c, logit_src, gain_src, streams, scratch, hidden));
        return declare_ops(b, g);
    }
    void step(RadCtx* c, int64_t T) const {
        RAD_ISSUE_N(c, op_read, T, brows(S, T), RAD_W(logit), brows(rd, T));
        RAD_ISSUE_N(c, op_norm, T, brows(rd, T), RAD_W(gain), brows(out, T));
    }
};

/* A wide-residual junction: the write closing one sublayer (or null at block 0's entry) and the
 * 1 or 2 read ports opening the next. When `wr` reduces over two ranks on the exact wire and the
 * read port(s) produce rotated int8 activations (group 128 or 256), fuses the all-reduce, write
 * and 1- or 2-port read + RMSNorm + FWHT128 + quantisation into one `ar_wres_write_read_had_quant_i8g`
 * launch with zero HBM re-read of S. Otherwise emits `wr` followed by `wres_read_had_quant_i8g_dual`
 * (when two fusable ports) or the individual read ops. */
struct WideJunction {
    const WideWrite*   w = nullptr;
    const WideRead*    r[2] = {};
    const WideReadout* ro = nullptr;
    Geom   gm{};
    rad_op op_arw = 0;      /* v2.11.0 2-rank ar_wres_write_read_had_quant_i8g */
    rad_op op_dual = 0;     /* v2.11.0 two-port wres_read_had_quant_i8g_dual */
    rad_op op_wrn_arw = 0;  /* ar_wres_write_read_rmsnorm[_had_quant_i8g] */
    rad_op op_wrn = 0;      /* wres_write_read_rmsnorm[_had_quant_i8g] */
    rad_op op_red = 0;      /* all_reduce of the write's `red` in front, or 0 */
    rad_buf red = 0, red2 = 0;   /* the summed branch, and the write's other one (or 0) */
    int64_t red_done = 0;        /* WideWrite::red_done */
    int64_t n_embd = 0, arw_rows = 0, q_group = 0;
    bool    hq8 = false;

    static bool can_fuse_ar_i8g(RadBuilder* b, const Geom& g, const WideResid::Config& c,
                                const WideWrite* wr, const WideRead* rd0, const WideRead* rd1,
                                const WideReadout* out = nullptr) {
        if (!wr || !wr->reduce || !rd0 || out) return false;
        if (wr->S != rd0->S || (rd1 && rd1->S != rd0->S)) return false;
        if (g.world != 2 || !g.wire_exact || !WideResid::config_ok(c)) return false;
        if (!rd0->i8g_fusable(g)) return false;
        if (rd1 && (!rd1->i8g_fusable(g) || rd1->out_act.cg() != rd0->out_act.cg())) return false;
        return rad_op_declared(b, "ar_wres_write_read_had_quant_i8g") != 0;
    }

    bool takes_arw(int64_t T) const {
        if (!op_wrn_arw || T < 1 || T > arw_rows || T <= red_done) return false;
        if (hq8 && (!r[0] || !w)) return false;
        if (!hq8 && !w) return false;
        if (gm.world == 2) return ar_wire_is_exact(gm, T);
        if (gm.world == 4) return gm.wire_exact || T * n_embd * 2 < gm.wire_min_bytes;
        return false;
    }

    /* `rd1` with `rd0` only; `out` (the readout) alone. Declared where step() issues it. */
    int declare(RadBuilder* b, const Geom& g, const WideResid::Config& c, WideWrite* wr,
                WideRead* rd0, WideRead* rd1, bool overlap = false, WideReadout* out = nullptr) {
        w = wr;
        r[0] = rd0;
        r[1] = rd1;
        ro = out;
        gm = g;
        op_arw = op_dual = op_wrn_arw = op_wrn = op_red = 0;
        arw_rows = q_group = 0;
        hq8 = false;
        red = red2 = 0;
        red_done = 0;
        if ((rd0 != nullptr) == (out != nullptr) || (rd1 && !rd0)) return RAD_E_INVAL;
        n_embd = g.n_embd;
        red = (wr && g.world > 1) ? wr->red : 0;
        if (red && red != wr->u && red != wr->u2) return RAD_E_INVAL;
        red2 = !red ? 0 : (red == wr->u ? wr->u2 : wr->u);
        red_done = red ? wr->red_done : 0;

        /* v2.11.0's 2-rank fused write+read+quant path, kept for Stage 1A parity. */
        if (can_fuse_ar_i8g(b, g, c, wr, rd0, rd1)) {
            const RadParam ps[] = {
                RAD_RANGE("M", 1, g.max_tok),
                RAD_INT("n", g.n_embd),
                RAD_INT("streams", c.streams),
                RAD_F64("max_forget", c.max_forget),
                RAD_F64("eps", g.eps),
                RAD_F64("wadd", g.wadd),
                RAD_INT("group", rd0->out_act.cg()),
                RAD_INT("world_size", g.world),
                RAD_STR("dtype", "bf16"),
                RAD_INT("overlap", 1),
            };
            rad_weight ws[6];
            int nw = 0;
            ws[nw++] = wr->wl;
            ws[nw++] = wr->rl;
            ws[nw++] = rd0->logit;
            ws[nw++] = rd0->gain;
            if (rd1) {
                ws[nw++] = rd1->logit;
                ws[nw++] = rd1->gain;
            }
            const int np = (int)(sizeof ps / sizeof ps[0]) - (overlap ? 0 : 1);
            op_arw = rad_decl_op_optional(b, "ar_wres_write_read_had_quant_i8g",
                                          ps, np, ws, nw);
            if (op_arw) {
                rad_buf ins[3];
                int nin = 0;
                ins[nin++] = wr->u;
                if (wr->u2) ins[nin++] = wr->u2;
                ins[nin++] = rd0->S;
                rad_buf outs[7];
                int nout = 0;
                outs[nout++] = rd0->S;
                outs[nout++] = rd0->out_act.cq();
                outs[nout++] = rd0->out_act.cs();
                if (rd0->out_act.x) outs[nout++] = rd0->out_act.x;
                if (rd1) {
                    outs[nout++] = rd1->out_act.cq();
                    outs[nout++] = rd1->out_act.cs();
                    if (rd1->out_act.x) outs[nout++] = rd1->out_act.x;
                }
                rad_op_reads(b, op_arw, ins, nin);
                rad_op_writes(b, op_arw, outs, nout);
                return RAD_OK;
            }
        }

        const bool wrn_env = [] {
            const char* e = std::getenv("RADIANCE_ML5_WRN_FUSE");
            return !e || !*e || std::strcmp(e, "0") != 0;
        }();
        const rad_buf S0 = rd0 ? rd0->S : (out ? out->S : 0);
        const bool same_s = S0 && (!rd1 || rd1->S == S0) && (!wr || wr->S == S0) &&
                            (!out || out->S == S0);
        const bool red_ok = !wr || !wr->reduce || red != 0;
        const bool fuse = wrn_env && red_ok && same_s && (!rd0 || rd0->fusable(g)) &&
                          (!rd1 || rd1->fusable(g)) && (!out || g.wadd == 0.0f) &&
                          rad_op_declared(b, "wres_write_read_rmsnorm") != 0;
        const bool fuse_q8 = wrn_env && red_ok && !fuse && same_s && rd0 && !out && rd0->fusable_hq8(g) &&
                             (!rd1 || (rd1->fusable_hq8(g) && rd1->out_act.g8 == rd0->out_act.g8)) &&
                             rad_op_declared(b, "wres_write_read_rmsnorm_had_quant_i8g") != 0;
        if (!fuse && !fuse_q8) {
            /* Fallback: the write's own ops, preceded by all_reduce of `red` unless the write
             * itself fuses it (2-rank or 4-rank ar_wres_write). */
            const bool wr_self_reduces = wr && wr->reduce && (!wr->u2 || !red) && red_done == 0 &&
                                         WideWrite::can_fuse_ar(b, g, wr->cfg);
            if (red && !wr_self_reduces) {
                op_red = decl_all_reduce(b, g, red);
                if (!op_red) return RAD_E_INVAL;
            }
            if (wr) RAD_ARCH_TRY(wr->declare_ops(b, g));
            if (rd1 && !out && WideReadDual::can_fuse(b, g, c, rd0->out_act, rd1->out_act)) {
                op_dual = rw(b, RAD_OP(b, "wres_read_had_quant_i8g_dual",

                                       RAD_PARAMS(RAD_RANGE("M", 1, g.max_tok), RAD_INT("n", g.n_embd),
                                                  RAD_INT("streams", c.streams),
                                                  RAD_F64("eps", g.eps), RAD_F64("wadd", g.wadd),
                                                  RAD_INT("group", rd0->out_act.cg()),
                                                  RAD_STR("dtype", "bf16")),
                                       RAD_WEIGHTS(rd0->logit, rd0->gain, rd1->logit, rd1->gain)),
                             { rd0->S },
                             { rd0->out_act.cq(), rd0->out_act.cs(), rd0->out_act.x,
                               rd1->out_act.cq(), rd1->out_act.cs(), rd1->out_act.x });
                if (op_dual) return RAD_OK;
            }
            if (rd0) RAD_ARCH_TRY(rd0->declare_ops(b, g));
            if (rd1) RAD_ARCH_TRY(rd1->declare_ops(b, g));
            if (out) RAD_ARCH_TRY(out->declare_ops(b, g));
            return RAD_OK;

        }

        hq8 = fuse_q8;
        q_group = hq8 ? rd0->out_act.g8 : 0;
        const char* op_name = hq8 ? "wres_write_read_rmsnorm_had_quant_i8g"
                                  : "wres_write_read_rmsnorm";
        const char* arw_name = hq8 ? "ar_wres_write_read_rmsnorm_had_quant_i8g"
                                   : "ar_wres_write_read_rmsnorm";
        const rad_buf S = S0;
        std::vector<RadParam> ps = { RAD_RANGE("M", 1, g.max_tok), RAD_INT("n", g.n_embd),
                                     RAD_INT("streams", c.streams), RAD_F64("eps", g.eps),
                                     RAD_STR("dtype", "bf16") };
        if (hq8) ps.push_back(RAD_INT("group", q_group));
        if (wr) ps.push_back(RAD_F64("max_forget", c.max_forget));
        std::vector<rad_weight> ws;
        if (wr) { ws.push_back(wr->wl); ws.push_back(wr->rl); }
        if (rd0) { ws.push_back(rd0->logit); ws.push_back(rd0->gain); }
        else     { ws.push_back(out->logit); ws.push_back(out->gain); }
        if (rd1) { ws.push_back(rd1->logit); ws.push_back(rd1->gain); }
        auto push_port_outs = [&](std::vector<rad_buf>& outs) {
            outs.push_back(rd0 ? rd0->y() : out->out);
            if (hq8) { outs.push_back(rd0->out_act.q8); outs.push_back(rd0->out_act.s8); }
            if (rd1) {
                outs.push_back(rd1->y());
                if (hq8) { outs.push_back(rd1->out_act.q8); outs.push_back(rd1->out_act.s8); }
            }
        };

        if (red && !red_done && (g.world == 2 || g.world == 4) && rad_op_declared(b, arw_name) != 0) {
            const int64_t cap = g.world == 2
                ? g.max_tok
                : std::min<int64_t>(g.max_tok, std::max<int64_t>(ar_wide_write_rows(g), 64));
            std::vector<RadParam> pa = ps;
            pa[0] = RAD_RANGE("M", 1, cap);
            pa.push_back(RAD_INT("world_size", g.world));
            op_wrn_arw = rad_decl_op_optional(b, arw_name, pa.data(), (int)pa.size(), ws.data(),
                                              (int)ws.size());
            if (op_wrn_arw) {
                arw_rows = cap;
                std::vector<rad_buf> in = { red }, outs = { red, S };
                if (red2) in.push_back(red2);
                in.push_back(S);
                push_port_outs(outs);
                rad_op_reads(b, op_wrn_arw, in.data(), (int)in.size());
                rad_op_writes(b, op_wrn_arw, outs.data(), (int)outs.size());
                if (g.world == 2 && g.wire_exact && cap == g.max_tok) return RAD_OK;
            }
        }
        if (red) {
            op_red = decl_all_reduce(b, g, red);
            if (!op_red) return RAD_E_INVAL;
        }
        op_wrn = rad_decl_op(b, op_name, ps.data(), (int)ps.size(), ws.data(), (int)ws.size());
        std::vector<rad_buf> in, outs;
        if (wr) { in.push_back(wr->u); if (wr->u2) in.push_back(wr->u2); }
        in.push_back(S);
        if (wr) outs.push_back(S);
        push_port_outs(outs);
        if (!op_wrn) return RAD_E_INVAL;
        rad_op_reads(b, op_wrn, in.data(), (int)in.size());
        rad_op_writes(b, op_wrn, outs.data(), (int)outs.size());
        return RAD_OK;
    }

    void step(RadCtx* c, int64_t T) const {
        if (op_arw) {
            RAD_ISSUE_N(c, op_arw, T,
                        brows(w->u, T), w->u2 ? brows(w->u2, T) : RAD_NONE,
                        RAD_W(w->wl), RAD_W(w->rl), brows(r[0]->S, T),
                        RAD_W(r[0]->logit), RAD_W(r[0]->gain),
                        brows(r[0]->out_act.cq(), T), brows(r[0]->out_act.cs(), T),
                        r[0]->out_act.x ? brows(r[0]->out_act.x, T) : RAD_NONE,
                        r[1] ? RAD_W(r[1]->logit) : RAD_NONE,
                        r[1] ? RAD_W(r[1]->gain) : RAD_NONE,
                        r[1] ? brows(r[1]->out_act.cq(), T) : RAD_NONE,
                        r[1] ? brows(r[1]->out_act.cs(), T) : RAD_NONE,
                        (r[1] && r[1]->out_act.x) ? brows(r[1]->out_act.x, T) : RAD_NONE);
            return;
        }
        if (takes_arw(T)) {
            const rad_buf S = r[0] ? r[0]->S : ro->S;
            const rad_buf y0 = r[0] ? r[0]->y() : ro->out;
            if (hq8) {
                RAD_ISSUE_N(c, op_wrn_arw, T, brows(red, T),
                            red2 ? brows(red2, T) : RAD_NONE,
                            RAD_W(w->wl), RAD_W(w->rl), brows(S, T),
                            RAD_W(r[0]->logit), RAD_W(r[0]->gain), brows(y0, T),
                            brows(r[0]->out_act.q8, T), brows(r[0]->out_act.s8, T),
                            r[1] ? RAD_W(r[1]->logit) : RAD_NONE,
                            r[1] ? RAD_W(r[1]->gain) : RAD_NONE,
                            r[1] ? brows(r[1]->y(), T) : RAD_NONE,
                            r[1] ? brows(r[1]->out_act.q8, T) : RAD_NONE,
                            r[1] ? brows(r[1]->out_act.s8, T) : RAD_NONE);
            } else {
                RAD_ISSUE_N(c, op_wrn_arw, T, brows(red, T),
                            red2 ? brows(red2, T) : RAD_NONE,
                            RAD_W(w->wl), RAD_W(w->rl), brows(S, T),
                            RAD_W(r[0] ? r[0]->logit : ro->logit),
                            RAD_W(r[0] ? r[0]->gain : ro->gain),
                            brows(y0, T), r[1] ? RAD_W(r[1]->logit) : RAD_NONE,
                            r[1] ? RAD_W(r[1]->gain) : RAD_NONE,
                            r[1] ? brows(r[1]->y(), T) : RAD_NONE);
            }
            return;
        }
        if (op_red && T > red_done)
            RAD_ISSUE_N(c, op_red, T * n_embd, brows(red, T), RAD_NONE);
        if (op_wrn) {
            const rad_buf S = r[0] ? r[0]->S : ro->S;
            const rad_buf y0 = r[0] ? r[0]->y() : ro->out;
            if (hq8) {
                RAD_ISSUE_N(c, op_wrn, T, w ? brows(w->u, T) : RAD_NONE,
                            w && w->u2 ? brows(w->u2, T) : RAD_NONE,
                            w ? RAD_W(w->wl) : RAD_NONE, w ? RAD_W(w->rl) : RAD_NONE,
                            brows(S, T), RAD_W(r[0]->logit), RAD_W(r[0]->gain),
                            brows(y0, T), brows(r[0]->out_act.q8, T),
                            brows(r[0]->out_act.s8, T),
                            r[1] ? RAD_W(r[1]->logit) : RAD_NONE,
                            r[1] ? RAD_W(r[1]->gain) : RAD_NONE,
                            r[1] ? brows(r[1]->y(), T) : RAD_NONE,
                            r[1] ? brows(r[1]->out_act.q8, T) : RAD_NONE,
                            r[1] ? brows(r[1]->out_act.s8, T) : RAD_NONE);
            } else {
                RAD_ISSUE_N(c, op_wrn, T, w ? brows(w->u, T) : RAD_NONE,
                            w && w->u2 ? brows(w->u2, T) : RAD_NONE,
                            w ? RAD_W(w->wl) : RAD_NONE, w ? RAD_W(w->rl) : RAD_NONE,
                            brows(S, T), RAD_W(r[0] ? r[0]->logit : ro->logit),
                            RAD_W(r[0] ? r[0]->gain : ro->gain), brows(y0, T),
                            r[1] ? RAD_W(r[1]->logit) : RAD_NONE,
                            r[1] ? RAD_W(r[1]->gain) : RAD_NONE,
                            r[1] ? brows(r[1]->y(), T) : RAD_NONE);
            }
            return;
        }
        if (w) w->step(c, T);
        if (op_dual) {
            RAD_ISSUE_N(c, op_dual, T, brows(r[0]->S, T),
                        RAD_W(r[0]->logit), RAD_W(r[0]->gain),
                        RAD_W(r[1]->logit), RAD_W(r[1]->gain),
                        brows(r[0]->out_act.cq(), T), brows(r[0]->out_act.cs(), T),
                        r[0]->out_act.x ? brows(r[0]->out_act.x, T) : RAD_NONE,
                        brows(r[1]->out_act.cq(), T), brows(r[1]->out_act.cs(), T),
                        r[1]->out_act.x ? brows(r[1]->out_act.x, T) : RAD_NONE);
            return;
        }
        if (r[0]) r[0]->step(c, T);
        if (r[1]) r[1]->step(c, T);
        if (ro) ro->step(c, T);
    }
};

}  /* namespace arch */
}  /* namespace rad */

#endif /* RAD_NEMOCHONK_WIDE_RESID_H */
