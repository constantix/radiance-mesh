/* hyv4flash_dfly21_test.cpp -- declared graph and query pass checks for Hy4.1-flash DFly2.1
 * (fuse012, sample_from_anchor, dfly_rms_norm_eps, logit_correction with slot_scale, coupled
 * proposals, short block, IQ8R linears, and config refusals) alongside legacy DFly2 compatibility.
 * Asserted statically against the recording builder of arch_fakes.h. */
#define RAD_ARCH_NO_EXPORTS 1

#include "arch_fakes.h"
#include "rad_test.h"

extern "C" int rad_op_domain(RadCtx*, rad_op) { return RAD_DOMAIN_DEVICE; }

#include "../arch/hyv4flash/hyv4flash.cpp"

#include <cmath>
#include <string>
#include <vector>

namespace {

using rad::arch::RAD_I8_GROUP_WIDE;
using rad_fake::build_ctx;
using rad_fake::count_issued;
using rad_fake::count_op;
using rad_fake::find_w;
using rad_fake::issued_ops;
using rad_fake::kit;
using rad_fake::pint;
using rad_fake::query_pass;
using rad_fake::run_passes;
using rad_fake::spec_ctx;

RadEncoding make_bf16_enc() { return rad_enc_plain(RAD_BF16); }

RadEncoding make_iq8r_enc() {
    RadEncoding e{};
    rad_enc_clear(&e);
    rad_enc_copy_str(e.scheme, "affine");
    rad_enc_copy_str(e.transform, "fwht128");
    rad_enc_add_plane(&e, "codes", RAD_I8, 1, 1);
    rad_enc_add_plane(&e, "scale", RAD_U8, 1, RAD_I8_GROUP_WIDE);
    rad_enc_add_plane(&e, "scale.1", RAD_BF16, 1, 0);
    return e;
}

MetaKV make_hy4_meta(bool dfly21, int lc_slots = 7) {
    RadModelMeta m{};
    m.arch_id = "hyv4flash";
    m.name = dfly21 ? "hy41-flash-unit" : "hy4-flash-unit";
    m.quant = "";
    m.n_layers = 4;
    m.n_embd = 512;
    m.n_head = 8;
    m.n_head_kv = 8;
    m.head_dim = 128;
    m.n_ff = 512;
    m.n_vocab = 256;
    m.n_ctx_train = 4096;
    m.n_expert = 4;
    m.n_expert_used = 2;
    m.rms_eps = 1e-6f;
    m.rope_theta = 1e4f;
    m.rope_scale = 1.0f;

    MetaKV k(m);
    k.set("hc_mult", "2")
        .set("q_lora_rank", "512")
        .set("kv_lora_rank", "512")
        .set("num_attention_heads", "8")
        .set("qk_nope_head_dim", "64")
        .set("qk_rope_head_dim", "64")
        .set("v_head_dim", "64")
        .set("intermediate_size", "512")
        .set("moe_intermediate_size", "512")
        .set("routed_expert_hidden_size", "512")
        .set("n_shared_experts", "1")
        .set("num_experts_per_tok", "2")
        .set("routed_scaling_factor", "1.0")
        .set("swiglu_limit", "7.0")
        .set("norm_topk_prob", "1")
        .set("sliding_window", "16")
        .set("index_n_heads", "4")
        .set("index_head_dim", "128")
        .set("compressed_indexer_compress_ratio", "4")
        .set("compressed_indexer_group_topk", "2")
        .set("use_mla", "1")
        .set("gated_mla", "1")
        .set("learnable_sink", "1")
        .set("sandwich_norm", "1")
        .set("enable_ihc", "1")
        .set("use_dsa", "1")
        .set("use_compressed_indexer", "1")
        .set("attention_bias", "0")
        .set("moe_router_use_sigmoid", "1")
        .set("moe_router_enable_expert_bias", "1")
        .set("layer_types",
             "sliding_attention deepseek_sparse_attention sliding_attention deepseek_sparse_attention")
        .set("mlp_layer_types", "dense sparse sparse sparse")
        .set("dfly_num_hidden_layers", "1")
        .set("dfly_mask_token_id", "1")
        .set("dfly_context_local_window", "0")
        .set("dfly_target_index_topk", "8")
        .set("dfly_target_kv_layers", "3")
        .set("dfly_target_index_layer", "3");

    if (dfly21) {
        k.set("dfly_block_size", "8")
            .set("dfly_sample_from_anchor", "1")
            .set("dfly_rms_norm_eps", "1e-5")
            .set("dfly_mtp_fusion", "fuse012")
            .set("dfly_use_mtp_fuse012", "1")
            .set("dfly_enable_hidden_correction", "0")
            .set("dfly_enable_logit_correction", "1")
            .set("dfly_logit_correction_rank", "128")
            .set("dfly_logit_correction_intermediate_size", "512")
            .set("dfly_logit_correction_num_slots", std::to_string(lc_slots).c_str())
            .set("dfly_enable_confidence_head", "1")
            .set("dfly_confidence_head_with_lc", "1")
            .set("dfly_intermediate_size", "1536")
            .set("dfly_mlp_type", "dense")
            .set("dfly_attn_causal", "1")
            .set("dfly_enable_ihc", "0")
            .set("dfly_has_own_lm_head", "0");
    }
    return k;
}

void add_bf16_experts(RadBuilder& b) {
    b.encs.push_back({ "ffn_gate_up_exps.", make_bf16_enc() });
    b.encs.push_back({ "ffn_down_exps.", make_bf16_enc() });
}

void add_dfly21_iq8r_encs(RadBuilder& b) {
    const RadEncoding iq8r = make_iq8r_enc();
    const RadEncoding bf = make_bf16_enc();
    b.encs.push_back({ "dfly.blk.0.attn_q_a.weight", iq8r });
    b.encs.push_back({ "dfly.blk.0.attn_q_b.weight", iq8r });
    b.encs.push_back({ "dfly.blk.0.attn_gate.weight", iq8r });
    b.encs.push_back({ "dfly.blk.0.attn_output.weight", iq8r });
    b.encs.push_back({ "dfly.blk.0.ffn_gate_up.weight", iq8r });
    b.encs.push_back({ "dfly.blk.0.ffn_down.weight", iq8r });
    b.encs.push_back({ "dfly.fusion.weight", iq8r });
    b.encs.push_back({ "dfly.logit_correct_gate.weight", iq8r });
    b.encs.push_back({ "dfly.logit_correct_up.weight", iq8r });
    b.encs.push_back({ "dfly.logit_correct_down.weight", iq8r });
    b.encs.push_back({ "dfly.logit_correct_out.weight", bf });
    b.encs.push_back({ "ffn_gate_up_exps.", bf });
    b.encs.push_back({ "ffn_down_exps.", bf });
    b.encs.push_back({ ".", bf });
}

}  /* namespace */

TEST(dfly21_manifest_and_forward_tp1_tp2) {
    for (int world : { 1, 2 }) {
        for (int rank = 0; rank < world; ++rank) {
            MetaKV mk = make_hy4_meta(/*dfly21=*/true, /*lc_slots=*/7);
            const RadModelMeta* meta = mk.meta();
            RadBuilder b{};
            b.kv_block = 4;
            add_bf16_experts(b);

            RadBuildCtx ctx = spec_ctx(rank, world, 7);
            CHECK_EQ(hyv4flash::declare(&b, meta, &ctx), RAD_OK);
            CHECK_EQ(b.drafter.kind, RAD_DRAFT_BLOCK);
            CHECK_EQ(b.drafter_name, std::string("dfly2.1"));
            CHECK_EQ(b.drafter.depth, 7);
            CHECK_EQ(b.drafter.block, 7);
            CHECK_EQ(b.drafter_short, 4);

            const RecWeight* g1 = find_w(b, "dfly.fusion_gate1");
            const RecWeight* g2 = find_w(b, "dfly.fusion_gate2");
            const RecWeight* lcg = find_w(b, "dfly.logit_correct_gate.weight");
            const RecWeight* lcu = find_w(b, "dfly.logit_correct_up.weight");
            const RecWeight* lcd = find_w(b, "dfly.logit_correct_down.weight");
            const RecWeight* lco = find_w(b, "dfly.logit_correct_out.weight");
            const RecWeight* lcs = find_w(b, "dfly.logit_correct_slot_scale");
            const RecWeight* conf = find_w(b, "dfly.confidence.weight");
            CHECK(g1 && g1->d.shape[0] == 512);
            CHECK(g2 && g2->d.shape[0] == 512);
            CHECK(lcg && lcg->d.shape[0] == 512 / world && lcg->d.shape[1] == 1024);
            CHECK(lcu && lcu->d.shape[0] == 512 / world && lcu->d.shape[1] == 1024);
            CHECK(lcd && lcd->d.shape[0] == 128 && lcd->d.shape[1] == 512 / world);
            CHECK(lco && lco->d.shape[0] == 256 / world && lco->d.shape[1] == 128);
            CHECK(lcs && lcs->d.shape[0] == 7);
            CHECK(conf && conf->d.shape[0] == 1 && conf->d.shape[1] == 640);
            CHECK(find_w(b, "dfly.correct_gate.weight") == nullptr);

            int scalar_mul = 0;
            bool has_eps_1e5 = false;
            for (const auto& op : b.ops) {
                if (op.op == "mul_weight" && pint(&op, "scalar") == 1) ++scalar_mul;
                if (op.op == "rmsnorm") {
                    for (const auto& p : op.p)
                        if (p.key == "eps" && std::abs(p.dval - 1e-5) < 1e-9) has_eps_1e5 = true;
                }
            }
            CHECK_EQ(scalar_mul, 7);
            CHECK(has_eps_1e5);

            auto dec = kit(b, { 1, 1 }, {});
            for (size_t i = 0; i < dec->pos.size(); ++i) dec->pos[i] = 16;
            auto d_ctx = rad_fake::context_pass(b, *dec);
            auto d_full = query_pass(b, 2, 7, 7);
            auto d_short = query_pass(b, 2, 4, 4);
            std::vector<int32_t> anchors = { 0, 1 };
            d_full->b.anchor_rows = anchors.data();
            d_short->b.anchor_rows = anchors.data();

            auto vf = run_passes(b, hyv4flash::step, { d_ctx.get(), d_full.get() }, rank, world);
            CHECK_PASSES(b, vf);
            const auto ops_full = issued_ops(b, *vf[1]);
            CHECK_EQ(count_issued(ops_full, "logits_gemm"), 1);
            CHECK_EQ(count_issued(ops_full, "row_topk"), 7);
            CHECK_EQ(count_issued(ops_full, "mul_weight"), 10);
            CHECK_EQ(count_issued(ops_full, "all_gather"), world > 1 ? 7 : 0);
            CHECK_EQ(count_issued(ops_full, "row_topk_merge"), world > 1 ? 7 : 0);

            auto vs = run_passes(b, hyv4flash::step, { d_ctx.get(), d_short.get() }, rank, world);
            CHECK_PASSES(b, vs);
            const auto ops_short = issued_ops(b, *vs[1]);
            CHECK_EQ(count_issued(ops_short, "logits_gemm"), 1);
            CHECK_EQ(count_issued(ops_short, "row_topk"), 4);
            CHECK_EQ(count_issued(ops_short, "mul_weight"), 7);
        }
    }
}

TEST(dfly21_single_sequence_uses_anchor_slot_zero) {
    MetaKV mk = make_hy4_meta(/*dfly21=*/true, /*lc_slots=*/7);
    const RadModelMeta* meta = mk.meta();
    RadBuilder b{};
    b.kv_block = 4;
    add_bf16_experts(b);

    RadArchProbe pr{};
    CHECK_EQ(hyv4flash::probe(meta, &pr), RAD_OK);
    CHECK_EQ(pr.draft_depth, 0);
    CHECK_EQ(pr.draft_depth_fixed, 1);

    RadBuildCtx ctx = spec_ctx(0, 1, 7);
    CHECK_EQ(hyv4flash::declare(&b, meta, &ctx), RAD_OK);

    /* op_rowk_1 must start at slot_offset=0 (not 1) so single-sequence drafting reads z[0..6]. */
    bool found_rowk1_zero = false;
    for (const auto& op : b.ops) {
        if (op.op == "iota" && pint(&op, "start") == 0 && pint(&op, "step") == 1)
            found_rowk1_zero = true;
    }
    CHECK(found_rowk1_zero);

    auto d_single = query_pass(b, 1, 7, 7);
    std::vector<int32_t> anchors = { 0 };
    d_single->b.anchor_rows = anchors.data();
    RadCtx kc{};
    kc.b = &b;
    kc.rank = 0;
    kc.world = 1;
    CHECK_EQ(hyv4flash::pass_key(&kc, &d_single->b, nullptr), 9u);
    auto v = run_passes(b, hyv4flash::step, { d_single.get() }, 0, 1);
    CHECK_PASSES(b, v);
    CHECK_EQ(count_issued(issued_ops(b, *v[0]), "logits_gemm"), 1);
    CHECK_EQ(count_issued(issued_ops(b, *v[0]), "row_topk"), 7);
}

TEST(dfly21_iq8r_coupled_and_no_slot_scale) {
    /* 1. IQ8R correction linears + BF16 out_proj + coupled drafting at TP2. */
    for (int rank = 0; rank < 2; ++rank) {
        MetaKV mk = make_hy4_meta(/*dfly21=*/true, /*lc_slots=*/7);
        const RadModelMeta* meta = mk.meta();
        RadBuilder b{};
        b.kv_block = 4;
        add_dfly21_iq8r_encs(b);

        RadBuildCtx ctx = spec_ctx(rank, 2, 7);
        ctx.draft_coupling = 1;
        CHECK_EQ(hyv4flash::declare(&b, meta, &ctx), RAD_OK);
        CHECK_EQ(count_op(b, "mtp_couple_propose"), 7);

        auto d_full = query_pass(b, 2, 7, 7);
        auto d_short = query_pass(b, 2, 4, 4);
        std::vector<int32_t> anchors = { 0, 1 };
        std::vector<int32_t> seq_ids = { 0, 1 };
        d_full->b.anchor_rows = anchors.data();
        d_full->b.seq_ids = seq_ids.data();
        d_short->b.anchor_rows = anchors.data();
        d_short->b.seq_ids = seq_ids.data();

        auto vf = run_passes(b, hyv4flash::step, { d_full.get() }, rank, 2);
        CHECK_PASSES(b, vf);
        CHECK_EQ(count_issued(issued_ops(b, *vf[0]), "mtp_couple_propose"), 7);

        auto vs = run_passes(b, hyv4flash::step, { d_short.get() }, rank, 2);
        CHECK_PASSES(b, vs);
        CHECK_EQ(count_issued(issued_ops(b, *vs[0]), "mtp_couple_propose"), 4);
    }

    /* 2. num_slots=0 omits slot_scale and runs cleanly. */
    {
        MetaKV mk = make_hy4_meta(/*dfly21=*/true, /*lc_slots=*/0);
        const RadModelMeta* meta = mk.meta();
        RadBuilder b{};
        b.kv_block = 4;
        add_bf16_experts(b);

        RadBuildCtx ctx = spec_ctx(0, 1, 7);
        CHECK_EQ(hyv4flash::declare(&b, meta, &ctx), RAD_OK);
        CHECK_EQ(b.drafter.kind, RAD_DRAFT_BLOCK);
        CHECK(find_w(b, "dfly.logit_correct_slot_scale") == nullptr);

        auto d_full = query_pass(b, 2, 7, 7);
        std::vector<int32_t> anchors = { 0, 1 };
        d_full->b.anchor_rows = anchors.data();
        auto vf = run_passes(b, hyv4flash::step, { d_full.get() }, 0, 1);
        CHECK_PASSES(b, vf);
        CHECK_EQ(count_issued(issued_ops(b, *vf[0]), "mul_weight"), 3);
    }
}

/* Hy4.1-flash-INT4: block-fp8 gates, output projections, q_b and draft MLPs, w4a8 experts, int8
 * correction linears and the draft's own fp8 head. q_b runs whole and its output is copied apart;
 * every fp8 GEMM has a quantiser of its own in front; the draft's base logits come from its head. */
TEST(hy41_int4_block_fp8_linears_and_own_draft_head) {
    auto affine = [](uint32_t codes, int64_t br) {
        RadEncoding e{};
        rad_enc_clear(&e);
        rad_enc_copy_str(e.scheme, "affine");
        rad_enc_add_plane(&e, "codes", codes, 1, 1);
        rad_enc_add_plane(&e, "scale", RAD_BF16, br, 128);
        return e;
    };
    for (int world : { 1, 2 }) {
        for (int rank = 0; rank < world; ++rank) {
            MetaKV mk = make_hy4_meta(/*dfly21=*/true, /*lc_slots=*/7);
            mk.set("dfly_has_own_lm_head", "1");
            const RadModelMeta* meta = mk.meta();
            RadBuilder b{};
            b.kv_block = 4;
            const RadEncoding fp8 = affine(RAD_F8E4M3, 128), w4 = affine(RAD_I4, 1),
                              w8 = affine(RAD_I8, 1);
            for (const char* n : { "attn_q_b.weight", "attn_gate.weight", "attn_output.weight",
                                   "dfly.blk.0.ffn_gate_up.weight", "dfly.blk.0.ffn_down.weight",
                                   "dfly.output.weight" })
                b.encs.push_back({ n, fp8 });
            b.encs.push_back({ "ffn_gate_up_exps.", w4 });
            b.encs.push_back({ "ffn_down_exps.", w4 });
            for (const char* n : { "dfly.logit_correct_gate.weight", "dfly.logit_correct_up.weight",
                                   "dfly.logit_correct_down.weight", "dfly.logit_correct_out.weight" })
                b.encs.push_back({ n, w8 });

            RadBuildCtx ctx = spec_ctx(rank, world, 7);
            CHECK_EQ(hyv4flash::declare(&b, meta, &ctx), RAD_OK);
            CHECK_EQ(b.drafter.kind, RAD_DRAFT_BLOCK);
            const RecWeight* qb = find_w(b, "blk.1.attn_q_b.weight");
            CHECK(qb && qb->d.shape[0] == 1024 / world && qb->d.shape[1] == 512);
            CHECK(find_w(b, "blk.1.attn_q_nope.weight") == nullptr);
            const RecWeight* hd = find_w(b, "dfly.output.weight");
            CHECK(hd && hd->d.dtype == RAD_F8E4M3 && hd->d.shape[0] == 256 / world);

            auto dec = kit(b, { 1, 1 }, {});
            for (size_t i = 0; i < dec->pos.size(); ++i) dec->pos[i] = 16;
            auto d_ctx = rad_fake::context_pass(b, *dec);
            auto d_full = query_pass(b, 2, 7, 7);
            std::vector<int32_t> anchors = { 0, 1 };
            d_full->b.anchor_rows = anchors.data();
            auto v = run_passes(b, hyv4flash::step, { dec.get(), d_ctx.get(), d_full.get() }, rank,
                                world);
            CHECK_PASSES(b, v);
            /* the trunk: q_b, gate and o_proj a layer */
            const auto trunk = issued_ops(b, *v[0]);
            CHECK_EQ(count_issued(trunk, "gemm_nt_q"), 3 * 4);
            /* one in front of each, and the latent's in front of each MoE layer's experts */
            CHECK_EQ(count_issued(trunk, "quant_act_fp8"), 3 * 4 + 3);
            /* the query pass: a layer's five (q_b, gate, o_proj, gate_up, down) and the head */
            const auto q = issued_ops(b, *v[2]);
            CHECK_EQ(count_issued(q, "logits_gemm"), 0);
            CHECK_EQ(count_issued(q, "quant_act_fp8"), 6);
            CHECK_EQ(count_issued(q, "row_topk"), 7);
        }
    }
}


TEST(dfly21_invalid_config_is_refused_cleanly) {
    auto check_declined = [](const RadModelMeta* meta, int spec_depth, const char* needle) {
        RadBuilder b{};
        b.kv_block = 4;
        add_bf16_experts(b);
        RadBuildCtx ctx = spec_ctx(0, 1, spec_depth);
        int rc = RAD_OK;
        const std::string err = stderr_of([&] { rc = hyv4flash::declare(&b, meta, &ctx); });
        CHECK_EQ(rc, RAD_OK);
        CHECK_EQ(b.drafter.kind, RAD_DRAFT_NONE);
        CHECK(err.find(needle) != std::string::npos);
    };

    {
        MetaKV mk = make_hy4_meta(/*dfly21=*/true, 7);
        const RadModelMeta* meta = mk.meta();
        check_declined(meta, 1, "dfly_sample_from_anchor");
        check_declined(meta, 8, "--num-speculative-tokens 8");
    }
    {
        MetaKV mk = make_hy4_meta(/*dfly21=*/true, 7);
        mk.set("dfly_enable_hidden_correction", "1");
        check_declined(mk.meta(), 7, "dfly_enable_hidden_correction");
    }
    {
        MetaKV mk = make_hy4_meta(/*dfly21=*/true, 5);
        check_declined(mk.meta(), 7, "dfly_logit_correction_num_slots");
    }
    {
        MetaKV mk = make_hy4_meta(/*dfly21=*/true, 7);
        mk.set("dfly_has_own_lm_head", "1");
        mk.set("dfly_enable_logit_correction", "0");

        check_declined(mk.meta(), 7, "dfly_has_own_lm_head");
    }
    {
        MetaKV mk = make_hy4_meta(/*dfly21=*/true, 7);
        mk.set("dfly_mtp_fusion", "unknown");
        check_declined(mk.meta(), 7, "dfly_mtp_fusion");
    }
}

TEST(dfly2_legacy_manifest_and_forward_unchanged) {
    MetaKV mk = make_hy4_meta(/*dfly21=*/false);
    const RadModelMeta* meta = mk.meta();
    RadBuilder b{};
    b.kv_block = 4;
    add_bf16_experts(b);

    RadBuildCtx ctx = spec_ctx(0, 1, 5);
    CHECK_EQ(hyv4flash::declare(&b, meta, &ctx), RAD_OK);
    CHECK_EQ(b.drafter.kind, RAD_DRAFT_BLOCK);
    CHECK_EQ(b.drafter_name, std::string("dfly2"));
    CHECK_EQ(b.drafter.depth, 5);
    CHECK_EQ(b.drafter.block, 6);
    CHECK_EQ(b.drafter_short, 4);
    CHECK(find_w(b, "dfly.correct_gate.weight") != nullptr);
    CHECK(find_w(b, "dfly.logit_correct_gate.weight") == nullptr);
    CHECK(find_w(b, "dfly.fusion_gate1") == nullptr);

    auto d_full = query_pass(b, 2, 6, 5);
    std::vector<int32_t> anchors = { 0, 1 };
    d_full->b.anchor_rows = anchors.data();
    auto v = run_passes(b, hyv4flash::step, { d_full.get() }, 0, 1);
    CHECK_PASSES(b, v);
    CHECK_EQ(count_issued(issued_ops(b, *v[0]), "logits_gemm"), 5);
}

RAD_TEST_MAIN()
