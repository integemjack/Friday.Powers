// 投机解码（0.5，先做 MTP；docs/llm-design.md §6）。照 llama.cpp b13132 的 tools/server/server-context.cpp 与
// common/speculative.cpp（MIT License，Copyright (c) 2023-2026 The ggml authors）的做法接进调度器：
//   - 草稿：每步组批之前，生成中的请求各用 MTP 头接着「上一步采样出来的 token」往下猜几个（common_speculative_draft，
//     多个请求一起跑），猜完把草稿上下文里草稿那段删掉；
//   - 验证：[上一步采样的, 草稿 1..n] 和预填放进同一批（每项都要 logits），算完逐个位置用请求自己的采样器采样、和草稿比，
//     对上就接着、对不上（或 EOG）就停——采样器调用的次数、顺序和不开时一样，出的字一样；
//   - 回退：没对上的那几个 token 的 KV 删掉（目标上下文 + 草稿上下文）。纯注意力模型（PART）随便删；混合模型
//     （Qwen3.5 / Qwen4 的 DeltaNet）靠 llama 的 n_rs_seq：最后一个 ubatch 的投影输入留着，删几个就只重放留下的那几个
//     （rs_replay，同 Strata 的做法），所以每个序列每步的草稿 ≤ n_rs_seq、只回退一次；
//   - 账本：草稿不进账本，只把对上的追加进去（不改「代」，基数树只接新的那段）；
//   - MTP 要跟上目标模型：每批算完都把这批的 token 配上目标模型的隐藏状态喂给草稿上下文（common_speculative_process），
//     序列的增删拷贝经 MirroredMemory 同步到草稿上下文（对不上只影响接受率，不影响出的字）；
//   - 草稿多长（DraftPolicy）：按实测的接受率和每步用时挑每秒出字最多的长度，不划算就不起草（内存紧、专家要从 SSD 读的
//     MoE 机器上，验证几个 token 要多读好几倍专家，反而更慢）。
#pragma once

#include "internal.h"

#include "speculative.h"

#include <memory>
#include <string>
#include <vector>

namespace flr {

/// 权重比放得下它的内存（系统内存 + 独立显卡的显存）的 85% 还大：每步都要从硬盘读专家 / 层，自动时不开投机解码——
/// 验证几个 token 就要多读几批专家（16 GB 的 M1 跑 23 GB 的 Qwen4：每多验证一个多 50 ms，只有代码这种好猜的划算，
/// llm-design.md §6.6），挑长度多半挑 0，开着还白花预热、试探，MTP 层也多占内存（Q4_K 的专家重新打包成匿名内存）。
/// memoryBytes 为 0（量不到）时不管
bool weightsExceedMemory(uint64_t weightBytes, uint64_t memoryBytes);

/// 草稿长度怎么挑（纯逻辑，tests/test_speculative.cpp）。
///   - 接受率：a[k] = 第 k 个草稿在前 k−1 个都对上时也对上的概率（滑动平均），期望每步出字 E(n) = 1 + Σ_{k≤n} Π_{j≤k} a[j]；
///   - 每步用时：按「这一步生成中的请求数」分档、每档每个长度 n 一个滑动平均（起草 + 验证 + 采样，只记没有预填的步）；
///   - 挑 E(n) / T(n) 最大的 n（0 = 不起草）。每档先把每个长度轮着各试 warmup 次，之后每 exploreEvery 步试一下当前最好的
///     相邻长度（接受率和用时会变：换了话题、别的程序占了内存）；不起草时隔一段试一次 1（probeEvery 步起、每试一次没变好
///     间隔翻倍到 probeMax；试的那步单看就比不起草划算时下一步接着试，几步之内就能挑回来，挑回来了间隔才退回 probeEvery）；
///   - 不起草时 MTP 也不跟（wantsSync）：省掉每步 MTP 那一层（专家在 CPU 上的 MoE 一步要多花几十到一百多毫秒），试之前
///     syncAhead 步先跟上，草稿才有上下文。T(0) 记的是不跟上的用时（调用方扣掉跟上的那段）。
class DraftPolicy {
public:
    struct Config {
        /// 最长草稿（== n_rs_seq）
        int maxDraft = 3;
        /// 每档每个长度先试几步
        int warmup = 3;
        int exploreEvery = 16;
        int probeEvery = 32;
        int probeMax = 1024;
        /// 用时、接受率的滑动平均系数
        double timeAlpha = 0.2;
        double acceptAlpha = 0.05;
        /// 接受率的初值（还没起草过）
        double acceptPrior = 0.6;
        /// 不起草时，试之前提前几步让 MTP 跟上
        int syncAhead = 8;
    };

    explicit DraftPolicy(Config config);

    /// 这一步每个生成中的请求最多起草几个（0 = 不起草）
    int choose(int generating);
    /// 一步做完（没有预填）：这一步给的长度 n、生成中的请求数、用时（微秒）
    void recordStep(int n, int generating, int64_t us);
    /// 一个请求这一步：起草了 drafted 个，前 accepted 个对上了
    void recordAcceptance(int drafted, int accepted);
    /// 这一步（choose 之后）要不要让 MTP 跟上：还在预热、现在挑的长度 > 0、或者不起草但快要试了（syncAhead 步之内）
    bool wantsSync(int generating) const;

    /// 期望每步出几个 token（按现在的接受率）
    double expectedTokens(int n) const;
    /// 这一档长度 n 的平均用时（微秒；没量过 = -1）
    double stepTime(int generating, int n) const;
    int maxDraft() const { return m_config.maxDraft; }
    /// /v1/info 用：接受率、每档每个长度的用时和步数、现在挑的长度
    json stats() const;

    /// 生成中的请求数 → 档（1、2、3–4、5–8、9+）
    static int bucketOf(int generating);
    static constexpr int kBuckets = 5;

private:
    struct Timing {
        double us = 0;
        int samples = 0;
    };
    struct Bucket {
        std::vector<Timing> times;
        /// 这一档挑过几次（试相邻长度的节奏）
        int64_t steps = 0;
        int best = -1;
        /// 下一次试相邻长度往哪边（+1 / −1）
        int side = 1;
        /// 不起草时：下一次试的步数（0 = 还没定）、现在的间隔
        int64_t nextProbe = 0;
        int probeInterval = 0;
        /// 这一步 choose 给的长度
        int last = 0;
    };

    int bestOf(const Bucket& bucket) const;
    int pick(Bucket& bucket);
    /// 还在预热时这一步量哪个长度，量完了 −1
    int warmupLength(const Bucket& bucket) const;

    Config m_config;
    std::vector<double> m_accept;
    std::vector<int64_t> m_acceptSamples;
    std::vector<Bucket> m_buckets;
    uint64_t m_drafted = 0;
    uint64_t m_accepted = 0;
};

/// 序列的增删拷贝同步到草稿上下文（MTP 层自己的 KV）。目标上下文成功了才同步；草稿上下文删不掉（Qwen4 的 hybrid_idx
/// 整条 seq_cp 之后两条序列共用一个循环 cell，只删一条的尾巴会失败）先 PARTIAL_ONLY 取出再放回让它单独占一个 cell 再删，
/// 还不行就清空这条序列（只影响接受率）。检查点（PARTIAL_ONLY）只管目标上下文：草稿上下文没有循环状态。
/// 工作序列（≥ nSeq，存状态文件用）不同步
class MirroredMemory final : public MemoryOps {
public:
    MirroredMemory(MemoryOps& target, MemoryOps& draft, int nSeq);

    using MemoryOps::restorePartial;

    bool partialRemovable() const override { return m_target.partialRemovable(); }
    bool seqRemove(int seq, llama_pos p0, llama_pos p1) override;
    void seqCopy(int src, int dst) override;
    void seqClear(int seq) override;
    llama_pos seqPosMax(int seq) const override { return m_target.seqPosMax(seq); }
    std::vector<uint8_t> partialState(int seq) override { return m_target.partialState(seq); }
    bool restorePartial(int seq, const std::vector<uint8_t>& data) override { return m_target.restorePartial(seq, data); }
    void seqShare(int src, int dst, llama_pos p1) override;
    std::vector<uint8_t> fullState(int seq) override { return m_target.fullState(seq); }
    bool restoreFull(int seq, const std::vector<uint8_t>& data) override;

    /// 只删草稿上下文（起草后删草稿那段、MTP 跟不上时清空）
    void draftRemove(int seq, llama_pos p0, llama_pos p1);
    void draftClear(int seq);
    /// 草稿上下文删不掉、改成清空的次数（统计）
    uint64_t draftResets() const { return m_draftResets; }

private:
    bool mirrored(int seq) const { return seq >= 0 && seq < m_nSeq; }

    MemoryOps& m_target;
    MemoryOps& m_draft;
    int m_nSeq;
    uint64_t m_draftResets = 0;
};

struct SpeculatorState;

/// MTP 草稿器：草稿上下文（目标模型自带的 MTP 层，或单独的 mtp-*.gguf）+ common_speculative。只在推理线程上用
class Speculator {
public:
    /// 目标上下文建好之后建草稿上下文。params 是加载时的参数（types 已含 DRAFT_MTP、draft.n_max、可能有 draft.mparams.path），
    /// 会填 params.speculative.draft.ctx_tgt / ctx_dft。失败返回 nullptr，why 写原因
    static std::unique_ptr<Speculator> create(common_params& params, llama_model* model, llama_context* ctx, uint32_t nSeqMax,
                                              std::string* why);
    ~Speculator();
    Speculator(const Speculator&) = delete;
    Speculator& operator=(const Speculator&) = delete;

    llama_context* draftContext() const;
    /// 用单独的草稿文件（不是模型自带的 MTP 层）
    bool separateModel() const { return m_separate; }
    int maxDraft() const { return m_maxDraft; }

    struct Job {
        int seq = 0;
        /// id_last 的位置（== 账本的下一个位置）
        llama_pos pos0 = 0;
        llama_token last = LLAMA_TOKEN_NULL;
        int nMax = 0;
        std::vector<llama_token> result;
    };
    /// 一起起草；草稿上下文里 ≥ pos0 的那段起草完就删掉（验证批算完由 process 补上真的）
    void draft(std::vector<Job>& jobs, MirroredMemory& memory);
    /// 目标上下文算完一批：配上隐藏状态喂给草稿上下文。失败（草稿上下文放不下、位置对不上）返回 false
    bool process(const common_batch& batch);
    /// 验证完：seq 留下的最后一项在这一批里的下标是 row（下一批第一个 token 配这一行隐藏状态；不调用就配这个序列在批里的最后一行）
    void accept(int seq, int row);

private:
    Speculator();

    common_speculative_init_result_ptr m_init;
    common_speculative_ptr m_spec;
    int m_maxDraft = 0;
    bool m_separate = false;
    std::unique_ptr<SpeculatorState> m_state;
};

/// GGUF 里「<架构>.nextn_predict_layers」（模型自带几层 MTP；读不了 = 0）
int nextnLayers(const std::string& ggufPath);

} // namespace flr
