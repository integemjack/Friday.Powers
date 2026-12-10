// 投机解码（SpeculativeDecoding.h）的单测：草稿长度怎么挑（DraftPolicy）、序列的增删同步到草稿上下文（MirroredMemory）。不需要模型
#include "FakeMemory.h"
#include "SpeculativeDecoding.h"
#include "rt_test.h"

#include <cmath>
#include <functional>
#include <set>

using flr::DraftPolicy;
using flr::json;
using flr::MirroredMemory;
using flr::weightsExceedMemory;

namespace {

/// 跑 steps 步：每步按 choose 给的长度 n 记一次用时 time(n)，草稿按 accept 的概率表逐个对上（确定性、均匀铺开：第 k 个草稿
/// 第 c 次轮到时 ⌊(c+1)·p⌋ > ⌊c·p⌋ 就对上；counters 记每个位置轮到过几次，跨几次调用接着数）。返回每个长度被挑了几次
std::vector<int> simulate(DraftPolicy& policy, int steps, int generating, const std::function<int64_t(int)>& time,
                          const std::vector<double>& accept, std::vector<int>* sharedCounters = nullptr)
{
    std::vector<int> chosen(size_t(policy.maxDraft()) + 1, 0);
    std::vector<int> localCounters(accept.size(), 0);
    std::vector<int>& counters = sharedCounters ? *sharedCounters : localCounters;
    counters.resize(accept.size(), 0);
    for (int step = 0; step < steps; ++step) {
        const int n = policy.choose(generating);
        ++chosen[size_t(n)];
        policy.recordStep(n, generating, time(n));
        int accepted = 0;
        for (int k = 1; k <= n; ++k) {
            const double p = accept[size_t(k)];
            const int counter = counters[size_t(k)]++;
            if (std::floor(double(counter + 1) * p) <= std::floor(double(counter) * p))
                break;
            ++accepted;
        }
        policy.recordAcceptance(n, accepted);
    }
    return chosen;
}

/// 草稿上下文的假 KV：Qwen4 的 MTP 是 llama_memory_hybrid_idx（循环部分没有层）——整条 seq_cp 之后两条序列共用一个循环 cell，
/// 只删其中一条的尾巴会失败；PARTIAL_ONLY 取出再放回让它单独占一个 cell 就能删了
class SharedCellMemory : public FakeMemory {
public:
    SharedCellMemory()
        : FakeMemory(false)
    {
    }
    /// restorePartial 也不能让它单独占（测「还不行就清空」）
    bool stubborn = false;

    bool seqRemove(int seq, llama_pos p0, llama_pos p1) override
    {
        const bool whole = p0 <= 0 && p1 < 0;
        if (!whole && shared.count(seq))
            return false;
        if (whole)
            unshare(seq);
        return FakeMemory::seqRemove(seq, p0, p1);
    }
    void seqCopy(int src, int dst) override
    {
        unshare(dst);
        FakeMemory::seqCopy(src, dst);
        shared.insert(src);
        shared.insert(dst);
    }
    void seqClear(int seq) override
    {
        unshare(seq);
        FakeMemory::seqClear(seq);
    }
    bool restorePartial(int seq, const std::vector<uint8_t>& data) override
    {
        if (!FakeMemory::restorePartial(seq, data))
            return false;
        if (!stubborn)
            unshare(seq);
        return true;
    }
    using FakeMemory::restorePartial;

    std::set<int> shared;

private:
    void unshare(int seq)
    {
        if (!shared.erase(seq))
            return;
        // 只剩一条的话它也独占了
        if (shared.size() == 1)
            shared.clear();
    }
};

} // namespace

RT_TEST(draft_policy_buckets)
{
    RT_CHECK_EQ(DraftPolicy::bucketOf(0), 0);
    RT_CHECK_EQ(DraftPolicy::bucketOf(1), 0);
    RT_CHECK_EQ(DraftPolicy::bucketOf(2), 1);
    RT_CHECK_EQ(DraftPolicy::bucketOf(3), 2);
    RT_CHECK_EQ(DraftPolicy::bucketOf(4), 2);
    RT_CHECK_EQ(DraftPolicy::bucketOf(8), 3);
    RT_CHECK_EQ(DraftPolicy::bucketOf(9), 4);
    RT_CHECK_EQ(DraftPolicy::bucketOf(200), 4);
}

RT_TEST(draft_policy_expected_tokens_and_conditional_acceptance)
{
    DraftPolicy::Config config;
    config.maxDraft = 3;
    config.acceptPrior = 0.5;
    DraftPolicy policy(config);
    // 初值：1 + 0.5 + 0.25 + 0.125
    RT_CHECK(std::fabs(policy.expectedTokens(0) - 1.0) < 1e-9);
    RT_CHECK(std::fabs(policy.expectedTokens(3) - 1.875) < 1e-9);
    // 起草 3 个、对上 1 个：第 1 个记对上、第 2 个记没对上、第 3 个没有结果（不动）
    policy.recordAcceptance(3, 1);
    const json stats = policy.stats();
    RT_CHECK_EQ(stats["accept_rate"][0].get<double>(), 1.0);
    RT_CHECK_EQ(stats["accept_rate"][1].get<double>(), 0.0);
    RT_CHECK_EQ(stats["accept_rate"][2].get<double>(), 0.5);
    RT_CHECK_EQ(stats["drafted"].get<uint64_t>(), uint64_t(3));
    RT_CHECK_EQ(stats["accepted"].get<uint64_t>(), uint64_t(1));
    // 全对上：三个都记对上
    policy.recordAcceptance(3, 3);
    RT_CHECK(policy.stats()["accept_rate"][2].get<double>() > 0.5);
}

RT_TEST(draft_policy_warms_up_lengths_in_turn)
{
    DraftPolicy::Config config;
    config.maxDraft = 3;
    config.warmup = 2;
    DraftPolicy policy(config);
    std::vector<int> order;
    for (int i = 0; i < 8; ++i) {
        const int n = policy.choose(1);
        order.push_back(n);
        policy.recordStep(n, 1, 10000);
    }
    // 先 0 和 1 轮着量（刚加载完头几步特别慢，不让一个长度全吃上）；一样快时 1 更好，接着量 2、再量 3
    RT_CHECK((order == std::vector<int> { 1, 0, 1, 0, 2, 2, 3, 3 }));
    // 每档单独量：两个请求同时生成时从头试
    RT_CHECK_EQ(policy.choose(2), 1);
    // 不记用时的步（有预填）不算试过
    RT_CHECK_EQ(policy.choose(2), 1);
}

RT_TEST(draft_policy_warms_up_longer_only_when_shorter_pays)
{
    // 起草 1 个都不划算：2、3 不量（专家在 CPU 上的 M1 量一次 2、3 要好几秒）
    DraftPolicy::Config config;
    config.maxDraft = 3;
    config.warmup = 3;
    DraftPolicy policy(config);
    const auto expensive = [](int n) { return int64_t(100000 + 400000 * n); };
    const std::vector<int> chosen = simulate(policy, 36, 1, expensive, { 0, 0.7, 0.6, 0.5 });
    RT_CHECK_EQ(chosen[1], config.warmup);
    RT_CHECK_EQ(chosen[2], 0);
    RT_CHECK_EQ(chosen[3], 0);
    RT_CHECK_EQ(policy.stats()["buckets"][0]["best"].get<int>(), 0);
    // 1 划算、2 不划算：3 不量
    DraftPolicy middle(config);
    const auto steep = [](int n) { return n <= 1 ? int64_t(100000 + 20000 * n) : int64_t(100000 + 200000 * n); };
    const std::vector<int> picked = simulate(middle, 36, 1, steep, { 0, 0.8, 0.6, 0.5 });
    // 2 量过（之后每 16 步左右轮着试一次相邻的）、3 没量
    RT_CHECK(picked[2] >= config.warmup && picked[2] <= config.warmup + 2);
    RT_CHECK_EQ(picked[3], 0);
    RT_CHECK_EQ(middle.stats()["buckets"][0]["best"].get<int>(), 1);
}

RT_TEST(draft_policy_picks_fastest_length)
{
    // 纯注意力小模型的样子：验证多几个 token 几乎不多花时间，接受率高 → 挑最长的
    DraftPolicy::Config config;
    config.maxDraft = 3;
    DraftPolicy policy(config);
    const auto cheap = [](int n) { return int64_t(20000 + 1500 * n); };
    const std::vector<int> chosen = simulate(policy, 400, 1, cheap, { 0, 0.85, 0.7, 0.55 });
    RT_CHECK(chosen[3] > 300);
    RT_CHECK_EQ(policy.stats()["buckets"][0]["best"].get<int>(), 3);
    RT_CHECK(policy.expectedTokens(3) > 2.4);
}

RT_TEST(draft_policy_turns_off_when_verification_is_expensive)
{
    // 专家要从 SSD 读的 MoE：验证每多一个 token 要多读一批专家，接受率又一般 → 不起草，隔一段还试一次 1（32、64、128… 步）
    DraftPolicy::Config config;
    config.maxDraft = 3;
    config.probeEvery = 32;
    DraftPolicy policy(config);
    const auto expensive = [](int n) { return int64_t(100000 + 90000 * n); };
    const std::vector<int> chosen = simulate(policy, 640, 1, expensive, { 0, 0.6, 0.45, 0.3 });
    RT_CHECK_EQ(policy.stats()["buckets"][0]["best"].get<int>(), 0);
    RT_CHECK(chosen[0] > 600);
    // 预热 3 次 + 第 39、103、231、487 步各试一次；2、3 没量
    RT_CHECK_EQ(chosen[1], config.warmup + 4);
    RT_CHECK_EQ(chosen[2], 0);
}

RT_TEST(draft_policy_syncs_mtp_only_when_drafting_soon)
{
    // 预热时一直跟；不起草以后只在试之前 syncAhead 步和试的那步跟（试的间隔 32、64、128… 翻倍）；起草时一直跟
    DraftPolicy::Config config;
    config.maxDraft = 3;
    config.probeEvery = 32;
    config.syncAhead = 8;
    DraftPolicy policy(config);
    RT_CHECK(policy.wantsSync(1));
    const auto expensive = [](int n) { return int64_t(100000 + 90000 * n); };
    std::vector<int> lengths;
    std::vector<bool> syncs;
    for (int step = 0; step < 1200; ++step) {
        const int n = policy.choose(1);
        lengths.push_back(n);
        syncs.push_back(policy.wantsSync(1));
        policy.recordStep(n, 1, expensive(n));
        policy.recordAcceptance(n, 0);
    }
    RT_CHECK_EQ(policy.stats()["buckets"][0]["best"].get<int>(), 0);
    const int warmup = 2 * config.warmup;
    std::vector<int> probes;
    for (int i = warmup; i < int(lengths.size()); ++i) {
        if (lengths[size_t(i)] > 0)
            probes.push_back(i);
    }
    // 第 39、103、231、487、999 步（下标从 0）
    RT_CHECK((probes == std::vector<int> { 38, 102, 230, 486, 998 }));
    for (int i = 0; i < warmup; ++i)
        RT_CHECK(syncs[size_t(i)]);
    for (int i = warmup; i < int(syncs.size()); ++i) {
        bool window = false;
        for (const int probe : probes)
            window = window || (i <= probe && probe - i <= config.syncAhead);
        RT_CHECK_EQ(bool(syncs[size_t(i)]), window);
    }
    // 另一档还没量过：跟
    RT_CHECK(policy.wantsSync(4));
    // 起草划算时一直跟
    DraftPolicy cheap(config);
    simulate(cheap, 200, 1, [](int n) { return int64_t(20000 + 1000 * n); }, { 0, 0.9, 0.8, 0.7 });
    RT_CHECK(cheap.stats()["buckets"][0]["best"].get<int>() > 0);
    RT_CHECK(cheap.wantsSync(1));
    // 不开投机解码
    DraftPolicy::Config off;
    off.maxDraft = 0;
    RT_CHECK(!DraftPolicy(off).wantsSync(1));
}

RT_TEST(draft_policy_noisy_probe_keeps_backing_off)
{
    // 试的那步偶尔一步特别快（抖动）：下一步接着试一次，没挑回来就照旧翻倍，不退回 32（实测这会让 MTP 又老跟着）
    DraftPolicy::Config config;
    config.maxDraft = 3;
    config.probeEvery = 32;
    DraftPolicy policy(config);
    int ones = 0;
    const auto noisy = [&ones](int n) {
        if (n != 1)
            return int64_t(100000 + 150000 * n);
        // 起草 1 个的步每三次有一次特别快（平均下来还是不划算：(60 + 250 × 2) / 3 ≈ 187 ms > 1.6 × 100）
        return ++ones % 3 == 0 ? int64_t(60000) : int64_t(250000);
    };
    const std::vector<int> chosen = simulate(policy, 2000, 1, noisy, { 0, 0.6, 0.45, 0.3 });
    RT_CHECK_EQ(policy.stats()["buckets"][0]["best"].get<int>(), 0);
    // 预热 3 次 + 翻倍的 5 次（第 39、103、231、487、999 步）+ 快的那步之后多试的
    RT_CHECK(chosen[1] <= config.warmup + 8);
}

RT_TEST(draft_policy_follows_change)
{
    // 先是划算的（挑 3），之后别的程序占了内存、验证变贵（挑 0）；再恢复时靠试 1 又起草回来
    DraftPolicy::Config config;
    config.maxDraft = 3;
    DraftPolicy policy(config);
    const std::vector<double> accept { 0, 0.85, 0.7, 0.55 };
    simulate(policy, 300, 1, [](int n) { return int64_t(20000 + 2000 * n); }, accept);
    RT_CHECK_EQ(policy.stats()["buckets"][0]["best"].get<int>(), 3);
    simulate(policy, 1500, 1, [](int n) { return int64_t(20000 + 40000 * n); }, accept);
    RT_CHECK_EQ(policy.stats()["buckets"][0]["best"].get<int>(), 0);
    // 恢复以后：下一次试（间隔已经翻到几百步）单看就划算，间隔退回 32、接着试，挑回来
    const std::vector<int> back = simulate(policy, 1500, 1, [](int n) { return int64_t(20000 + 2000 * n); }, accept);
    RT_CHECK(policy.stats()["buckets"][0]["best"].get<int>() >= 2);
    RT_CHECK(back[0] < 1100);
}

RT_TEST(draft_policy_separate_buckets)
{
    // 一个请求时划算、八个请求同时生成时不划算（批大了验证不再白送）：两档各挑各的
    DraftPolicy::Config config;
    config.maxDraft = 3;
    DraftPolicy policy(config);
    const std::vector<double> accept { 0, 0.8, 0.6, 0.4 };
    std::vector<int> counters;
    for (int round = 0; round < 400; ++round) {
        simulate(policy, 1, 1, [](int n) { return int64_t(20000 + 500 * n); }, accept, &counters);
        simulate(policy, 1, 8, [](int n) { return int64_t(40000 + 40000 * n); }, accept, &counters);
    }
    int single = -1;
    int many = -1;
    const json stats = policy.stats();
    for (const auto& bucket : stats["buckets"]) {
        if (bucket["generating"] == "1")
            single = bucket["best"].get<int>();
        if (bucket["generating"] == "5-8")
            many = bucket["best"].get<int>();
    }
    RT_CHECK_EQ(single, 3);
    RT_CHECK_EQ(many, 0);
}

RT_TEST(speculative_off_when_weights_stream_from_disk)
{
    constexpr uint64_t GB = 1000ull * 1000 * 1000;
    // 16 GB 的 M1 跑 23.4 GB 的 Qwen4 IQ2_XXS：不开
    RT_CHECK(weightsExceedMemory(23400 * GB / 1000, 17180 * GB / 1000));
    // 64 GB 的机器、6 GB 显卡 + 16 GB 内存跑 9 GB 的：开
    RT_CHECK(!weightsExceedMemory(23400 * GB / 1000, 64 * GB));
    RT_CHECK(!weightsExceedMemory(9 * GB, 22 * GB));
    // 刚好占满不行（还要留给系统、KV、别的程序）
    RT_CHECK(weightsExceedMemory(30 * GB, 32 * GB));
    // 量不到内存时不管
    RT_CHECK(!weightsExceedMemory(23 * GB, 0));
}

RT_TEST(draft_policy_disabled)
{
    DraftPolicy::Config config;
    config.maxDraft = 0;
    DraftPolicy policy(config);
    RT_CHECK_EQ(policy.choose(1), 0);
    RT_CHECK_EQ(policy.choose(3), 0);
    RT_CHECK(std::fabs(policy.expectedTokens(5) - 1.0) < 1e-9);
}

RT_TEST(mirrored_memory_follows_target)
{
    FakeMemory target(false);
    FakeMemory draft(false);
    MirroredMemory memory(target, draft, 2);
    target.decode(0, 10);
    draft.decode(0, 10);
    // 删尾巴：两边都删
    RT_CHECK(memory.seqRemove(0, 6, -1));
    RT_CHECK_EQ(target.seqPosMax(0), 5);
    RT_CHECK_EQ(draft.seqPosMax(0), 5);
    // 分叉（PART 型）：草稿上下文整条拷再删尾巴（hybrid_idx 不许只拷一段）
    memory.seqShare(0, 1, 4);
    RT_CHECK_EQ(target.seqPosMax(1), 3);
    RT_CHECK_EQ(draft.seqPosMax(1), 3);
    RT_CHECK(std::find(draft.calls.begin(), draft.calls.end(), "seqCopy 0 1") != draft.calls.end());
    // 清空
    memory.seqClear(1);
    RT_CHECK_EQ(draft.seqPosMax(1), -1);
    // 检查点只在目标上下文：PARTIAL_ONLY 不碰草稿上下文
    const size_t before = draft.calls.size();
    const std::vector<uint8_t> partial = memory.partialState(0);
    RT_CHECK(memory.restorePartial(0, partial));
    RT_CHECK_EQ(draft.calls.size(), before);
    RT_CHECK_EQ(memory.seqPosMax(0), target.seqPosMax(0));
}

RT_TEST(mirrored_memory_skips_failed_target_and_workspace)
{
    FakeMemory target(true);
    FakeMemory draft(false);
    MirroredMemory memory(target, draft, 2);
    target.decode(0, 10);
    draft.decode(0, 10);
    // 混合模型删不掉中间：目标失败就不动草稿上下文（调用方接着会恢复检查点再删）
    RT_CHECK(!memory.seqRemove(0, 3, -1));
    RT_CHECK_EQ(draft.seqPosMax(0), 9);
    // 工作序列（≥ nSeq，存状态文件用）不同步
    target.decode(2, 4);
    draft.decode(2, 4);
    memory.seqClear(2);
    RT_CHECK_EQ(target.seqPosMax(2), -1);
    RT_CHECK_EQ(draft.seqPosMax(2), 3);
    // 从工作序列拷过来（恢复状态）：草稿上下文没有这段，清空
    target.decode(2, 4);
    memory.seqCopy(2, 1);
    RT_CHECK_EQ(target.seqPosMax(1), 3);
    RT_CHECK_EQ(draft.seqPosMax(1), -1);
    // 整条恢复（状态文件）：状态文件里没有 MTP 层的 KV，草稿上下文清空
    const std::vector<uint8_t> full = target.fullState(0);
    RT_CHECK(memory.restoreFull(0, full));
    RT_CHECK_EQ(draft.seqPosMax(0), -1);
}

RT_TEST(mirrored_memory_unshares_draft_cell)
{
    FakeMemory target(false);
    SharedCellMemory draft;
    MirroredMemory memory(target, draft, 4);
    target.decode(0, 12);
    draft.decode(0, 12);
    // 不可回退的模型分叉：整条拷、恢复检查点、删检查点之后的 → 草稿上下文那边两条共用一个 cell，删尾巴先让它单独占
    memory.seqCopy(0, 1);
    RT_CHECK(draft.shared.count(1) == 1);
    RT_CHECK(memory.seqRemove(1, 8, -1));
    RT_CHECK_EQ(draft.seqPosMax(1), 7);
    RT_CHECK_EQ(draft.seqPosMax(0), 11);
    RT_CHECK(draft.shared.empty());
    RT_CHECK_EQ(memory.draftResets(), uint64_t(0));
    // 原来那条之后也能删自己的尾巴（验证完回退草稿）
    memory.draftRemove(0, 10, -1);
    RT_CHECK_EQ(draft.seqPosMax(0), 9);
    // 还是删不掉：清空这条（只影响接受率）
    draft.stubborn = true;
    memory.seqCopy(0, 2);
    RT_CHECK(memory.seqRemove(2, 5, -1));
    RT_CHECK_EQ(target.seqPosMax(2), 4);
    RT_CHECK_EQ(draft.seqPosMax(2), -1);
    RT_CHECK_EQ(memory.draftResets(), uint64_t(1));
}
