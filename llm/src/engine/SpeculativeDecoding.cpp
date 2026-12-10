// 投机解码（见 SpeculativeDecoding.h）。起草循环照 llama.cpp b13132 common/speculative.cpp 的 common_speculative_impl_draft_mtp::draft
// （单个 MTP 头、不共用 KV 的那种：qwen35 / qwen35moe / qwen3next / qwen4exp / bailingmoe3 …；MIT License，
// Copyright (c) 2023-2026 The ggml authors）改写：每个请求自己定这一步起草几个（impl 只认初始化时的 n_max，
// 要少起草也照样跑满 n_max 步再截掉），追平（process）与隐藏状态的搬运仍用 common_speculative。
#include "SpeculativeDecoding.h"

#include "RuntimeLog.h"

#include "gguf.h"

#include <algorithm>
#include <cmath>
#include <cstring>

namespace flr {

// MARK: - DraftPolicy

DraftPolicy::DraftPolicy(Config config)
    : m_config(config)
{
    m_config.maxDraft = std::max(0, m_config.maxDraft);
    m_config.warmup = std::max(1, m_config.warmup);
    m_config.exploreEvery = std::max(2, m_config.exploreEvery);
    m_config.probeEvery = std::max(2, m_config.probeEvery);
    m_config.probeMax = std::max(m_config.probeEvery, m_config.probeMax);
    m_config.syncAhead = std::clamp(m_config.syncAhead, 0, m_config.probeEvery - 1);
    m_accept.assign(size_t(m_config.maxDraft) + 1, m_config.acceptPrior);
    m_acceptSamples.assign(size_t(m_config.maxDraft) + 1, 0);
    m_buckets.resize(kBuckets);
    for (Bucket& bucket : m_buckets) {
        bucket.times.assign(size_t(m_config.maxDraft) + 1, Timing {});
        bucket.probeInterval = m_config.probeEvery;
    }
}

int DraftPolicy::bucketOf(int generating)
{
    if (generating <= 1)
        return 0;
    if (generating == 2)
        return 1;
    if (generating <= 4)
        return 2;
    if (generating <= 8)
        return 3;
    return 4;
}

double DraftPolicy::expectedTokens(int n) const
{
    double expected = 1.0;
    double chain = 1.0;
    for (int k = 1; k <= n && k <= m_config.maxDraft; ++k) {
        chain *= m_accept[size_t(k)];
        expected += chain;
    }
    return expected;
}

double DraftPolicy::stepTime(int generating, int n) const
{
    if (n < 0 || n > m_config.maxDraft)
        return -1;
    const Timing& timing = m_buckets[size_t(bucketOf(generating))].times[size_t(n)];
    return timing.samples > 0 ? timing.us : -1;
}

bool weightsExceedMemory(uint64_t weightBytes, uint64_t memoryBytes)
{
    return memoryBytes > 0 && double(weightBytes) > 0.85 * double(memoryBytes);
}

int DraftPolicy::bestOf(const Bucket& bucket) const
{
    int best = -1;
    double bestRate = -1;
    for (int n = 0; n <= m_config.maxDraft; ++n) {
        const Timing& timing = bucket.times[size_t(n)];
        if (timing.samples < m_config.warmup || timing.us <= 0)
            continue;
        const double rate = expectedTokens(n) / timing.us;
        if (rate > bestRate) {
            bestRate = rate;
            best = n;
        }
    }
    return best;
}

int DraftPolicy::warmupLength(const Bucket& bucket) const
{
    // 逐级量：先 0 和 1 各量 warmup 步，量完的里头最长的那个最好时再量下一个长度。起草 1 个都不划算时多起草几个基本也不划算
    // （每多一个草稿验证多算一个 token、接受率只降不升），不用再花几秒量（专家在 CPU 上的 M1 起草 3 个一步要 1.5 秒）。
    // 轮着量（1、0、1、0…，样本最少的先、一样多时长的先）——刚加载完页缓存是冷的、头几步特别慢，一个长度连着量会让它吃亏
    const int maxDraft = m_config.maxDraft;
    for (int limit = std::min(1, maxDraft);; ++limit) {
        int least = -1;
        for (int n = limit; n >= 0; --n) {
            const int samples = bucket.times[size_t(n)].samples;
            if (samples < m_config.warmup && (least < 0 || samples < bucket.times[size_t(least)].samples))
                least = n;
        }
        if (least >= 0)
            return least;
        // 量完的里头比 limit 短的最好：不再往长了量（更长的以前量过、现在最好的话照样接着量下一个）
        if (limit >= maxDraft || bestOf(bucket) < limit)
            return -1;
    }
}

int DraftPolicy::choose(int generating)
{
    const int maxDraft = m_config.maxDraft;
    if (maxDraft <= 0 || generating <= 0)
        return 0;
    Bucket& bucket = m_buckets[size_t(bucketOf(generating))];
    bucket.last = pick(bucket);
    return bucket.last;
}

int DraftPolicy::pick(Bucket& bucket)
{
    const int maxDraft = m_config.maxDraft;
    ++bucket.steps;
    const int warming = warmupLength(bucket);
    if (warming >= 0)
        return warming;
    bucket.best = bestOf(bucket);
    const int best = std::max(0, bucket.best);
    if (best == 0) {
        // 不起草：隔一段试一次 1，没变好间隔翻倍
        if (bucket.nextProbe == 0)
            bucket.nextProbe = bucket.steps + bucket.probeInterval;
        if (bucket.steps < bucket.nextProbe)
            return 0;
        bucket.probeInterval = std::min(m_config.probeMax, bucket.probeInterval * 2);
        bucket.nextProbe = bucket.steps + bucket.probeInterval;
        return 1;
    }
    bucket.nextProbe = 0;
    bucket.probeInterval = m_config.probeEvery;
    if (bucket.steps % m_config.exploreEvery == 0) {
        int n = best + bucket.side;
        bucket.side = -bucket.side;
        if (n < 0 || n > maxDraft)
            n = best - (n - best);
        return std::clamp(n, 0, maxDraft);
    }
    return best;
}

bool DraftPolicy::wantsSync(int generating) const
{
    if (m_config.maxDraft <= 0)
        return false;
    const Bucket& bucket = m_buckets[size_t(bucketOf(std::max(1, generating)))];
    if (warmupLength(bucket) >= 0 || bucket.best != 0 || bucket.last > 0)
        return true;
    // 不起草：再过 syncAhead 步之内就要试
    return bucket.nextProbe > 0 && bucket.nextProbe - bucket.steps <= m_config.syncAhead;
}

void DraftPolicy::recordStep(int n, int generating, int64_t us)
{
    if (n < 0 || n > m_config.maxDraft || generating <= 0 || us <= 0)
        return;
    Bucket& bucket = m_buckets[size_t(bucketOf(generating))];
    Timing& timing = bucket.times[size_t(n)];
    // 头几次取平均，之后滑动平均
    const double alpha = std::max(m_config.timeAlpha, 1.0 / double(timing.samples + 1));
    timing.us = timing.samples == 0 ? double(us) : timing.us + alpha * (double(us) - timing.us);
    ++timing.samples;
    // 不起草时试的那步：单看这一步就比不起草划算（别的程序退出、内存宽了）就下一步接着试，几步就挑回来；间隔不退
    // （一步的用时抖得厉害，偶尔一步快就把间隔退回 32 的话又回到老跟着 MTP 的样子；真挑回来了间隔才退）
    const Timing& none = bucket.times[0];
    if (bucket.best == 0 && n > 0 && none.samples > 0 && none.us > 0 && expectedTokens(n) / double(us) > 1.0 / none.us)
        bucket.nextProbe = bucket.steps + 1;
}

void DraftPolicy::recordAcceptance(int drafted, int accepted)
{
    drafted = std::min(drafted, m_config.maxDraft);
    accepted = std::clamp(accepted, 0, drafted);
    m_drafted += uint64_t(std::max(0, drafted));
    m_accepted += uint64_t(accepted);
    for (int k = 1; k <= drafted; ++k) {
        // 第 k 个只在前 k − 1 个都对上时才有结果
        if (k > accepted + 1)
            break;
        const double hit = k <= accepted ? 1.0 : 0.0;
        int64_t& samples = m_acceptSamples[size_t(k)];
        const double alpha = std::max(m_config.acceptAlpha, 1.0 / double(samples + 1));
        m_accept[size_t(k)] += alpha * (hit - m_accept[size_t(k)]);
        ++samples;
    }
}

json DraftPolicy::stats() const
{
    json accept = json::array();
    json expected = json::array();
    for (int k = 1; k <= m_config.maxDraft; ++k)
        accept.push_back(std::round(m_accept[size_t(k)] * 1000.0) / 1000.0);
    for (int n = 0; n <= m_config.maxDraft; ++n)
        expected.push_back(std::round(expectedTokens(n) * 100.0) / 100.0);
    static const char* names[kBuckets] = { "1", "2", "3-4", "5-8", "9+" };
    json buckets = json::array();
    for (int i = 0; i < kBuckets; ++i) {
        const Bucket& bucket = m_buckets[size_t(i)];
        if (bucket.steps == 0)
            continue;
        json times = json::array();
        json samples = json::array();
        for (const Timing& timing : bucket.times) {
            times.push_back(timing.samples > 0 ? json(std::round(timing.us / 10.0) / 100.0) : json(nullptr));
            samples.push_back(timing.samples);
        }
        buckets.push_back(json {
            { "generating", names[i] },
            { "steps", bucket.steps },
            { "best", bucket.best },
            { "step_ms", times },
            { "samples", samples },
        });
    }
    return json {
        { "draft_max", m_config.maxDraft },
        { "drafted", m_drafted },
        { "accepted", m_accepted },
        { "accept_rate", accept },
        { "expected_tokens", expected },
        { "buckets", buckets },
    };
}

// MARK: - MirroredMemory

MirroredMemory::MirroredMemory(MemoryOps& target, MemoryOps& draft, int nSeq)
    : m_target(target)
    , m_draft(draft)
    , m_nSeq(nSeq)
{
}

bool MirroredMemory::seqRemove(int seq, llama_pos p0, llama_pos p1)
{
    if (!m_target.seqRemove(seq, p0, p1))
        return false;
    if (mirrored(seq))
        draftRemove(seq, p0, p1);
    return true;
}

void MirroredMemory::seqCopy(int src, int dst)
{
    m_target.seqCopy(src, dst);
    if (!mirrored(dst))
        return;
    if (mirrored(src))
        m_draft.seqCopy(src, dst);
    else
        m_draft.seqClear(dst);
}

void MirroredMemory::seqClear(int seq)
{
    m_target.seqClear(seq);
    if (mirrored(seq))
        m_draft.seqClear(seq);
}

void MirroredMemory::seqShare(int src, int dst, llama_pos p1)
{
    m_target.seqShare(src, dst, p1);
    if (!mirrored(dst))
        return;
    if (!mirrored(src)) {
        m_draft.seqClear(dst);
        return;
    }
    // 草稿上下文可能是 hybrid_idx（Qwen4 的 MTP）：只许整条 seq_cp，拷整条再删尾巴
    m_draft.seqCopy(src, dst);
    draftRemove(dst, p1, -1);
}

bool MirroredMemory::restoreFull(int seq, const std::vector<uint8_t>& data)
{
    const bool ok = m_target.restoreFull(seq, data);
    // 状态文件里没有 MTP 层的 KV：清空，之后的 token 照样补（接受率低一阵）
    if (mirrored(seq))
        m_draft.seqClear(seq);
    return ok;
}

void MirroredMemory::draftRemove(int seq, llama_pos p0, llama_pos p1)
{
    if (m_draft.seqRemove(seq, p0, p1))
        return;
    // 整条 seq_cp 之后两条序列共用一个循环 cell（hybrid_idx 里那个没有层的循环部分），只删一条的尾巴会失败：
    // PARTIAL_ONLY 取出再放回让它单独占一个 cell（注意力那部分 PARTIAL_ONLY 不读不写），再删
    const std::vector<uint8_t> data = m_draft.partialState(seq);
    if (!data.empty() && m_draft.restorePartial(seq, data) && m_draft.seqRemove(seq, p0, p1))
        return;
    m_draft.seqClear(seq);
    ++m_draftResets;
}

void MirroredMemory::draftClear(int seq)
{
    if (mirrored(seq))
        m_draft.seqClear(seq);
}

// MARK: - Speculator

namespace {

/// 前 kTop 个 logits 里最大的那个与它在这 kTop 个里 softmax 后的概率（== impl 的 top-k 10 采样器 + p_min 判断）
constexpr int kTop = 10;

std::pair<llama_token, float> topToken(const float* logits, int nVocab)
{
    float top[kTop];
    llama_token ids[kTop];
    int count = 0;
    for (int i = 0; i < nVocab; ++i) {
        const float value = logits[i];
        if (count == kTop && value <= top[kTop - 1])
            continue;
        int at = count < kTop ? count++ : kTop - 1;
        while (at > 0 && top[at - 1] < value) {
            top[at] = top[at - 1];
            ids[at] = ids[at - 1];
            --at;
        }
        top[at] = value;
        ids[at] = llama_token(i);
    }
    if (count == 0)
        return { LLAMA_TOKEN_NULL, 0.0f };
    double sum = 0;
    for (int i = 0; i < count; ++i)
        sum += std::exp(double(top[i] - top[0]));
    return { ids[0], float(1.0 / sum) };
}

} // namespace

struct SpeculatorState {
    llama_context* target = nullptr;
    llama_context* draft = nullptr;
    int nEmbd = 0;
    int nVocab = 0;
    float pMin = 0.0f;
    common_batch batch;
    std::vector<float> rows;
    std::vector<uint8_t> bytes;
};

Speculator::Speculator() = default;

std::unique_ptr<Speculator> Speculator::create(common_params& params, llama_model* model, llama_context* ctx, uint32_t nSeqMax,
                                               std::string* why)
{
    const auto fail = [why](const std::string& message) -> std::unique_ptr<Speculator> {
        if (why)
            *why = message;
        return nullptr;
    };
    std::unique_ptr<Speculator> speculator(new Speculator());
    speculator->m_separate = params.speculative.has_dft();
    // 起草自己做（每个请求每步的长度不同），不在草稿上下文上挂后端采样器（挂了 logits 不回主机）
    params.speculative.draft.backend_sampling = false;
    common_params draftParams = common_base_params_to_speculative(params);
    try {
        speculator->m_init = common_speculative_init_from_params(draftParams, model, ctx);
    } catch (const std::exception& exception) {
        return fail(std::string("建草稿上下文出错：") + exception.what());
    }
    llama_context* draft = speculator->m_init ? speculator->m_init->context() : nullptr;
    if (!draft)
        return fail(speculator->m_separate ? "草稿文件加载失败：" + params.speculative.draft.mparams.path : std::string("建 MTP 草稿上下文失败"));
    const llama_model* draftModel = llama_get_model(draft);
    if (llama_get_ctx_other(draft) != nullptr || llama_model_n_layer_nextn(draftModel) != 1)
        return fail("只支持一个 MTP 头、不和主模型共用 KV 的模型（这个有 " + std::to_string(llama_model_n_layer_nextn(draftModel)) + " 层）");
    if (llama_model_n_embd_out(draftModel) != llama_model_n_embd_out(model))
        return fail("草稿文件的隐藏层宽度和主模型对不上");
    if (speculator->m_separate && !common_speculative_are_compatible(model, draftModel))
        return fail("草稿文件的词表和主模型对不上");
    params.speculative.draft.ctx_tgt = ctx;
    params.speculative.draft.ctx_dft = draft;
    try {
        speculator->m_spec.reset(common_speculative_init(params.speculative, nSeqMax));
    } catch (const std::exception& exception) {
        return fail(std::string("投机解码初始化出错：") + exception.what());
    }
    if (!speculator->m_spec)
        return fail("投机解码初始化失败");
    speculator->m_maxDraft = std::max(0, common_speculative_n_max(speculator->m_spec.get()));

    auto state = std::make_unique<SpeculatorState>();
    state->target = ctx;
    state->draft = draft;
    state->nEmbd = llama_model_n_embd_out(draftModel);
    state->nVocab = llama_vocab_n_tokens(llama_model_get_vocab(draftModel));
    state->pMin = params.speculative.draft.p_min;
    state->batch = common_batch(draft);
    speculator->m_state = std::move(state);
    return speculator;
}

Speculator::~Speculator()
{
    // 先放 common_speculative（它的析构要用草稿上下文），再放草稿上下文 / 模型
    m_spec.reset();
    m_state.reset();
    m_init.reset();
}

llama_context* Speculator::draftContext() const
{
    return m_init ? m_init->context() : nullptr;
}

void Speculator::draft(std::vector<Job>& jobs, MirroredMemory& memory)
{
    SpeculatorState& s = *m_state;
    const size_t width = size_t(s.nEmbd);
    s.rows.resize(jobs.size() * width);
    struct Live {
        size_t job;
        int index;
    };
    std::vector<Live> live;
    s.batch.clear();
    for (size_t i = 0; i < jobs.size(); ++i) {
        Job& job = jobs[i];
        job.result.clear();
        if (job.nMax <= 0 || job.last == LLAMA_TOKEN_NULL)
            continue;
        // 上一批最后一个 token 的隐藏状态（process / accept 记下的）
        if (!common_speculative_get_state(m_spec.get(), job.seq, s.bytes) || s.bytes.size() != width * sizeof(float))
            continue;
        std::memcpy(s.rows.data() + i * width, s.bytes.data(), s.bytes.size());
        const int index = s.batch.add(job.last, job.pos0, job.seq, true);
        s.batch.set_embd_state(index, { s.rows.data() + i * width, 1, width });
        live.push_back({ i, index });
    }
    while (!live.empty()) {
        if (llama_process(s.draft, LLAMA_PROCESS_TYPE_DECODE, s.batch.get()) != 0)
            break;
        std::vector<Live> next;
        for (const Live& item : live) {
            Job& job = jobs[item.job];
            const float* logits = llama_get_logits_ith(s.draft, item.index);
            const float* hidden = llama_get_embeddings_nextn_ith(s.draft, item.index);
            if (!logits || !hidden)
                continue;
            const auto [token, p] = topToken(logits, s.nVocab);
            if (token == LLAMA_TOKEN_NULL || p < s.pMin)
                continue;
            job.result.push_back(token);
            if (int(job.result.size()) >= job.nMax)
                continue;
            // 下一步的输入：这个草稿 + MTP 自己的隐藏状态（拷出来：下一次 llama_process 会覆盖输出）
            std::memcpy(s.rows.data() + item.job * width, hidden, width * sizeof(float));
            next.push_back(item);
        }
        s.batch.clear();
        for (Live& item : next) {
            Job& job = jobs[item.job];
            item.index = s.batch.add(job.result.back(), job.pos0 + llama_pos(job.result.size()), job.seq, true);
            s.batch.set_embd_state(item.index, { s.rows.data() + item.job * width, 1, width });
        }
        live.swap(next);
    }
    // 草稿上下文里草稿那段删掉：验证批算完 process 按真的补上
    for (const Job& job : jobs) {
        if (job.nMax > 0)
            memory.draftRemove(job.seq, job.pos0, -1);
    }
}

bool Speculator::process(const common_batch& batch)
{
    return common_speculative_process(m_spec.get(), batch);
}

void Speculator::accept(int seq, int row)
{
    SpeculatorState& s = *m_state;
    const size_t width = size_t(s.nEmbd);
    s.bytes.resize(width * sizeof(float));
    // 目标上下文的隐藏状态在显存里（llama_set_embeddings_nextn_dev）就从那里取，不然在主机内存
    if (!llama_get_embeddings_nextn_rows(s.target, row, 1, reinterpret_cast<float*>(s.bytes.data()))) {
        const float* hidden = llama_get_embeddings_nextn_ith(s.target, row);
        if (!hidden)
            return;
        std::memcpy(s.bytes.data(), hidden, s.bytes.size());
    }
    common_speculative_set_state(m_spec.get(), seq, s.bytes);
}

int nextnLayers(const std::string& ggufPath)
{
    gguf_init_params init {};
    init.no_alloc = true;
    init.ctx = nullptr;
    gguf_context* ctx = gguf_init_from_file(ggufPath.c_str(), init);
    if (!ctx)
        return 0;
    static const std::string suffix = ".nextn_predict_layers";
    int layers = 0;
    const int64_t count = gguf_get_n_kv(ctx);
    for (int64_t i = 0; i < count; ++i) {
        const std::string key = gguf_get_key(ctx, i);
        if (key.size() <= suffix.size() || key.compare(key.size() - suffix.size(), suffix.size(), suffix) != 0)
            continue;
        const gguf_type type = gguf_get_kv_type(ctx, i);
        if (type == GGUF_TYPE_UINT32)
            layers = int(gguf_get_val_u32(ctx, i));
        else if (type == GGUF_TYPE_INT32)
            layers = gguf_get_val_i32(ctx, i);
        break;
    }
    gguf_free(ctx);
    return layers;
}

} // namespace flr
