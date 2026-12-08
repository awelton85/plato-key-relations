// key-swap (v3, phase 7: several layers per job + multiple-choice scoring): plato-key-relations. Claude's lab tool, adapted from C:\Claude\probe\probe-extract.cpp.
//
// For each job: run a prompt through the model, and at one layer overwrite the residual stream
// ("l_out-N") at one token position with a supplied vector. Then generate greedily and record the text.
//
// usage: key-swap -m model.gguf -j jobs.tsv -k keys.f32 -o out.tsv [-n 8] [-ngl 999] [-c 2048] [-t 8] [-x cands.tsv]
//   -x cands.tsv : multiple-choice mode. One line per job: job_id <tab> cand1 <tab> cand2 ... (escaped like jobs).
//                  Instead of generating, scores the total log-probability of each candidate continuation after
//                  the (patched) prompt. Output columns: job_id, patched, n_tokens, patch_pos, logprobs, cand_token_counts.
//   jobs.tsv : one job per line, tab separated:  job_id  layers  key_indices  text
//              layers and key_indices are comma-separated lists of equal length (one key per layer).
//              text uses the same escapes as probe-extract ("\n" newline, "\\" backslash) and must mark
//              one span with U+27E6 / U+27E7; the patch goes on the LAST token of that span.
//              key_indices -1 = no patch (baseline). Lines starting with '#' and the first line if it
//              starts with "job_id" are skipped.
//   keys.f32 : raw little-endian float32, n_keys x n_embd, no header.
//   out.tsv  : job_id, patched (1/0), n_tokens, patch_pos, generated text (escaped, one line).
// Nothing is patched during generation; the patch only touches the prompt pass.

#include "llama.h"
#include "ggml.h"
#include "ggml-backend.h"

#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <string>
#include <vector>
#include <unordered_map>
#include <cmath>
#include <sstream>

#ifdef _WIN32
#define FTELL64 _ftelli64
#define FSEEK64 _fseeki64
#else
#define FTELL64 ftello
#define FSEEK64 fseeko
#endif

static const std::string SPAN_OPEN  = "\xE2\x9F\xA6"; // U+27E6
static const std::string SPAN_CLOSE = "\xE2\x9F\xA7"; // U+27E7

struct patch_state {
    int n_embd = 0;
    bool active = false;     // only during the prompt pass
    std::vector<const float *> by_layer; // vector to write per layer, nullptr = leave alone
    int pos = -1;            // token index inside the current batch
    int n_tokens = 0;        // tokens in the current batch
    int applied = 0;         // patches written this job (must equal the number of layers listed)
    bool warned = false;
};

static bool cb_eval(struct ggml_tensor * t, bool ask, void * user_data) {
    auto * s = (patch_state *) user_data;
    if (strncmp(t->name, "l_out-", 6) != 0) {
        return ask ? false : true;
    }
    const int il = atoi(t->name + 6);
    const bool want = s->active && il >= 0 && il < (int) s->by_layer.size() && s->by_layer[il] != nullptr;
    if (ask) {
        return want;
    }
    if (!want) {
        return true;
    }
    if (t->type != GGML_TYPE_F32 || !ggml_is_contiguous(t) || t->ne[0] != s->n_embd || t->ne[1] != s->n_tokens) {
        if (!s->warned) {
            fprintf(stderr, "warning: %s has an unexpected layout (type %s, %lld x %lld); not patched\n",
                    t->name, ggml_type_name(t->type), (long long) t->ne[0], (long long) t->ne[1]);
            s->warned = true;
        }
        return true;
    }
    ggml_backend_tensor_set(t, s->by_layer[il], (size_t) s->pos * s->n_embd * sizeof(float), (size_t) s->n_embd * sizeof(float));
    s->applied++;
    return true;
}

static std::string unescape(const std::string & in) {
    std::string out;
    out.reserve(in.size());
    for (size_t i = 0; i < in.size(); ++i) {
        if (in[i] == '\\' && i + 1 < in.size()) {
            const char c = in[i + 1];
            if (c == 'n') { out += '\n'; ++i; continue; }
            if (c == 't') { out += '\t'; ++i; continue; }
            if (c == '\\') { out += '\\'; ++i; continue; }
        }
        out += in[i];
    }
    return out;
}

static std::string escape_line(const std::string & in) {
    std::string out;
    for (char c : in) {
        if (c == '\\') out += "\\\\";
        else if (c == '\n') out += "\\n";
        else if (c == '\t') out += "\\t";
        else if (c == '\r') continue;
        else out += c;
    }
    return out;
}

static std::vector<llama_token> tokenize(const llama_vocab * vocab, const std::string & text, bool add_special) {
    if (text.empty()) return {};
    int n = -llama_tokenize(vocab, text.c_str(), (int32_t) text.size(), nullptr, 0, add_special, true);
    std::vector<llama_token> toks(n);
    if (llama_tokenize(vocab, text.c_str(), (int32_t) text.size(), toks.data(), n, add_special, true) < 0) {
        fprintf(stderr, "error: tokenization failed\n");
        exit(1);
    }
    return toks;
}

static void usage(const char * argv0) {
    fprintf(stderr, "usage (v2): %s -m model.gguf -j jobs.tsv -k keys.f32 -o out.tsv [-n 8] [-ngl 999] [-c 2048] [-t 8]\n", argv0);
}

int main(int argc, char ** argv) {
    std::string model_path, jobs_path, keys_path, out_path;
    int n_predict = 8, n_gpu_layers = 999, n_ctx = 2048, n_threads = 8;
    std::string cands_path;
    for (int i = 1; i < argc; ++i) {
        std::string a = argv[i];
        auto next = [&](void) -> const char * { if (i + 1 >= argc) { usage(argv[0]); exit(1); } return argv[++i]; };
        if      (a == "-m")   model_path   = next();
        else if (a == "-j")   jobs_path    = next();
        else if (a == "-k")   keys_path    = next();
        else if (a == "-o")   out_path     = next();
        else if (a == "-n")   n_predict    = atoi(next());
        else if (a == "-ngl") n_gpu_layers = atoi(next());
        else if (a == "-c")   n_ctx        = atoi(next());
        else if (a == "-t")   n_threads    = atoi(next());
        else if (a == "-x")   cands_path   = next();
        else { usage(argv[0]); return 1; }
    }
    if (model_path.empty() || jobs_path.empty() || keys_path.empty() || out_path.empty()) { usage(argv[0]); return 1; }

    // ---- jobs
    struct job { std::string id; std::vector<int> layers; std::vector<long> keys; std::string text; };
    std::vector<job> jobs;
    {
        std::ifstream in(jobs_path, std::ios::binary);
        if (!in) { fprintf(stderr, "error: cannot open %s\n", jobs_path.c_str()); return 1; }
        std::string line;
        bool first = true;
        while (std::getline(in, line)) {
            if (first && line.size() >= 3 && (unsigned char) line[0] == 0xEF && (unsigned char) line[1] == 0xBB && (unsigned char) line[2] == 0xBF) line = line.substr(3);
            if (!line.empty() && line.back() == '\r') line.pop_back();
            const bool hdr = first && line.rfind("job_id", 0) == 0;
            first = false;
            if (hdr || line.empty() || line[0] == '#') continue;
            size_t p1 = line.find('\t'), p2 = line.find('\t', p1 + 1), p3 = line.find('\t', p2 + 1);
            if (p1 == std::string::npos || p2 == std::string::npos || p3 == std::string::npos) {
                fprintf(stderr, "error: bad job line: %.80s\n", line.c_str()); return 1;
            }
            auto split = [](const std::string & f) { std::vector<long> v; size_t a = 0;
                while (a <= f.size()) { size_t b = f.find(',', a); if (b == std::string::npos) b = f.size();
                    v.push_back(atol(f.substr(a, b - a).c_str())); a = b + 1; } return v; };
            job jb; jb.id = line.substr(0, p1);
            for (long v : split(line.substr(p1 + 1, p2 - p1 - 1))) jb.layers.push_back((int) v);
            jb.keys = split(line.substr(p2 + 1, p3 - p2 - 1));
            jb.text = unescape(line.substr(p3 + 1));
            if (jb.layers.size() != jb.keys.size()) { fprintf(stderr, "error: job %s: %zu layers but %zu keys\n", jb.id.c_str(), jb.layers.size(), jb.keys.size()); return 1; }
            jobs.push_back(jb);
        }
    }
    fprintf(stderr, "loaded %zu jobs\n", jobs.size());
    std::unordered_map<std::string, std::vector<std::string>> cands;
    if (!cands_path.empty()) {
        std::ifstream in(cands_path, std::ios::binary);
        if (!in) { fprintf(stderr, "error: cannot open %s\n", cands_path.c_str()); return 1; }
        std::string line;
        while (std::getline(in, line)) {
            if (!line.empty() && line.back() == '\r') line.pop_back();
            if (line.empty() || line[0] == '#') continue;
            std::vector<std::string> f; size_t a = 0;
            while (true) { size_t b = line.find('\t', a); f.push_back(line.substr(a, b == std::string::npos ? std::string::npos : b - a)); if (b == std::string::npos) break; a = b + 1; }
            if (f.size() < 3) { fprintf(stderr, "error: candidate line needs an id and at least 2 candidates: %.80s\n", line.c_str()); return 1; }
            std::vector<std::string> v; for (size_t q = 1; q < f.size(); ++q) v.push_back(unescape(f[q]));
            cands[f[0]] = v;
        }
        for (auto & jb : jobs) if (!cands.count(jb.id)) { fprintf(stderr, "error: no candidates for job %s\n", jb.id.c_str()); return 1; }
        fprintf(stderr, "multiple-choice mode: candidates for %zu jobs\n", cands.size());
    }

    // ---- model + context
    llama_backend_init();
    llama_model_params mparams = llama_model_default_params();
    mparams.n_gpu_layers = n_gpu_layers;
    llama_model * model = llama_model_load_from_file(model_path.c_str(), mparams);
    if (!model) { fprintf(stderr, "error: failed to load model\n"); return 1; }
    const llama_vocab * vocab = llama_model_get_vocab(model);
    const int n_embd = llama_model_n_embd(model);
    const int n_layer = llama_model_n_layer(model);

    // ---- keys
    std::vector<float> keys;
    {
        FILE * f = fopen(keys_path.c_str(), "rb");
        if (!f) { fprintf(stderr, "error: cannot open %s\n", keys_path.c_str()); return 1; }
        FSEEK64(f, 0, SEEK_END); long long bytes = (long long) FTELL64(f); FSEEK64(f, 0, SEEK_SET);
        if (bytes % ((long long) n_embd * 4) != 0) { fprintf(stderr, "error: keys file size %lld is not a multiple of n_embd*4\n", bytes); return 1; }
        keys.resize((size_t) (bytes / 4));
        if (fread(keys.data(), 4, keys.size(), f) != keys.size()) { fprintf(stderr, "error: short read on keys\n"); return 1; }
        fclose(f);
    }
    const long n_keys = (long) (keys.size() / n_embd);
    fprintf(stderr, "model: n_layer=%d n_embd=%d; %ld keys\n", n_layer, n_embd, n_keys);

    patch_state ps;
    ps.n_embd = n_embd;

    llama_context_params cparams = llama_context_default_params();
    cparams.n_ctx = n_ctx; cparams.n_batch = n_ctx; cparams.n_ubatch = n_ctx;
    cparams.n_threads = n_threads; cparams.n_threads_batch = n_threads;
    cparams.cb_eval = cb_eval; cparams.cb_eval_user_data = &ps;
    cparams.no_perf = true;
    llama_context * ctx = llama_init_from_model(model, cparams);
    if (!ctx) { fprintf(stderr, "error: failed to create context\n"); return 1; }
    llama_batch_ext * batch = llama_batch_ext_init(ctx);
    llama_sampler * smpl = llama_sampler_chain_init(llama_sampler_chain_default_params());
    llama_sampler_chain_add(smpl, llama_sampler_init_greedy());
    const bool add_bos = llama_vocab_get_add_bos(vocab);

    FILE * fo = fopen(out_path.c_str(), "wb");
    if (!fo) { fprintf(stderr, "error: cannot write %s\n", out_path.c_str()); return 1; }
    if (cands_path.empty()) fprintf(fo, "job_id\tpatched\tn_tokens\tpatch_pos\toutput\n");
    else fprintf(fo, "job_id\tpatched\tn_tokens\tpatch_pos\tlogprobs\tcand_tokens\n");
    const int n_vocab = llama_vocab_n_tokens(vocab);
    auto logprob_of = [&](const float * lg, llama_token t) {
        float mx = lg[0]; for (int v = 1; v < n_vocab; ++v) if (lg[v] > mx) mx = lg[v];
        double se = 0; for (int v = 0; v < n_vocab; ++v) se += std::exp((double) lg[v] - mx);
        return (double) lg[t] - mx - std::log(se);
    };

    for (size_t ji = 0; ji < jobs.size(); ++ji) {
        const job & jb = jobs[ji];
        const size_t p0 = jb.text.find(SPAN_OPEN);
        const size_t p1 = p0 == std::string::npos ? std::string::npos : jb.text.find(SPAN_CLOSE, p0);
        if (p0 == std::string::npos || p1 == std::string::npos) { fprintf(stderr, "error: job %s has no marked span\n", jb.id.c_str()); return 1; }
        const std::string pre  = jb.text.substr(0, p0);
        const std::string span = jb.text.substr(p0 + SPAN_OPEN.size(), p1 - p0 - SPAN_OPEN.size());
        const std::string post = jb.text.substr(p1 + SPAN_CLOSE.size());

        std::vector<llama_token> toks = tokenize(vocab, pre, add_bos);
        auto t_span = tokenize(vocab, span, toks.empty() && add_bos);
        toks.insert(toks.end(), t_span.begin(), t_span.end());
        const int span_end = (int) toks.size();
        auto t_post = tokenize(vocab, post, false);
        toks.insert(toks.end(), t_post.begin(), t_post.end());
        if (t_span.empty()) { fprintf(stderr, "error: job %s has an empty span\n", jb.id.c_str()); return 1; }
        if ((int) toks.size() + n_predict > n_ctx) { fprintf(stderr, "error: job %s too long\n", jb.id.c_str()); return 1; }

        const bool do_patch = !(jb.keys.size() == 1 && jb.keys[0] < 0);
        ps.by_layer.assign(n_layer, nullptr);
        int n_want = 0;
        if (do_patch) {
            for (size_t q = 0; q < jb.keys.size(); ++q) {
                if (jb.keys[q] < 0 || jb.keys[q] >= n_keys) { fprintf(stderr, "error: job %s key %ld out of range\n", jb.id.c_str(), jb.keys[q]); return 1; }
                if (jb.layers[q] < 0 || jb.layers[q] >= n_layer) { fprintf(stderr, "error: job %s layer %d out of range\n", jb.id.c_str(), jb.layers[q]); return 1; }
                if (ps.by_layer[jb.layers[q]]) { fprintf(stderr, "error: job %s lists layer %d twice\n", jb.id.c_str(), jb.layers[q]); return 1; }
                ps.by_layer[jb.layers[q]] = keys.data() + (size_t) jb.keys[q] * n_embd; n_want++;
            }
        }
        ps.active = do_patch; ps.pos = span_end - 1; ps.n_tokens = (int) toks.size(); ps.applied = 0;

        llama_memory_clear(llama_get_memory(ctx), true);
        llama_sampler_reset(smpl);

        // prompt pass (patched), logits for the last token only
        llama_batch_ext_clear(batch);
        for (int k = 0; k < (int) toks.size(); ++k) {
            const int32_t idx = llama_batch_ext_add_token(batch, 0, toks[k]);
            const llama_pos pos = k;
            llama_batch_ext_set_pos(batch, idx, &pos);
        }
        llama_batch_ext_set_output_logits(batch, (int32_t) toks.size() - 1, true);
        if (llama_process(ctx, LLAMA_PROCESS_TYPE_DECODE, batch) != 0) { fprintf(stderr, "error: decode failed on job %s\n", jb.id.c_str()); return 1; }
        ps.active = false;
        if (do_patch && ps.applied != n_want) {
            fprintf(stderr, "error: job %s: %d patches applied, expected %d; stopping so no silent bad data\n", jb.id.c_str(), ps.applied, n_want);
            return 1;
        }

        if (!cands_path.empty()) {
            // multiple choice: score each candidate continuation (unpatched beyond the prompt)
            const llama_pos n_prompt = (llama_pos) toks.size();
            const float * lg0 = llama_get_logits_ith(ctx, -1);
            if (!lg0) { fprintf(stderr, "error: no logits after prompt (job %s)\n", jb.id.c_str()); return 1; }
            std::vector<float> last(lg0, lg0 + n_vocab);
            std::ostringstream lps, nts;
            const auto & cv = cands[jb.id];
            for (size_t q = 0; q < cv.size(); ++q) {
                auto ct = tokenize(vocab, cv[q], false);
                if (ct.empty()) { fprintf(stderr, "error: empty candidate in job %s\n", jb.id.c_str()); return 1; }
                double lp = logprob_of(last.data(), ct[0]);
                if (ct.size() > 1) {
                    llama_batch_ext_clear(batch);
                    for (size_t k = 0; k + 1 < ct.size(); ++k) {
                        const int32_t idx = llama_batch_ext_add_token(batch, 0, ct[k]);
                        const llama_pos pos = n_prompt + (llama_pos) k;
                        llama_batch_ext_set_pos(batch, idx, &pos);
                        llama_batch_ext_set_output_logits(batch, idx, true);
                    }
                    if (llama_process(ctx, LLAMA_PROCESS_TYPE_DECODE, batch) != 0) { fprintf(stderr, "error: candidate decode failed (job %s)\n", jb.id.c_str()); return 1; }
                    for (size_t k = 0; k + 1 < ct.size(); ++k) {
                        const float * lg = llama_get_logits_ith(ctx, (int32_t) k);
                        if (!lg) { fprintf(stderr, "error: missing candidate logits (job %s)\n", jb.id.c_str()); return 1; }
                        lp += logprob_of(lg, ct[k + 1]);
                    }
                    if (!llama_memory_seq_rm(llama_get_memory(ctx), 0, n_prompt, -1)) {
                        fprintf(stderr, "error: could not roll back the cache after a candidate (job %s); this model type needs the slow path\n", jb.id.c_str());
                        return 1;
                    }
                }
                lps << (q ? "," : "") << lp; nts << (q ? "," : "") << ct.size();
            }
            fprintf(fo, "%s\t%d\t%d\t%d\t%s\t%s\n", jb.id.c_str(), (int) do_patch, (int) toks.size(), span_end - 1, lps.str().c_str(), nts.str().c_str());
        } else {
        // greedy generation, unpatched
        std::string gen;
        llama_pos n_pos = (llama_pos) toks.size();
        for (int s = 0; s < n_predict; ++s) {
            const llama_token id = llama_sampler_sample(smpl, ctx, -1);
            if (llama_vocab_is_eog(vocab, id)) break;
            char buf[256];
            const int n = llama_token_to_piece(vocab, id, buf, sizeof(buf), 0, false);
            if (n > 0) gen.append(buf, n);
            if (gen.find('\n') != std::string::npos) break;
            llama_batch_ext_clear(batch);
            const int32_t idx = llama_batch_ext_add_token(batch, 0, id);
            llama_batch_ext_set_pos(batch, idx, &n_pos);
            llama_batch_ext_set_output_logits(batch, 0, true);
            if (llama_process(ctx, LLAMA_PROCESS_TYPE_DECODE, batch) != 0) { fprintf(stderr, "error: generation failed on job %s\n", jb.id.c_str()); return 1; }
            n_pos++;
        }
        fprintf(fo, "%s\t%d\t%d\t%d\t%s\n", jb.id.c_str(), (int) do_patch, (int) toks.size(), span_end - 1, escape_line(gen).c_str());
        }
        if ((ji + 1) % 50 == 0 || ji + 1 == jobs.size()) { fprintf(stderr, "\r[%zu/%zu]", ji + 1, jobs.size()); fflush(stderr); fflush(fo); }
    }
    fprintf(stderr, "\ndone: %s\n", out_path.c_str());
    fclose(fo);
    llama_sampler_free(smpl);
    llama_batch_ext_free(batch);
    llama_free(ctx);
    llama_model_free(model);
    llama_backend_free();
    return 0;
}
