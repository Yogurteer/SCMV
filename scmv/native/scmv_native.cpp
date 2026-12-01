// Native kernels for SCMV-PRF. Byte-for-byte compatible with the pure-Python
// reference in scmv/primitives.py, scmv/emvp.py and scmv/index.py; every kernel
// is cross-checked against that reference in tests/test_native.py.
//
// Field: F_p with p = 2^31 - 1. Products of two field elements are < 2^62 and are
// folded with (x & p) + (x >> 31) before accumulation, so a uint64 accumulator
// cannot overflow for rows of length < 2^32.
//
// Build: make native   (g++ -O3 -fopenmp -shared -fPIC ... -lcrypto)
#include <openssl/evp.h>
#include <openssl/hmac.h>
#include <openssl/sha.h>
#include <omp.h>

#include <algorithm>
#include <array>
#include <cstdint>
#include <cstring>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

static constexpr uint64_t P = 2147483647ULL;
static int g_threads = 4;

static inline uint32_t red(uint64_t z) {
    z = (z & P) + (z >> 31);
    z = (z & P) + (z >> 31);
    return uint32_t(z >= P ? z - P : z);
}
static inline uint64_t fold(uint64_t t) { return (t & P) + (t >> 31); }
static uint32_t power(uint32_t a, uint64_t e) {
    uint32_t r = 1;
    for (; e; e >>= 1, a = red(uint64_t(a) * a))
        if (e & 1) r = red(uint64_t(r) * a);
    return r;
}
static inline void le64(unsigned char* p, uint64_t x) {
    for (int j = 0; j < 8; j++) p[j] = uint8_t(x >> (8 * j));
}
static inline uint64_t get64(const unsigned char* p) {
    uint64_t v = 0;
    for (int j = 0; j < 8; j++) v |= uint64_t(p[j]) << (8 * j);
    return v;
}

// R_r = PRG(PRF(K_mask, e || r)): HMAC-SHA256(rootkey, <QQ e,r>) -> AES-256-CTR -> F_p
static void row_fields(const unsigned char* rootkey, uint64_t e, uint64_t row, uint32_t* out, int n) {
    unsigned char msg[16], key[32], iv[16] = {0};
    unsigned int kl = 32;
    le64(msg, e);
    le64(msg + 8, row);
    HMAC(EVP_sha256(), rootkey, 32, msg, 16, key, &kl);
    EVP_CIPHER_CTX* ctx = EVP_CIPHER_CTX_new();
    EVP_EncryptInit_ex(ctx, EVP_aes_256_ctr(), nullptr, key, iv);
    std::vector<unsigned char> zero(size_t(n) * 4, 0), raw(size_t(n) * 4);
    int filled = 0, nb;
    while (filled < n) {
        int need = (n - filled) * 4;
        EVP_EncryptUpdate(ctx, raw.data(), &nb, zero.data(), need);
        for (int j = 0; j < need; j += 4) {
            uint32_t x;
            memcpy(&x, raw.data() + j, 4);
            x &= uint32_t(P);
            if (x < P) out[filled++] = x;
        }
    }
    EVP_CIPHER_CTX_free(ctx);
}

static void shake(const char* domain, const unsigned char* tok, unsigned char* out, size_t n) {
    EVP_MD_CTX* ctx = EVP_MD_CTX_new();
    EVP_DigestInit_ex(ctx, EVP_shake256(), nullptr);
    EVP_DigestUpdate(ctx, domain, strlen(domain) + 1);  // includes the trailing \0
    EVP_DigestUpdate(ctx, tok, 32);
    EVP_DigestFinalXOF(ctx, out, n);
    EVP_MD_CTX_free(ctx);
}

struct Index {
    std::unordered_map<std::string, std::array<unsigned char, 16>> tab;
    std::vector<unsigned char> buf;
};

extern "C" {

void scmv_set_threads(int n) {
    g_threads = n;
    omp_set_num_threads(n);
}

// o = a @ v mod p, a is rows x cols
void scmv_mv(const uint32_t* a, const uint32_t* v, uint32_t* o, int64_t rows, int64_t cols) {
#pragma omp parallel for num_threads(g_threads) schedule(static)
    for (int64_t i = 0; i < rows; i++) {
        uint64_t z = 0;
        const uint32_t* r = a + uint64_t(i) * cols;
        for (int64_t j = 0; j < cols; j++) z += fold(uint64_t(r[j]) * v[j]);
        o[i] = red(z);
    }
}

// EMVP.Eval: Y[i, j] = sum_{c in B_j} a[ids[i], c] * q[c]   (a has ncols columns)
void scmv_blocks(const uint32_t* a, int64_t ncols, const int64_t* ids, int64_t rows,
                 const int64_t* idx, int s, int b, const uint32_t* q, uint32_t* o) {
#pragma omp parallel for num_threads(g_threads) schedule(static)
    for (int64_t i = 0; i < rows; i++) {
        const uint32_t* r = a + uint64_t(ids[i]) * ncols;
        for (int j = 0; j < s; j++) {
            uint64_t z = 0;
            for (int t = 0; t < b; t++) {
                int64_t c = idx[j * b + t];
                z += fold(uint64_t(r[c]) * q[c]);
            }
            o[i * s + j] = red(z);
        }
    }
}

int scmv_rank(const uint32_t* input, int rows, int cols) {
    std::vector<uint32_t> a(input, input + uint64_t(rows) * cols);
    int r = 0;
    for (int c = 0; c < cols && r < rows; c++) {
        int pick = r;
        while (pick < rows && a[uint64_t(pick) * cols + c] == 0) pick++;
        if (pick == rows) continue;
        for (int j = c; j < cols; j++) std::swap(a[uint64_t(r) * cols + j], a[uint64_t(pick) * cols + j]);
        uint32_t iv = power(a[uint64_t(r) * cols + c], P - 2);
        for (int j = c; j < cols; j++) a[uint64_t(r) * cols + j] = red(uint64_t(a[uint64_t(r) * cols + j]) * iv);
#pragma omp parallel for num_threads(g_threads) schedule(static)
        for (int i = r + 1; i < rows; i++) {
            uint32_t f = a[uint64_t(i) * cols + c];
            if (!f) continue;
            for (int j = c; j < cols; j++) {
                uint64_t z = uint64_t(a[uint64_t(i) * cols + j]) + P - red(uint64_t(f) * a[uint64_t(r) * cols + j]);
                a[uint64_t(i) * cols + j] = uint32_t(z >= P ? z - P : z);
            }
        }
        r++;
    }
    return r;
}

void scmv_mask_rows(const unsigned char* rootkey, uint64_t e, const int64_t* ids, int64_t rows, int n, uint32_t* out) {
#pragma omp parallel for num_threads(g_threads) schedule(static)
    for (int64_t i = 0; i < rows; i++) row_fields(rootkey, e, uint64_t(ids[i]), out + uint64_t(i) * n, n);
}

// rho_r = <R_r, q> for the selected rows only (row-selective mask evaluation)
void scmv_mask_dot(const unsigned char* rootkey, uint64_t e, const int64_t* ids, int64_t rows, int n,
                   const uint32_t* q, uint32_t* out) {
#pragma omp parallel for num_threads(g_threads) schedule(static)
    for (int64_t i = 0; i < rows; i++) {
        std::vector<uint32_t> r(n);
        row_fields(rootkey, e, uint64_t(ids[i]), r.data(), n);
        uint64_t z = 0;
        for (int j = 0; j < n; j++) z += fold(uint64_t(r[j]) * q[j]);
        out[i] = red(z);
    }
}

// Public random partition: Fisher-Yates over AES-256-CTR(seed) with 8-byte rejection sampling.
void scmv_partition(const unsigned char* seed, int n, int64_t* out) {
    unsigned char iv[16] = {0};
    int nb;
    EVP_CIPHER_CTX* ctx = EVP_CIPHER_CTX_new();
    EVP_EncryptInit_ex(ctx, EVP_aes_256_ctr(), nullptr, seed, iv);
    for (int i = 0; i < n; i++) out[i] = i;
    unsigned char z[8] = {0}, r8[8];
    for (int i = n - 1; i > 0; i--) {
        uint64_t m = uint64_t(i) + 1, x;
        __uint128_t lim = ((__uint128_t(1) << 64) / m) * m;
        do {
            EVP_EncryptUpdate(ctx, r8, &nb, z, 8);
            x = get64(r8);
        } while (__uint128_t(x) >= lim);
        std::swap(out[i], out[x % m]);
    }
    EVP_CIPHER_CTX_free(ctx);
}

// qt = (qbar, 1, 0...) + c ;  qh[B_j] = alpha_j * qt[B_j]
void scmv_query(const int16_t* q, int d, int n, const uint32_t* c, const uint32_t* alpha,
                const int64_t* idx, int s, int b, uint32_t* qt, uint32_t* qh) {
    for (int j = 0; j < n; j++) {
        int64_t v = j < d ? q[j] : (j == d ? 1 : 0);
        int64_t z = int64_t(c[j]) + v;
        if (z < 0) z += P;
        if (z >= int64_t(P)) z -= P;
        qt[j] = uint32_t(z);
    }
    for (int j = 0; j < s; j++)
        for (int t = 0; t < b; t++) {
            int64_t col = idx[j * b + t];
            qh[col] = red(uint64_t(qt[col]) * alpha[j]);
        }
}

// DecodeRow: Center_p( sum_j alpha_j^{-1} Y[i,j] - rho_i )
void scmv_decode(const uint32_t* y, const uint32_t* inv, const uint32_t* rho, int64_t rows, int s, int64_t* out) {
#pragma omp parallel for num_threads(g_threads) schedule(static)
    for (int64_t i = 0; i < rows; i++) {
        uint64_t z = 0;
        for (int j = 0; j < s; j++) z += fold(uint64_t(y[i * s + j]) * inv[j]);
        int64_t v = int64_t(red(z)) - int64_t(rho[i]);
        if (v < 0) v += P;
        if (v > int64_t(P / 2)) v -= P;
        out[i] = v;
    }
}

// rho for the H center rows with prepared mask heads: <R_i[:ell], (qbar,1)> + <R_i, c>
void scmv_center_rho(const uint32_t* head, int64_t H, int ell, const int16_t* q, const uint32_t* rc, uint32_t* out) {
    std::vector<uint32_t> v(ell);
    for (int j = 0; j < ell; j++) {
        int64_t x = j < ell - 1 ? q[j] : 1;
        v[j] = uint32_t(x < 0 ? x + int64_t(P) : x);
    }
#pragma omp parallel for num_threads(g_threads) schedule(static)
    for (int64_t i = 0; i < H; i++) {
        uint64_t z = 0;
        for (int j = 0; j < ell; j++) z += fold(uint64_t(head[i * ell + j]) * v[j]);
        out[i] = red(uint64_t(red(z)) + rc[i]);
    }
}

// Sort (1): per segment, cost(r0,r1) = d0[r0] + d1[r1] with d = ||qbar_half||^2 - gamma;
// keep the t cheapest cells, ties broken by cell id (stable).
void scmv_probes(const int16_t* q, const int64_t* gamma, int g, int h, int a, int t, uint16_t* out) {
    std::vector<std::pair<int64_t, int>> cost(size_t(a) * a);
    for (int u = 0; u < g; u++) {
        int64_t norm[2] = {0, 0};
        for (int j = 0; j < 2; j++)
            for (int x = 0; x < h; x++) {
                int64_t v = q[(2 * u + j) * h + x];
                norm[j] += v * v;
            }
        for (int l = 0; l < a; l++)
            for (int r = 0; r < a; r++) {
                int c = l * a + r;
                cost[c] = {norm[0] + norm[1] - gamma[(u * 2) * a + l] - gamma[(u * 2 + 1) * a + r], c};
            }
        std::partial_sort(cost.begin(), cost.begin() + t, cost.end());
        for (int j = 0; j < t; j++) out[u * t + j] = uint16_t(cost[j].second);
    }
}

void* scmv_index_create(const unsigned char* labels, const unsigned char* headers, int64_t count,
                        const unsigned char* buf, uint64_t size) {
    Index* idx = new Index;
    idx->tab.reserve(size_t(count) * 2);
    idx->buf.assign(buf, buf + size);
    for (int64_t j = 0; j < count; j++) {
        std::array<unsigned char, 16> hdr;
        memcpy(hdr.data(), headers + j * 16, 16);
        idx->tab.emplace(std::string((const char*)labels + j * 32, 32), hdr);
    }
    return idx;
}

void scmv_index_free(void* ptr) { delete static_cast<Index*>(ptr); }

// Server: open every token's list, count collision votes, select (-votes, id) Top-B.
// Returns the candidate count, or -1 if any token / header / id is invalid.
int64_t scmv_index_search(void* ptr, const unsigned char* tokens, int64_t ntok, int g, int64_t N, int64_t B,
                          int64_t* out, uint16_t* votes_out, uint64_t* postings) {
    const Index* idx = static_cast<Index*>(ptr);
    int T = g_threads;
    std::vector<uint16_t> local(uint64_t(T) * N, 0);
    std::vector<uint64_t> hits(T, 0);
    int bad = 0;
#pragma omp parallel for num_threads(T) schedule(static) reduction(| : bad)
    for (int64_t j = 0; j < ntok; j++) {
        int th = omp_get_thread_num();
        const unsigned char* tok = tokens + j * 32;
        const char* prefix = "SCMV/label/v1";
        unsigned char input[64], lab[32], hp[16];
        size_t k = strlen(prefix) + 1;
        memcpy(input, prefix, k);
        memcpy(input + k, tok, 32);
        SHA256(input, k + 32, lab);
        auto it = idx->tab.find(std::string((const char*)lab, 32));
        if (it == idx->tab.end()) { bad = 1; continue; }
        shake("SCMV/header/v1", tok, hp, 16);
        for (int z = 0; z < 16; z++) hp[z] ^= it->second[z];
        uint64_t pos = get64(hp), size = get64(hp + 8);
        if (pos + size > idx->buf.size() || size % 4) { bad = 1; continue; }
        std::vector<unsigned char> body(size);
        if (size) shake("SCMV/body/v1", tok, body.data(), size);
        hits[th] += size / 4;
        for (uint64_t off = 0; off < size; off += 4) {
            uint32_t id = 0;
            for (int z = 0; z < 4; z++) id |= uint32_t(body[off + z] ^ idx->buf[pos + off + z]) << (8 * z);
            if (int64_t(id) >= N) { bad = 1; continue; }
            local[uint64_t(th) * N + id]++;
        }
    }
    if (bad) return -1;
#pragma omp parallel for num_threads(T) schedule(static)
    for (int64_t i = 0; i < N; i++) {
        uint16_t v = 0;
        for (int t = 0; t < T; t++) v += local[uint64_t(t) * N + i];
        votes_out[i] = v;
    }
    int64_t count = 0;
    for (int score = g; score >= 1 && count < B; score--)
        for (int64_t i = 0; i < N && count < B; i++)
            if (votes_out[i] == score) out[count++] = i;
    uint64_t total = 0;
    for (auto h : hits) total += h;
    *postings = total;
    return count;
}

}  // extern "C"
