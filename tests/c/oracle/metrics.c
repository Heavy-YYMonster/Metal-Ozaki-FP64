#include "ozaki_oracle.h"

#include <limits.h>
#include <math.h>
#include <stdlib.h>

typedef struct {
    double m; /* normalized in [0.5, 1.0) when finite & non-zero */
    int e;    /* value = m * 2^e */
    int is_zero;
    int is_inf;
    int is_nan;
} scaled_mag_t;

typedef struct {
    int max_e;
    double ssq;
    int is_zero;
    int is_inf;
    int is_nan;
} fnorm_acc_t;

static scaled_mag_t smag_zero(void) {
    scaled_mag_t r = {0.0, 0, 1, 0, 0};
    return r;
}

static scaled_mag_t smag_inf(void) {
    scaled_mag_t r = {0.0, 0, 0, 1, 0};
    return r;
}

static scaled_mag_t smag_nan(void) {
    scaled_mag_t r = {0.0, 0, 0, 0, 1};
    return r;
}

static scaled_mag_t smag_mul_abs_doubles(double a, double b) {
    if (isnan(a) || isnan(b)) {
        return smag_nan();
    }
    double aa = fabs(a);
    double ab = fabs(b);
    if (isinf(aa) || isinf(ab)) {
        if (aa == 0.0 || ab == 0.0) {
            return smag_nan();
        }
        return smag_inf();
    }
    if (aa == 0.0 || ab == 0.0) {
        return smag_zero();
    }
    int ea = 0, eb = 0, ep = 0;
    double ma = frexp(aa, &ea);
    double mb = frexp(ab, &eb);
    double mp = frexp(ma * mb, &ep);
    scaled_mag_t r = {mp, ea + eb + ep, 0, 0, 0};
    return r;
}

static scaled_mag_t smag_add(scaled_mag_t a, scaled_mag_t b) {
    if (a.is_nan || b.is_nan) {
        return smag_nan();
    }
    if (a.is_inf || b.is_inf) {
        return smag_inf();
    }
    if (a.is_zero) {
        return b;
    }
    if (b.is_zero) {
        return a;
    }
    if (a.e < b.e) {
        scaled_mag_t tmp = a;
        a = b;
        b = tmp;
    }
    int diff_e = a.e - b.e;
    if (diff_e > 100) {
        return a;
    }
    double s = a.m + ldexp(b.m, -diff_e);
    int es = 0;
    double ms = frexp(s, &es);
    scaled_mag_t r = {ms, a.e + es, 0, 0, 0};
    return r;
}

static scaled_mag_t smag_abs_diff_doubles(double ch, double cr) {
    if (isnan(ch) || isnan(cr)) {
        return smag_nan();
    }
    if (ch == cr) {
        return smag_zero();
    }
    if (isinf(ch) || isinf(cr)) {
        return smag_inf();
    }
    if (ch == 0.0) {
        int er = 0;
        double mr = frexp(fabs(cr), &er);
        scaled_mag_t r = {mr, er, 0, 0, 0};
        return r;
    }
    if (cr == 0.0) {
        int eh = 0;
        double mh = frexp(fabs(ch), &eh);
        scaled_mag_t r = {mh, eh, 0, 0, 0};
        return r;
    }
    int eh = 0, er = 0;
    (void)frexp(fabs(ch), &eh);
    (void)frexp(fabs(cr), &er);
    int emax = (eh > er) ? eh : er;
    double d = fabs(ldexp(ch, -emax) - ldexp(cr, -emax));
    if (d == 0.0) {
        return smag_zero();
    }
    int ed = 0;
    double md = frexp(d, &ed);
    scaled_mag_t r = {md, emax + ed, 0, 0, 0};
    return r;
}

static scaled_mag_t smag_div(scaled_mag_t num, scaled_mag_t den) {
    if (num.is_nan || den.is_nan) {
        return smag_nan();
    }
    if (num.is_inf) {
        return den.is_inf ? smag_nan() : smag_inf();
    }
    if (den.is_inf) {
        return smag_zero();
    }
    if (num.is_zero) {
        return den.is_zero ? smag_nan() : smag_zero();
    }
    if (den.is_zero) {
        return smag_inf();
    }
    int eq = 0;
    double mq = frexp(num.m / den.m, &eq);
    scaled_mag_t r = {mq, num.e - den.e + eq, 0, 0, 0};
    return r;
}

static scaled_mag_t smag_max(scaled_mag_t cur, scaled_mag_t cand) {
    if (cur.is_nan || cand.is_nan) {
        return smag_nan();
    }
    if (cur.is_inf) {
        return cur;
    }
    if (cand.is_inf) {
        return cand;
    }
    if (cand.is_zero) {
        return cur;
    }
    if (cur.is_zero) {
        return cand;
    }
    if (cand.e != cur.e) {
        return (cand.e > cur.e) ? cand : cur;
    }
    return (cand.m > cur.m) ? cand : cur;
}

static double smag_to_double(scaled_mag_t v) {
    if (v.is_nan) {
        return NAN;
    }
    if (v.is_inf) {
        return INFINITY;
    }
    if (v.is_zero) {
        return 0.0;
    }
    return ldexp(v.m, v.e);
}

static void fnorm_accum_smag(scaled_mag_t v, fnorm_acc_t *st) {
    if (v.is_nan) {
        st->is_nan = 1;
        return;
    }
    if (v.is_inf) {
        st->is_inf = 1;
        return;
    }
    if (v.is_zero) {
        return;
    }
    if (st->is_zero) {
        st->max_e = v.e;
        st->ssq = v.m * v.m;
        st->is_zero = 0;
        return;
    }
    if (v.e > st->max_e) {
        int de = v.e - st->max_e;
        double r = (de > 500) ? 0.0 : ldexp(1.0, -de);
        st->ssq = v.m * v.m + st->ssq * (r * r);
        st->max_e = v.e;
    } else {
        int de = st->max_e - v.e;
        if (de <= 500) {
            double r = ldexp(v.m, -de);
            st->ssq += r * r;
        }
    }
}

void ozaki_compute_metrics(
    int M, int N, int K,
    const double *A, const double *B,
    const double *C_hat, const double *C_ref,
    ozaki_metrics_t *out) {
    scaled_mag_t max_elem_mag = smag_zero();
    scaled_mag_t max_abs_mag = smag_zero();
    scaled_mag_t zero_max_abs_mag = smag_zero();
    fnorm_acc_t err_acc = {0, 0.0, 1, 0, 0};
    fnorm_acc_t den_acc = {0, 0.0, 1, 0, 0};
    uint64_t zero_cnt = 0ULL;
    uint64_t max_ulp = 0ULL;

    for (int i = 0; i < M; i++) {
        for (int j = 0; j < N; j++) {
            scaled_mag_t abs_dot = smag_zero();
            for (int k = 0; k < K; k++) {
                scaled_mag_t term = smag_mul_abs_doubles(A[(size_t)i * K + k], B[(size_t)k * N + j]);
                abs_dot = smag_add(abs_dot, term);
            }
            size_t idx = (size_t)i * N + j;
            double ch = C_hat[idx];
            double cr = C_ref[idx];
            scaled_mag_t diff = smag_abs_diff_doubles(ch, cr);

            max_abs_mag = smag_max(max_abs_mag, diff);
            fnorm_accum_smag(diff, &err_acc);
            fnorm_accum_smag(abs_dot, &den_acc);

            if (abs_dot.is_zero) {
                zero_cnt++;
                zero_max_abs_mag = smag_max(zero_max_abs_mag, diff);
            } else {
                scaled_mag_t rel = smag_div(diff, abs_dot);
                max_elem_mag = smag_max(max_elem_mag, rel);
            }

            if (isfinite(ch) && isfinite(cr)) {
                ozaki_u32pair_t ph = ozaki_f64_to_u32pair(ch);
                ozaki_u32pair_t pr = ozaki_f64_to_u32pair(cr);
                uint64_t uh = ((uint64_t)ph.hi << 32) | (uint64_t)ph.lo;
                uint64_t ur = ((uint64_t)pr.hi << 32) | (uint64_t)pr.lo;
                uint64_t kh = (uh >> 63) ? (0ULL - uh) : (uh | 0x8000000000000000ULL);
                uint64_t kr = (ur >> 63) ? (0ULL - ur) : (ur | 0x8000000000000000ULL);
                uint64_t ulp = (kh >= kr) ? (kh - kr) : (kr - kh);
                if (ulp > max_ulp) {
                    max_ulp = ulp;
                }
            } else if (!(isinf(ch) && isinf(cr) && ch == cr)) {
                max_ulp = UINT64_MAX;
            }
        }
    }

    double err_norm = 0.0;
    if (err_acc.is_nan || den_acc.is_nan) {
        err_norm = NAN;
    } else if (err_acc.is_inf) {
        err_norm = den_acc.is_inf ? NAN : INFINITY;
    } else if (den_acc.is_inf) {
        err_norm = 0.0;
    } else if (!err_acc.is_zero) {
        if (den_acc.is_zero) {
            err_norm = INFINITY;
        } else {
            err_norm = ldexp(sqrt(err_acc.ssq / den_acc.ssq), err_acc.max_e - den_acc.max_e);
        }
    }

    out->err_elem = smag_to_double(max_elem_mag);
    out->err_norm = err_norm;
    out->max_abs_err = smag_to_double(max_abs_mag);
    out->zero_denom_count = zero_cnt;
    out->zero_denom_max_abs_err = smag_to_double(zero_max_abs_mag);
    out->max_ulp_diff = max_ulp;
    out->total_elements = (uint64_t)M * (uint64_t)N;
}
