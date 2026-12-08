/* Time a fresh analysis, factorization and solve for one real nonsymmetric CSR system. */
#include <mkl.h>
#include <stdio.h>
#include <stdlib.h>
#include <time.h>

static double seconds(void) {
    struct timespec t;
    clock_gettime(CLOCK_MONOTONIC, &t);
    return t.tv_sec + 1.e-9 * t.tv_nsec;
}

static void *read_array(FILE *fp, size_t count, size_t size) {
    void *array = malloc(count * size);
    if (!array || fread(array, size, count, fp) != count) {
        fprintf(stderr, "Could not read benchmark input\n");
        exit(1);
    }
    return array;
}

int main(int argc, char **argv) {
    if (argc != 5) return 1;
    _Static_assert(sizeof(MKL_INT) == 8, "Compile with the ILP64 interface");
    FILE *fp = fopen(argv[1], "rb");
    if (!fp) return 1;
    MKL_INT dims[3];
    if (fread(dims, sizeof(MKL_INT), 3, fp) != 3) return 1;
    MKL_INT n = dims[0], nnz = dims[1], nrhs = dims[2];
    MKL_INT *ia = read_array(fp, n + 1, sizeof(MKL_INT));
    MKL_INT *ja = read_array(fp, nnz, sizeof(MKL_INT));
    double *a = read_array(fp, nnz, sizeof(double));
    double *b = read_array(fp, n * nrhs, sizeof(double));
    double *x = calloc(n * nrhs, sizeof(double));
    fclose(fp);
    if (!x) return 1;

    int threads = atoi(argv[3]), repeats = atoi(argv[4]);
    mkl_set_dynamic(0);
    mkl_set_num_threads(threads);
    if (mkl_get_max_threads() != threads) return 1;
    for (int rep = -1; rep < repeats; rep++) {
        void *pt[64] = {0};
        MKL_INT iparm[64], mtype = 11, one = 1, silent = 0, error = 0, dummy = 0;
        pardisoinit(pt, &mtype, iparm);
        iparm[34] = 1; /* zero-based CSR */
        MKL_INT phases[] = {11, 22, 33, -1};
        double times[4];
        for (int i = 0; i < 4; i++) {
            double start = seconds();
            pardiso(pt, &one, &one, &mtype, &phases[i], &n, a, ia, ja, &dummy,
                    &nrhs, iparm, &silent, b, x, &error);
            times[i] = seconds() - start;
            if (error) {
                fprintf(stderr, "PARDISO phase %lld error %lld\n",
                        (long long)phases[i], (long long)error);
                return 1;
            }
        }
        if (rep >= 0) printf("%.9f %.9f %.9f\n", times[0], times[1], times[2]);
    }
    fp = fopen(argv[2], "wb");
    if (!fp || fwrite(x, sizeof(double), n * nrhs, fp) != (size_t)n * nrhs) return 1;
    return fclose(fp) != 0;
}
