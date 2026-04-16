#include <iostream>
#include <ctime>
#include <string>
#include <chrono>
#include <functional>
#include <vector>
#include <random>
#include <omp.h>

using namespace std;

#define SEED 100 // RNG

void matmult_native(const double *A, const double *B, double *C, size_t N)
{
    for (int i = 0; i < N; i++)
        for (int j = 0; j < N; j++)
            C[i * N + j] = 0.;

    for (int i = 0; i < N; i++)
        for (int j = 0; j < N; j++)
            for (int k = 0; k < N; k++)
                C[i * N + j] += A[i * N + k] * B[k * N + j];
}



void fill_matrix(size_t N, double *A, double *B);

void test(string name,
          const double *A,
          const double *B,
          size_t N,
          function<void(const double *, const double *, double *, size_t)> worker);

int main(int argc, char *argv[])
{
    if (argc != 2)
    {
        cout << "Error! input N as argument" << std::endl;
        return 0;
    }

    size_t N = stoi(argv[1]);
    double *A = new double[N * N];
    double *B = new double[N * N];
    fill_matrix(N);

    test("native", A, B, N, matmult_native);

    delete[] A;
    delete[] B;

    return 0;
}

void fill_matrix(size_t N, double *A, double *B)
{
    std::mt19937 mt(SEED);
    std::uniform_real_distribution<double> dist(0., 1.);
    for (size_t i = 0; i < N; i++)
    {
        A[i] = dist(mt);
        B[i] = dist(mt);
    }
}

void test(string name,
          const double *A,
          const double *B,
          size_t N,
          function<void(const double *, const double *, double *, size_t)> worker)
{
    double *C = new double[N * N];
    auto start = std::chrono::steady_clock::now(); // начало замера времени
    worker(A, B, C, N);
    auto stop = std::chrono::steady_clock::now(); // конец замера времени

    bool equal = true;
    
    #pragma omp parallel for reduction(&&:equal)
    for (size_t i = 0; i < N*N; i++) {
        if (fabs(C[i] - C[i]) > 1e-6f) {
            equal = false;
        }
    }

    if (equal){
        double tottime = std::chrono::duration_cast<std::chrono::milliseconds>(stop - start).count() / 1000.;
        cout << "(" << name << ") time = " << tottime << " seconds, " << (N*N*N+N)/tottime << " FLOPS, "<< (N*N*N+N)/tottime*1e-9 << " GFLOPS" << endl;
    } else {
        cerr << "(" << name << ") false in caluclations"<<endl;
    }

    delete[] C;
 
}