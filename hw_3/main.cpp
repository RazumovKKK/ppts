#include <iostream>
#include <iomanip>
#include <vector>
#include <chrono>
#include <cmath>
#include <algorithm>
#include <omp.h>

using namespace std;
using Clock = chrono::steady_clock;

void mul_ikj(const vector<double>& A, const vector<double>& B,
             vector<double>& C, int n)
{
    for (int i = 0; i < n; i++)
    {
        for (int k = 0; k < n; k++)
        {
            for (int j = 0; j < n; j++)
            {
                C[i * n + j] += A[i * n + k] * B[k * n + j];
            }
        }
    }
}

void mul_ikj_parallel(const vector<double>& A, const vector<double>& B,
                      vector<double>& C, int n)
{
    #pragma omp parallel for schedule(static)
    for (int i = 0; i < n; i++)
    {
        for (int k = 0; k < n; k++)
        {
            for (int j = 0; j < n; j++)
            {
                C[i * n + j] += A[i * n + k] * B[k * n + j];
            }
        }
    }
}

double max_rel_diff(const vector<double>& X, const vector<double>& Y)
{
    double res = 0;

    for (size_t i = 0; i < X.size(); i++)
    {
        res = max(res, fabs(X[i] - Y[i]) / max(fabs(Y[i]), 1e-12));
    }

    return res;
}

int main(int argc, char* argv[])
{
    int n = 1760;

    if (argc > 1)
    {
        n = stoi(argv[1]);
    }

    vector<double> A(n * n), B(n * n), C(n * n), ref(n * n);

    for (int i = 0; i < n; i++)
    {
        for (int j = 0; j < n; j++)
        {
            A[i * n + j] = 1.0 + (i + 2 * j) % 10 * 0.1;
            B[i * n + j] = 1.0 + (3 * i + j) % 10 * 0.1;
        }
    }

    mul_ikj(A, B, ref, n);

    vector<int> threads = {1, 2, 4, 8, 16};

    omp_set_dynamic(0);

    double base_time = 0;

    cout << "Matrix size: " << n << " x " << n << endl;

    for (int p : threads)
    {
        omp_set_num_threads(p);

        // Прогрев
        fill(C.begin(), C.end(), 0.0);
        mul_ikj_parallel(A, B, C, n);

        double min_time = 1e100;

        cout << "\nThreads: " << p << endl;

        for (int run = 0; run < 3; run++)
        {
            fill(C.begin(), C.end(), 0.0);

            auto t1 = Clock::now();

            mul_ikj_parallel(A, B, C, n);

            auto t2 = Clock::now();

            double time = chrono::duration<double>(t2 - t1).count();

            min_time = min(min_time, time);

            cout << "Run " << run + 1 << ": " << time << " s" << endl;

            if (max_rel_diff(C, ref) > 1e-12)
            {
                cerr << "Incorrect result!" << endl;
                return 1;
            }
        }

        if (p == 1)
        {
            base_time = min_time;
        }

        double speedup = base_time / min_time;
        double efficiency = speedup / p * 100;

        cout << fixed << setprecision(6);
        cout << "Match: YES" << endl;
        cout << "Min time: " << min_time << " s" << endl;
        cout << "Speedup: " << speedup << endl;
        cout << "Efficiency: " << efficiency << "%" << endl;
    }

    return 0;
}