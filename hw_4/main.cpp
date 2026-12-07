#include <iostream>
#include <mpi.h>
#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <iomanip>
#include <limits>
#include <map>
#include <random>
#include <string>
#include <vector>

using namespace std;

void multiply(const vector<double>& A, const vector<double>& B,
              vector<double>& C, int rows, int n)
{
    for (int i = 0; i < rows; ++i)
        for (int k = 0; k < n; ++k)
            for (int j = 0; j < n; ++j)
                C[i * n + j] += A[i * n + k] * B[k * n + j];
}

double relative_error(const vector<double>& C, const vector<double>& reference)
{
    double error = 0;
    for (size_t i = 0; i < C.size(); ++i)
    {
        if (!isfinite(C[i]) || !isfinite(reference[i]))
            return numeric_limits<double>::infinity();
        error = max(error, abs(C[i] - reference[i]) / max(1.0, abs(reference[i])));
    }
    return error;
}

int main(int argc, char* argv[])
{
    MPI_Init(&argc, &argv);
    int rank, processes;
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    MPI_Comm_size(MPI_COMM_WORLD, &processes);

    if (argc < 2 || argc > 3)
    {
        if (rank == 0) cerr << "Usage: matrix_simple N [repeats>=3]\n";
        MPI_Finalize();
        return 1;
    }
    const int n = atoi(argv[1]);
    const int repeats = argc == 3 ? atoi(argv[2]) : 3;
    if (n <= 0 || repeats < 3 || processes > 20 || n > numeric_limits<int>::max() / n)
    {
        if (rank == 0) cerr << "Use N>0 with N*N<=INT_MAX, >=3 repetitions and <=20 processes\n";
        MPI_Finalize();
        return 1;
    }

    vector<int> counts(processes), offsets(processes);
    int offset = 0;
    for (int p = 0; p < processes; ++p)
    {
        counts[p] = (n / processes + (p < n % processes)) * n;
        offsets[p] = offset;
        offset += counts[p];
    }
    const int local_rows = counts[rank] / n;
    vector<double> A, C, reference, B(n * n);
    vector<double> local_A(max(1, counts[rank]));
    vector<double> local_C(max(1, counts[rank]));
    if (rank == 0)
    {
        A.resize(n * n);
        C.resize(n * n);
        reference.resize(n * n, 0.0);
        mt19937 generator(123);
        uniform_real_distribution<double> random_value(-1.0, 1.0);
        for (int i = 0; i < n * n; ++i)
        {
            A[i] = random_value(generator);
            B[i] = random_value(generator);
        }
        multiply(A, B, reference, n, n);
    }

    char host[MPI_MAX_PROCESSOR_NAME] = {};
    int length;
    MPI_Get_processor_name(host, &length);
    vector<char> hosts(processes * MPI_MAX_PROCESSOR_NAME);
    MPI_Gather(host, MPI_MAX_PROCESSOR_NAME, MPI_CHAR, hosts.data(),
               MPI_MAX_PROCESSOR_NAME, MPI_CHAR, 0, MPI_COMM_WORLD);
    if (rank == 0)
    {
        map<string, int> placement;
        for (int p = 0; p < processes; ++p)
            ++placement[string(hosts.data() + p * MPI_MAX_PROCESSOR_NAME)];
        cout << "N=" << n << ", P=" << processes << '\n';
        for (const auto& entry : placement)
            cout << entry.first << ": " << entry.second << " processes\n";
        cout << "trial,total_s,scatter_s,bcast_s,compute_s,gather_s,error,correct\n"
             << scientific << setprecision(9);
    }

    double best_total = numeric_limits<double>::infinity();
    int best_trial = 0;
    int success = 1;
    for (int trial = -1; trial < repeats; ++trial)
    {
        fill(local_C.begin(), local_C.end(), 0.0);
        MPI_Barrier(MPI_COMM_WORLD);
        double t0 = MPI_Wtime();
        MPI_Scatterv(rank == 0 ? A.data() : nullptr, counts.data(), offsets.data(),
                     MPI_DOUBLE, local_A.data(), counts[rank], MPI_DOUBLE,
                     0, MPI_COMM_WORLD);
        double t1 = MPI_Wtime();
        MPI_Bcast(B.data(), n * n, MPI_DOUBLE, 0, MPI_COMM_WORLD);
        double t2 = MPI_Wtime();
        multiply(local_A, B, local_C, local_rows, n);
        double t3 = MPI_Wtime();
        MPI_Gatherv(local_C.data(), counts[rank], MPI_DOUBLE,
                    rank == 0 ? C.data() : nullptr, counts.data(), offsets.data(),
                    MPI_DOUBLE, 0, MPI_COMM_WORLD);
        double t4 = MPI_Wtime();
        if (trial == -1) continue;

        double local_time[5] = {t4 - t0, t1 - t0, t2 - t1, t3 - t2, t4 - t3};
        double time[5];
        MPI_Reduce(local_time, time, 5, MPI_DOUBLE, MPI_MAX, 0, MPI_COMM_WORLD);
        if (rank == 0)
        {
            double error = relative_error(C, reference);
            bool correct = error <= 1e-10;
            if (!correct) success = 0;
            cout << trial + 1;
            for (double seconds : time) cout << ',' << seconds;
            cout << ',' << error << ',' << (correct ? "YES" : "NO") << '\n';
            if (time[0] < best_total)
            {
                best_total = time[0];
                best_trial = trial + 1;
            }
        }
    }
    if (rank == 0)
        cout << "Minimum total: " << best_total << " s (trial " << best_trial << ")\n";
    MPI_Bcast(&success, 1, MPI_INT, 0, MPI_COMM_WORLD);
    MPI_Finalize();
    return success ? 0 : 1;
}
