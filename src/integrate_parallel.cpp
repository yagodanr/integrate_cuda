// This is a personal academic project. Dear PVS-Studio, please check it.
// PVS-Studio Static Code Analyzer for C, C++, C#, and Java: http://www.viva64.com

#include <iostream>
#include <iomanip>
#include <tuple>
#include <chrono>
#include <random>

#include <toml++/toml.hpp>

#include "functions.h"
#include "integrate.h"
#include "exceptions.h"

#include <thread>
#include <vector>
#include <algorithm>
#include <atomic>
#include <mutex>


double integrate(double (*func)(double, double),
                    double x_start, double y_start,
                    double x_delta, double y_delta, int x_steps, int y_steps) {
	double sum = 0.0;
    double err_accumulator = 0.0;

    for (int i = 0; i < x_steps; ++i) {
        double x = x_start + x_delta * i;

        for (int j = 0; j < y_steps; ++j) {
            double y = y_start + y_delta * j;

            double val = func(x, y) * x_delta * y_delta;

            double error;
            sum = two_sum(error, sum, val);
            err_accumulator += error;
        }
    }
    double final_sum = sum + err_accumulator;

    return final_sum;
}


void atomic_add(std::atomic<double>& shared_data, double val) {
    double old = shared_data.load(std::memory_order_relaxed);
    double desired;
    double error;
    do {
        desired = two_sum(error, old, val);
        desired += error;
    } while (!shared_data.compare_exchange_weak(
        old, desired,
        std::memory_order_release,
        std::memory_order_relaxed
    ));
}


double integrate_threaded(
    double (*func)(double, double),
    double x_start, double y_start,
    double x_delta, double y_delta,
    int x_steps, int y_steps,
    uint16_t num_threads
) {
    uint16_t T = num_threads;
    if (T == 0) T = 1;
    if (x_steps < static_cast<int>(T)) T = static_cast<uint16_t>(x_steps);

    std::vector<std::thread> threads;
    threads.reserve(T);

    int chunk = (x_steps + T - 1) / T;


    // Partials array || Uncomment code below join
    std::vector<double> partials(T, 0.0);
    auto worker = [&](uint16_t tid) {
       int begin = tid * chunk;
       int end = std::min(x_steps, begin + chunk);

       int local_x_steps = end - begin;
       double local_x_start = x_start + x_delta * begin;

       partials[tid] = integrate(
           func,
           local_x_start, y_start,
           x_delta, y_delta,
           local_x_steps, y_steps
       );
    };

    // atomic || Uncomment code below join
    // std::atomic<double> sum{0.0};
    // auto worker = [&](uint16_t tid) {
    //     int begin = tid * chunk;
    //     int end = std::min(x_steps, begin + chunk);

    //     int local_x_steps = end - begin;
    //     double local_x_start = x_start + x_delta * begin;

    //     double local_sum = integrate(
    //         func,
    //         local_x_start, y_start,
    //         x_delta, y_delta,
    //         local_x_steps, y_steps
    //     );
    //     atomic_add(sum, local_sum);
    // };

    // mutex || Uncomment code below join
    // double sum{0.0};
    // std::mutex sum_mutex;
    // auto worker = [&](uint16_t tid) {
    //     int begin = tid * chunk;
    //     int end = std::min(x_steps, begin + chunk);

    //     int local_x_steps = end - begin;
    //     double local_x_start = x_start + x_delta * begin;

    //     // sum_mutex.lock();
    //     // sum += integrate(
    //     //     func,
    //     //     local_x_start, y_start,
    //     //     x_delta, y_delta,
    //     //     local_x_steps, y_steps
    //     // );
    //     // sum_mutex.unlock();
    //     // No synchronization here
    //     double local_sum = integrate(
    //         func,
    //         local_x_start, y_start,
    //         x_delta, y_delta,
    //         local_x_steps, y_steps
    //     );

    //     // Single critical section per thread
    //     {
    //         std::lock_guard<std::mutex> lock(sum_mutex);
    //         sum += local_sum;
    //     }
    // };

    for (uint16_t t = 0; t < T; ++t) threads.emplace_back(worker, t);
    for (auto& th : threads) th.join();

    // Partials array || Uncomment also code above join
    double sum = 0.0;
    double err_accumulator = 0.0;
    for (uint16_t t = 0; t < T; ++t){
        double error;
        sum = two_sum(error, sum, partials[t]);
        err_accumulator += error;
    }
    sum += err_accumulator;

    return sum;
}

std::tuple<double, double, double, int> integrate_parallel(double (*func)(double, double),
                    double x_start, double y_start,
                    double x_end, double y_end,
                    int init_steps_x, int init_steps_y,
                    double abs_err, double rel_err,
                    int max_iter, uint16_t num_threads) {
    double x_delta = (x_end - x_start) / init_steps_x;
    double y_delta = (y_end - y_start) / init_steps_y;
    double F_k = integrate_threaded(func, x_start, y_start, x_delta, y_delta, init_steps_x, init_steps_y, num_threads);
	int steps_x = init_steps_x;
    int steps_y = init_steps_y;
    double abs_diff = std::numeric_limits<double>::max();
    double rel_diff = std::numeric_limits<double>::max();
    int k = 1;
    for (; k <= max_iter; ++k) {
        #ifdef DEBUG
        std::cout << "Iteration " << k << ": F_k = " << std::setprecision(16) << F_k << "\n";
        #endif
        double error = 0;
        double F_k1 = two_sum(error, F_k, integrate_threaded(func, x_start + x_delta/2.0, y_start, x_delta, y_delta, steps_x, steps_y, num_threads));
        F_k1 = two_sum(error, F_k1, integrate_threaded(func, x_start, y_start + y_delta/2.0, x_delta, y_delta, steps_x, steps_y, num_threads));
        F_k1 = two_sum(error, F_k1, integrate_threaded(func, x_start + x_delta/2.0, y_start + y_delta/2.0, x_delta, y_delta, steps_x, steps_y, num_threads));
        F_k1 += error;
        F_k1 /= 4.0;

        steps_x *= 2;
        steps_y *= 2;
        x_delta /= 2;
        y_delta /= 2;

        abs_diff = std::abs(F_k1 - F_k);
        rel_diff = abs_diff / std::abs(F_k1);
        #ifdef DEBUG
        std::cout << "abs_diff: " << std::setprecision(16) << abs_diff << "\nrel_diff " << rel_diff << std::endl;
        #endif
        F_k = F_k1;
        if (abs_diff < abs_err && rel_diff < rel_err) {
            break;
        }
        #ifdef DEBUG
        std::cout << std::endl;
        #endif
    }
    return {F_k, abs_diff, rel_diff, k};
}


// cmake -DCMAKE_BUILD_TYPE=Debug . -B build
// cmake --build build -j
int main(int argc, char* argv[])
{
    std::string config_path = "./data/func1.cfg";
    int function_index = 1;
    #ifdef DEBUG
    std::cout << "Config file path: " << config_path << "\n";
    std::cout << "Function index: " << command_line_options.get_function_index() << "\n";
    std::cout << "Number of threads: " << num_threads << "\n";
    #endif
    toml::table tbl;
    try
    {
        tbl = toml::parse_file(config_path);
        #ifdef DEBUG
        std::cout << "Configuration file parsed successfully " << tbl << "\n";
        #endif
    }
    catch (const toml::parse_error& err)
    {
        std::cerr << "Parsing failed:\n" << err << "\n";
        return configuration_file_parse_error::error_code;
    }

    // Parse required parameters from TOML configuration
    auto x_start_node = tbl["x_start"];
    if (!x_start_node) {
        std::cerr << "Required parameter 'x_start' is missing from configuration file\n";
        return configuration_file_parse_error::error_code;
    }
    double x_start = x_start_node.value<double>().value();

    auto y_start_node = tbl["y_start"];
    if (!y_start_node) {
        std::cerr << "Required parameter 'y_start' is missing from configuration file\n";
        return configuration_file_parse_error::error_code;
    }
    double y_start = y_start_node.value<double>().value();

    auto x_end_node = tbl["x_end"];
    if (!x_end_node) {
        std::cerr << "Required parameter 'x_end' is missing from configuration file\n";
        return configuration_file_parse_error::error_code;
    }
    double x_end = x_end_node.value<double>().value();

    auto y_end_node = tbl["y_end"];
    if (!y_end_node) {
        std::cerr << "Required parameter 'y_end' is missing from configuration file\n";
        return configuration_file_parse_error::error_code;
    }
    double y_end = y_end_node.value<double>().value();

    auto init_steps_x_node = tbl["init_steps_x"];
    if (!init_steps_x_node) {
        std::cerr << "Required parameter 'init_steps_x' is missing from configuration file\n";
        return configuration_file_parse_error::error_code;
    }
    int init_steps_x = init_steps_x_node.value<int>().value();

    auto init_steps_y_node = tbl["init_steps_y"];
    if (!init_steps_y_node) {
        std::cerr << "Required parameter 'init_steps_y' is missing from configuration file\n";
        return configuration_file_parse_error::error_code;
    }
    int init_steps_y = init_steps_y_node.value<int>().value();

    auto abs_error_node = tbl["abs_err"];
    if (!abs_error_node) {
        std::cerr << "Required parameter 'abs_err' is missing from configuration file\n";
        return configuration_file_parse_error::error_code;
    }
    double abs_err = abs_error_node.value<double>().value();

    auto rel_error_node = tbl["rel_err"];
    if (!rel_error_node) {
        std::cerr << "Required parameter 'rel_err' is missing from configuration file\n";
        return configuration_file_parse_error::error_code;
    }
    double rel_err = rel_error_node.value<double>().value();

    auto max_iter_node = tbl["max_iter"];
    if (!max_iter_node) {
        std::cerr << "Required parameter 'max_iter' is missing from configuration file\n";
        return configuration_file_parse_error::error_code;
    }
    int max_iter = max_iter_node.value<int>().value();

    #ifdef DEBUG
    std::cout << "Configuration:\n";
    std::cout << "x_start: " << x_start << "\n";
    std::cout << "y_start: " << y_start << "\n";
    std::cout << "x_end: " << x_end << "\n";
    std::cout << "y_end: " << y_end << "\n";
    std::cout << "init_steps_x: " << init_steps_x << "\n";
    std::cout << "init_steps_y: " << init_steps_y << "\n";
    std::cout << "abs_err: " << abs_err << "\n";
    std::cout << "rel_err: " << rel_err << "\n";
    std::cout << "max_iter: " << max_iter << "\n";
    #endif

    auto start = std::chrono::high_resolution_clock::now();
    auto [result, abs_diff, rel_diff, iter_count] = integrate_parallel_cuda(function_index,
                                        x_start, y_start, x_end, y_end,
                                        init_steps_x, init_steps_y, abs_err, rel_err, max_iter);
    auto end = std::chrono::high_resolution_clock::now();
    auto duration = std::chrono::duration_cast<std::chrono::milliseconds>(end - start);

    #ifdef DEBUG
    std::cout << "Final result: ";
    #endif
    std::cout << std::setprecision(16) << result << "\n";
    std::cout << std::setprecision(16) << abs_diff << "\n";
    std::cout << std::setprecision(16) << rel_diff << "\n";
    std::cout << duration.count() << "\n";
    if (iter_count > max_iter) {
        std::cerr << "Error: Maximum number of iterations reached without achieving desired precision\n";
        return precision_error::error_code;
    }

    return 0;
}