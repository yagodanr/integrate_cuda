#pragma once
#ifndef INTEGRATE_H
#define INTEGRATE_H

#include <tuple>
#include <cstdint>

// ── CPU serial ─────────────────────────────────────────────────────────────

double integrate(double (*func)(double, double),
                 double x_start, double y_start,
                 double x_delta, double y_delta,
                 int x_steps,   int y_steps);

// [result, abs_diff, rel_diff, iter_count]
std::tuple<double, double, double, int>
integrate_serial(double (*func)(double, double),
                 double x_start, double y_start,
                 double x_end,   double y_end,
                 int init_steps_x, int init_steps_y,
                 double abs_err, double rel_err,
                 int max_iter);

// ── CPU parallel (std::thread) ─────────────────────────────────────────────

double integrate_threaded(
    double (*func)(double, double),
    double x_start, double y_start,
    double x_delta, double y_delta,
    int x_steps,   int y_steps,
    uint16_t num_threads
);

// [result, abs_diff, rel_diff, iter_count]
std::tuple<double, double, double, int>
integrate_parallel(double (*func)(double, double),
                   double x_start, double y_start,
                   double x_end,   double y_end,
                   int init_steps_x, int init_steps_y,
                   double abs_err, double rel_err,
                   int max_iter, uint16_t num_threads);

// ── GPU (CUDA) ─────────────────────────────────────────────────────────────

// Single kernel launch over the given grid (mirrors integrate_threaded).
// func_idx : 1-based index matching the functions[] array in functions.h
double integrate_cuda(
    int    func_idx,
    double x_start, double y_start,
    double x_delta, double y_delta,
    int    x_steps, int y_steps
);

// Iterative grid-doubling refinement on the GPU (mirrors integrate_parallel).
// [result, abs_diff, rel_diff, iter_count]
std::tuple<double, double, double, int>
integrate_parallel_cuda(
    int    func_idx,
    double x_start, double y_start,
    double x_end,   double y_end,
    int    init_steps_x, int init_steps_y,
    double abs_err, double rel_err,
    int    max_iter
);

#endif // INTEGRATE_H