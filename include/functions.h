#pragma once
#ifndef FUNCTIONS_H
#define FUNCTIONS_H

#include <math.h>
#include <algorithm>

double two_sum(double &error, double a, double b) {
    double s = a + b;
    double b_virtual = s - a;
    double a_virtual = s - b_virtual;
    error = (b - b_virtual) + (a - a_virtual);
    return s;
}

double func1(double x, double y) {
    // de Jong's function
    double sum = 0.0;
	double err_accumulator = 0.0;
    for (int i = -2; i <= 2; ++i) {
        for (int j = -2; j <= 2; ++j) {
			double x1 = std::fma(-16.0, j, x);
			double x2 = std::fma(-16.0, i, y);
			double val = 1.0 / (std::fma(5.0, i, j) + 13.0 + x1*x1*x1*x1*x1*x1 + x2*x2*x2*x2*x2*x2);

			double error;
        	sum = two_sum(error, sum, val);
        	err_accumulator += error;
        }
    }
	sum += err_accumulator;
    return 1.0 / (sum + 0.002);
}

double func2(double x, double y) {
    const static double a = 20.0;
    const static double b = 0.2;
    const static double c = 2.0*M_PI;

    return -a * std::exp(-b * sqrt(1.0/2.0 * std::fma(x, x, y * y))) - std::exp(1.0/2.0 * (cos(c*x) + cos(c*y))) + a + exp(1.0);
};

double func3(double x, double y) {
    const static int m = 5;
    const static double a1[] = {1.0, 2.0, 1.0, 1.0, 5.0};
    const static double a2[] = {4.0, 5.0, 1.0, 2.0, 4.0};
    const static double c[]  = {2.0, 1.0, 4.0, 7.0, 2.0};

    double sum = 0.0;

    for(int i=0; i<m; ++i) {
		double dx = x - a1[i];
		double dy = y - a2[i];
		double r = std::fma(dx, dx, dy * dy);
        sum -= c[i] * std::exp((-1.0 * r) / M_PI) * std::cos(M_PI * r);
    }
    return sum;

};

double func4(double x, double y) {
    const static int m = 5;

    double sum_x = 0.0, err_x = 0.0;
    double sum_y = 0.0, err_y = 0.0;

    for (int i = 1; i <= m; ++i) {
        const double di = (double)i;
        const double coef = di + 1.0;

        double val_x = di * std::cos(std::fma(coef, x, 1.0));
        double val_y = di * std::cos(std::fma(coef, y, 1.0));

        double error_x;
        sum_x = two_sum(error_x, sum_x, val_x);
        err_x += error_x;

        double error_y;
        sum_y = two_sum(error_y, sum_y, val_y);
        err_y += error_y;
    }

    return - (sum_x + err_x) * (sum_y + err_y);
}

constexpr double (*functions[])(double, double) = {func1, func2, func3, func4};
#endif //FUNCTIONS_H