#ifndef EXCEPTIONS_H
#define EXCEPTIONS_H
#include <stdexcept>
#include <string>

struct app_error : public std::runtime_error {
    using std::runtime_error::runtime_error;
    static const int error_code;
};

struct wrong_number_arguments_error : public app_error {
    using app_error::app_error;
    static const int error_code = 1;
};

struct wrong_function_index_error : public app_error {
    using app_error::app_error;
    static const int error_code = 2;
};

struct configuration_file_open_error : public app_error {
    using app_error::app_error;
    static const int error_code = 3;
};

struct configuration_file_parse_error : public app_error {
    using app_error::app_error;
    static const int error_code = 5;
};

struct precision_error : public app_error {
    using app_error::app_error;
    static const int error_code = 16;
};

#endif // EXCEPTIONS_H