// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#include "logger.h"
#include "sgl/core/macros.h"
#include "sgl/core/error.h"
#include "sgl/core/platform.h"
#include "sgl/core/format.h"

#include <fmt/color.h>

#include <array>
#include <iostream>
#include <stdexcept>
#include <utility>

#ifdef __ANDROID__
#include <android/log.h>
#endif

#if SGL_WINDOWS
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#include <Windows.h>
#endif

namespace sgl {

static const std::array<std::string_view, 6> s_level_str{
    "",
    "DEBUG",
    "INFO",
    "WARN",
    "ERROR",
    "FATAL",
};

static const std::array<fmt::terminal_color, 6> s_level_color{
    fmt::terminal_color::white,
    fmt::terminal_color::magenta,
    fmt::terminal_color::cyan,
    fmt::terminal_color::yellow,
    fmt::terminal_color::red,
    fmt::terminal_color::bright_red,
};

bool ConsoleLoggerOutput::IGNORE_PRINT_EXCEPTION = false;

ConsoleLoggerOutput::ConsoleLoggerOutput(bool colored)
{
    m_colored = colored && enable_ansi_control_sequences();
}

void ConsoleLoggerOutput::write(LogLevel level, const std::string_view module, const std::string_view msg)
{
#ifdef __ANDROID__
    // On Android, use logcat instead of stdout/stderr
    android_LogPriority priority = ANDROID_LOG_INFO;
    switch (level) {
    case LogLevel::none:
        priority = ANDROID_LOG_INFO;
        break;
    case LogLevel::debug:
        priority = ANDROID_LOG_DEBUG;
        break;
    case LogLevel::info:
        priority = ANDROID_LOG_INFO;
        break;
    case LogLevel::warn:
        priority = ANDROID_LOG_WARN;
        break;
    case LogLevel::error:
        priority = ANDROID_LOG_ERROR;
        break;
    case LogLevel::fatal:
        priority = ANDROID_LOG_FATAL;
        break;
    }

    std::string_view level_str = s_level_str[static_cast<int>(level)];

    // string_view is not guaranteed to be NUL-terminated, so pass explicit lengths with %.*s.
    const int msg_len = static_cast<int>(msg.size());
    const int level_len = static_cast<int>(level_str.size());
    const int module_len = static_cast<int>(module.size());

    if (level == LogLevel::none) {
        __android_log_print(priority, "slangpy", "%.*s", msg_len, msg.data());
    } else {
        if (module.empty()) {
            __android_log_print(priority, "slangpy", "[%.*s] %.*s", level_len, level_str.data(), msg_len, msg.data());
        } else {
            __android_log_print(
                priority,
                "slangpy",
                "[%.*s] (%.*s) %.*s",
                level_len,
                level_str.data(),
                module_len,
                module.data(),
                msg_len,
                msg.data()
            );
        }
    }
#else
    // Non-Android platforms: use stdout/stderr
    std::string_view level_str = s_level_str[static_cast<int>(level)];
    fmt::terminal_color color = s_level_color[static_cast<int>(level)];

    auto write_impl = [&]()
    {
        ::FILE* stream = level >= LogLevel::error ? stderr : stdout;

        if (level == LogLevel::none) {
            fmt::print(stream, "{}\n", msg);
            return;
        }

        if (m_colored) {
            if (module.empty())
                fmt::print(stream, "[{}] {}\n", fmt::styled(level_str, fmt::fg(color)), msg);
            else
                fmt::print(
                    stream,
                    "[{}] ({}) {}\n",
                    fmt::styled(level_str, fmt::fg(color)),
                    fmt::styled(module, fmt::fg(fmt::terminal_color::bright_black)),
                    msg
                );
        } else {
            if (module.empty())
                fmt::print(stream, "[{}] {}\n", level_str, msg);
            else
                fmt::print(stream, "[{}] ({}) {}\n", level_str, module, msg);
        }
        ::fflush(stream);
    };

    if (IGNORE_PRINT_EXCEPTION) {
        try {
            write_impl();
        } catch (const std::runtime_error&) {
        }
    } else {
        write_impl();
    }
#endif
}

std::string ConsoleLoggerOutput::to_string() const
{
    return fmt::format("ConsoleLoggerOutput(colored={})", m_colored);
}

bool ConsoleLoggerOutput::enable_ansi_control_sequences()
{
    if (auto value = platform::get_environment_variable("NO_COLOR"); value && !value->empty())
        return false;

#if SGL_WINDOWS
    // Set output mode to handle virtual terminal sequences.
    HANDLE h_output = GetStdHandle(STD_OUTPUT_HANDLE);
    if (h_output == INVALID_HANDLE_VALUE)
        return false;
    DWORD mode = 0;
    if (!GetConsoleMode(h_output, &mode))
        return false;
    mode |= ENABLE_VIRTUAL_TERMINAL_PROCESSING;
    if (!SetConsoleMode(h_output, mode))
        return false;
#endif

    return true;
}

FileLoggerOutput::FileLoggerOutput(const std::filesystem::path& path)
    : m_path(path)
{
#if SGL_WINDOWS
    ::_wfopen_s(reinterpret_cast<FILE**>(&m_file), path.wstring().c_str(), L"w");
#else
    m_file = ::fopen(path.string().c_str(), "w");
#endif
}

FileLoggerOutput::~FileLoggerOutput()
{
    if (m_file)
        ::fclose(static_cast<FILE*>(m_file));
}

void FileLoggerOutput::write(LogLevel level, const std::string_view module, const std::string_view msg)
{
    if (level == LogLevel::none) {
        fmt::print(static_cast<FILE*>(m_file), "{}\n", msg);
        return;
    }

    if (module.empty())
        fmt::print(static_cast<FILE*>(m_file), "[{}] {}\n", s_level_str[int(level)], msg);
    else
        fmt::print(static_cast<FILE*>(m_file), "[{}] ({}) {}\n", s_level_str[int(level)], module, msg);
    ::fflush(static_cast<FILE*>(m_file));
}

std::string FileLoggerOutput::to_string() const
{
    return fmt::format("FileLoggerOutput(path=\"{}\")", m_path);
}

CaptureLoggerOutput::CaptureLoggerOutput(LogLevel level)
    : m_level(level)
{
}

void CaptureLoggerOutput::write(LogLevel level, const std::string_view module, const std::string_view msg)
{
    SGL_UNUSED(module);
    if (level < m_level)
        return;
    std::lock_guard<std::mutex> lock(m_mutex);
    m_messages.emplace_back(msg);
}

std::vector<std::string> CaptureLoggerOutput::take()
{
    std::lock_guard<std::mutex> lock(m_mutex);
    return std::exchange(m_messages, {});
}

std::string CaptureLoggerOutput::to_string() const
{
    return fmt::format("CaptureLoggerOutput(level={})", int(m_level));
}

void DebugConsoleLoggerOutput::write(LogLevel level, const std::string_view module, const std::string_view msg)
{
#if SGL_WINDOWS
    if (level == LogLevel::none) {
        OutputDebugStringA(fmt::format("{}\n", msg).c_str());
        return;
    }

    if (module.empty())
        OutputDebugStringA(fmt::format("[{}] {}\n", s_level_str[int(level)], msg).c_str());
    else
        OutputDebugStringA(fmt::format("[{}] ({}) {}\n", s_level_str[int(level)], module, msg).c_str());
#else
    if (module.empty())
        fprintf(stdout, "[%s] %s\n", s_level_str[int(level)].data(), msg.data());
    else
        fprintf(stdout, "[%s] (%s) %s\n", s_level_str[int(level)].data(), module.data(), msg.data());

#endif
}

std::string DebugConsoleLoggerOutput::to_string() const
{
    return "DebugConsoleLoggerOutput()";
}

Logger::Logger(LogLevel log_level, const std::string_view name, bool use_default_outputs)
    : m_level(log_level)
    , m_name(name)
    , m_outputs(std::make_shared<OutputSet>())
{
    if (use_default_outputs) {
        add_output(make_ref<ConsoleLoggerOutput>());
        if (platform::is_debugger_present())
            add_output(make_ref<DebugConsoleLoggerOutput>());
    }
}

ref<LoggerOutput> Logger::add_console_output(bool colored)
{
    ref<LoggerOutput> output = make_ref<ConsoleLoggerOutput>(colored);
    add_output(output);
    return output;
}

ref<LoggerOutput> Logger::add_file_output(const std::filesystem::path& path)
{
    ref<LoggerOutput> output = make_ref<FileLoggerOutput>(path);
    add_output(output);
    return output;
}

ref<LoggerOutput> Logger::add_debug_console_output()
{
    ref<LoggerOutput> output = make_ref<DebugConsoleLoggerOutput>();
    add_output(output);
    return output;
}

// LoggerOutput uses intrusive reference counting. For outputs implemented in Python, copying or destroying a
// ref<LoggerOutput> acquires the GIL. To avoid a lock-order inversion between the GIL and m_mutex, the mutex only
// protects native shared_ptr handles to immutable output sets. Output sets themselves are copied and destroyed after
// releasing the mutex.
Logger::OutputSnapshot Logger::output_snapshot() const
{
    std::lock_guard<std::mutex> lock(m_mutex);
    return m_outputs;
}

void Logger::publish_outputs(OutputSnapshot outputs)
{
    OutputSnapshot previous_outputs;
    {
        std::lock_guard<std::mutex> lock(m_mutex);
        if (m_outputs == outputs)
            return;

        // Move the previous snapshot into a local so its output references are released after unlocking.
        previous_outputs = std::move(m_outputs);
        m_outputs = std::move(outputs);
    }
}

template<typename Mutator>
void Logger::mutate_outputs(Mutator&& mutator)
{
    while (true) {
        OutputSnapshot outputs = output_snapshot();

        // Copying and modifying the set can retain or release Python-backed outputs, so do both without m_mutex.
        auto next_outputs = std::make_shared<OutputSet>(*outputs);
        if (!mutator(*next_outputs))
            return;

        OutputSnapshot previous_outputs;
        {
            std::lock_guard<std::mutex> lock(m_mutex);

            // Another writer published while the set was being copied. Retry against its snapshot to avoid losing
            // updates or resurrecting outputs replaced by remove_all_outputs() or use_same_outputs().
            if (m_outputs != outputs)
                continue;

            // Keep the replaced snapshot alive until after m_mutex is released.
            previous_outputs = std::move(m_outputs);
            m_outputs = std::move(next_outputs);
        }
        return;
    }
}

void Logger::use_same_outputs(const Logger& other)
{
    if (&other == this)
        return;
    publish_outputs(other.output_snapshot());
}

void Logger::add_output(ref<LoggerOutput> output)
{
    mutate_outputs(
        [&](OutputSet& outputs)
        {
            return outputs.insert(output).second;
        }
    );
}

void Logger::remove_output(ref<LoggerOutput> output)
{
    mutate_outputs(
        [&](OutputSet& outputs)
        {
            return outputs.erase(output) != 0;
        }
    );
}

void Logger::remove_all_outputs()
{
    publish_outputs(std::make_shared<OutputSet>());
}

std::string Logger::name() const
{
    std::lock_guard<std::mutex> lock(m_mutex);
    return m_name;
}

void Logger::set_name(std::string_view name)
{
    std::lock_guard<std::mutex> lock(m_mutex);
    m_name = name;
}

LogLevel Logger::level() const
{
    return m_level.load(std::memory_order_relaxed);
}

void Logger::set_level(LogLevel level)
{
    m_level.store(level, std::memory_order_relaxed);
}

void Logger::log(LogLevel level, const std::string_view msg, LogFrequency frequency) noexcept
{
    if (!should_log(level))
        return;

    OutputSnapshot outputs;
    std::string name;

    {
        std::lock_guard<std::mutex> lock(m_mutex);

        if (frequency == LogFrequency::once && is_duplicate(msg))
            return;

        // Retaining the outer shared_ptr does not touch the intrusive references stored in the immutable set.
        outputs = m_outputs;
        name = m_name;
    }

    // Outputs may re-enter the logger or call into another runtime such as Python.
    for (const auto& output : *outputs) {
        try {
            output->write(level, name, msg);
        } catch (...) {
            // A failing output must not interrupt delivery to the remaining outputs.
        }
    }
}

void log(LogLevel level, std::string_view msg, LogFrequency frequency) noexcept
{
    Logger::get().log(level, msg, frequency);
}

static ref<Logger> s_logger;
static std::once_flag s_logger_init_flag;
// Shutdown is externally synchronized with all global logger users.
static bool s_logger_shutdown{false};

// Keep the throwing diagnostic separate from the noexcept accessor. SGL_THROW would
// recursively access the logger, and a direct throw in get() triggers compiler warnings.
static void check_logger_lifetime()
{
    if (s_logger_shutdown)
        throw std::runtime_error("The global logger has been shut down.");
}

Logger& Logger::get() noexcept
{
    check_logger_lifetime();
    std::call_once(
        s_logger_init_flag,
        []()
        {
            s_logger = make_ref<Logger>();
        }
    );
    return *s_logger;
}

void Logger::static_init()
{
    // No need to do anything here since the logger will be initialized on first use.
}

void Logger::static_shutdown()
{
    // Mark shutdown before releasing outputs: their destructors may attempt to log.
    s_logger_shutdown = true;
    s_logger.reset();
}

bool Logger::is_duplicate(const std::string_view msg)
{
    auto it = m_messages.find(msg);
    if (it != m_messages.end())
        return true;
    m_messages.insert(std::string(msg));
    return false;
}

} // namespace sgl
