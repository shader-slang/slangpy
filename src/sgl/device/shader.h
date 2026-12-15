// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#pragma once

#include "sgl/device/fwd.h"
#include "sgl/device/types.h"
#include "sgl/device/reflection.h"
#include "sgl/device/device_child.h"

#include "sgl/core/object.h"
#include "sgl/core/enum.h"

#include <exception>
#include <map>
#include <memory>
#include <set>
#include <span>
#include <string>
#include <vector>

#include <slang.h>

namespace sgl {

/// \brief Type conformance entry.
/// Type conformances are used to narrow the set of types supported by a slang interface.
/// They can be specified on an entry point to omit generating code for types that do not conform.
struct SGL_API TypeConformance {
    /// Name of the interface.
    std::string interface_name;
    /// Name of the concrete type.
    std::string type_name;
    /// Unique id per type for an interface (optional).
    int32_t id{-1};

    TypeConformance() = default;
    TypeConformance(std::string_view interface_name, std::string_view type_name, int32_t id = -1)
        : interface_name(interface_name)
        , type_name(type_name)
        , id(id)
    {
    }

    std::string to_string() const;

    auto operator<=>(const TypeConformance&) const = default;
};

/// Exception thrown on compilation errors.
class SlangCompileError : public std::runtime_error {
public:
    SlangCompileError(const std::string& what)
        : std::runtime_error(what)
    {
    }
};

/// Slang matrix layout modes.
enum class SlangMatrixLayout {
    row_major = SLANG_MATRIX_LAYOUT_ROW_MAJOR,
    column_major = SLANG_MATRIX_LAYOUT_COLUMN_MAJOR,
};

SGL_ENUM_INFO(
    SlangMatrixLayout,
    {
        {SlangMatrixLayout::row_major, "row_major"},
        {SlangMatrixLayout::column_major, "column_major"},
    }
);
SGL_ENUM_REGISTER(SlangMatrixLayout);

/// Slang floating point modes.
enum class SlangFloatingPointMode {
    default_ = SLANG_FLOATING_POINT_MODE_DEFAULT,
    fast = SLANG_FLOATING_POINT_MODE_FAST,
    precise = SLANG_FLOATING_POINT_MODE_PRECISE,
};

SGL_ENUM_INFO(
    SlangFloatingPointMode,
    {
        {SlangFloatingPointMode::default_, "default"},
        {SlangFloatingPointMode::fast, "fast"},
        {SlangFloatingPointMode::precise, "precise"},
    }
);
SGL_ENUM_REGISTER(SlangFloatingPointMode);

/// Slang debug info levels.
enum class SlangDebugInfoLevel {
    /// No debug information.
    none = SLANG_DEBUG_INFO_LEVEL_NONE,
    /// Emit as little debug information as possible, while still supporting stack traces.
    minimal = SLANG_DEBUG_INFO_LEVEL_MINIMAL,
    /// Emit whatever is the standard level of debug information for each target.
    standard = SLANG_DEBUG_INFO_LEVEL_STANDARD,
    /// Emit as much debug information as possible for each target.
    maximal = SLANG_DEBUG_INFO_LEVEL_MAXIMAL,
};

SGL_ENUM_INFO(
    SlangDebugInfoLevel,
    {
        {SlangDebugInfoLevel::none, "none"},
        {SlangDebugInfoLevel::minimal, "minimal"},
        {SlangDebugInfoLevel::standard, "standard"},
        {SlangDebugInfoLevel::maximal, "maximal"},
    }
);
SGL_ENUM_REGISTER(SlangDebugInfoLevel);

/// Slang optimization levels.
enum class SlangOptimizationLevel {
    /// No optimizations.
    none = SLANG_OPTIMIZATION_LEVEL_NONE,
    /// Default optimization level: balance code quality and compilation time.
    default_ = SLANG_OPTIMIZATION_LEVEL_DEFAULT,
    /// Optimize aggressively.
    high = SLANG_OPTIMIZATION_LEVEL_HIGH,
    /// Include optimizations that may take a very long time, or may involve severe space-vs-speed tradeoffs.
    maximal = SLANG_OPTIMIZATION_LEVEL_MAXIMAL,
};

SGL_ENUM_INFO(
    SlangOptimizationLevel,
    {
        {SlangOptimizationLevel::none, "none"},
        {SlangOptimizationLevel::default_, "default"},
        {SlangOptimizationLevel::high, "high"},
        {SlangOptimizationLevel::maximal, "maximal"},
    }
);
SGL_ENUM_REGISTER(SlangOptimizationLevel);

/// Slang compiler options.
/// Can be set when creating a Slang session.
struct SlangCompilerOptions {
    /// Specifies a list of include paths to be used when resolving module/include paths.
    std::vector<std::filesystem::path> include_paths;

    /// Specifies a list of preprocessor defines.
    std::map<std::string, std::string> defines;

    /// Backend compilation profile, e.g. sm_6_6, spirv_1_6, or compute_75.
    /// None selects device defaults. Explicit profiles do not inherit optional device capabilities.
    /// Native Slang profiles can permit higher shader requirements. CUDA profiles select an exact NVRTC architecture.
    std::optional<std::string> profile;

    /// Specifies the matrix layout.
    /// Defaults to row-major.
    SlangMatrixLayout matrix_layout{SlangMatrixLayout::row_major};

    /// Specifies a list of warnings to disable (warning codes or names).
    std::vector<std::string> disable_warnings;

    /// Specifies a list of warnings to enable (warning codes or names).
    std::vector<std::string> enable_warnings;

    /// Specifies a list of warnings to be treated as errors
    /// (warning codes or names, or "all" to indicate all warnings).
    std::vector<std::string> warnings_as_errors;

    /// Turn on/off downstream compilation time report.
    bool report_downstream_time{false};

    /// Turn on/off reporting of time spend in different parts of the compiler.
    bool report_perf_benchmark{false};

    /// Specifies whether or not to skip the validation step after emitting SPIRV.
    bool skip_spirv_validation{false};

    //
    // Target options.
    // These can be extended/overriden at link time.
    //

    /// Specifies the floating point mode.
    SlangFloatingPointMode floating_point_mode{SlangFloatingPointMode::default_};

    /// Specifies the level of debug information to include in the generated code.
    SlangDebugInfoLevel debug_info{SlangDebugInfoLevel::none};

    /// Specifies the optimization level.
    SlangOptimizationLevel optimization{SlangOptimizationLevel::default_};

    /// Specifies a list of additional arguments to be passed to the downstream compiler.
    /// Only forwarded to downstream compilers that accept pass-through arguments: DXC (D3D12)
    /// and NVRTC (CUDA). Ignored for other backends.
    /// Arguments must be compatible with the selected profile; use profile for target selection.
    std::vector<std::string> downstream_args;

    /// When set will dump the intermediate source output.
    bool dump_intermediates{false};

    /// The file name prefix for the intermediate source output.
    std::string dump_intermediates_prefix;

    /// Enable experimental Slang features (required for neural module).
    bool enable_experimental_features{false};
};

/// Slang link options.
/// These can optionally be set when linking a shader program.
struct SlangLinkOptions {
    /// Specifies the floating point mode.
    std::optional<SlangFloatingPointMode> floating_point_mode;

    /// Specifies the level of debug information to include in the generated code.
    std::optional<SlangDebugInfoLevel> debug_info;

    /// Specifies the optimization level.
    std::optional<SlangOptimizationLevel> optimization;

    /// Specifies a list of additional arguments to be passed to the downstream compiler.
    /// Only forwarded to downstream compilers that accept pass-through arguments: DXC (D3D12)
    /// and NVRTC (CUDA). Ignored for other backends.
    /// Arguments must be compatible with the session's selected profile; use profile for target selection.
    std::optional<std::vector<std::string>> downstream_args;

    /// When set will dump the intermediate source output.
    std::optional<bool> dump_intermediates;

    /// The file name prefix for the intermediate source output.
    std::optional<std::string> dump_intermediates_prefix;

    /// Callable shaders linked individually with their own modules. These must use a compatible
    /// subset of the main program's global bindings and no local shader arguments.
    std::vector<ref<SlangEntryPoint>> independent_callables;
};

struct SlangSessionData;
struct SlangModuleDesc;
struct SlangModuleData;
struct SlangEntryPointData;
struct ShaderProgramData;

/// Intermediate structure used during a build that stores new session, module,
/// program and entry point information. This is populated during a build, then
/// applied to all built modules/entrypoints/programs at once on success.
struct SlangSessionBuild {
    ref<SlangSessionData> session;
    std::map<const SlangModule*, ref<SlangModuleData>> modules;
    std::map<const ShaderProgram*, ref<ShaderProgramData>> programs;
    std::map<const SlangEntryPoint*, ref<SlangEntryPointData>> entry_points;
};

/// Descriptor for slang session initialization.
struct SlangSessionDesc {
    SlangCompilerOptions compiler_options;
    bool add_default_include_paths{true};
    std::optional<std::filesystem::path> cache_path;
};

/// Internal data stored once the slang session has been created.
struct SlangSessionData : Object {
    SGL_OBJECT(SlangSessionData)

    /// Pointer to internal slang session.
    Slang::ComPtr<slang::ISession> slang_session;

    /// Set of all currently loaded slang modules.
    std::set<slang::IModule*> loaded_modules;

    /// Unique session hash.
    std::string uid;

    /// Whether this session requires the NVAPI declarations.
    bool enable_nvapi{false};

    /// List of include paths used for resolving module/include paths.
    std::vector<std::filesystem::path> include_paths;

    /// True if session cache is enabled.
    bool cache_enabled{false};

    /// Cache root path.
    std::filesystem::path cache_path;

    /// One cache path for each include path under the root cache path.
    std::vector<std::filesystem::path> cache_include_paths;

    /// Finds fully qualified module name by scanning the cache and include paths.
    std::string resolve_module_name(std::string_view module_name) const;
};

/// Private implementation of module prefetching for SlangSession (defined in shader.cpp).
class SlangModulePrefetcher;

/// A slang session, used to load modules and link programs.
class SGL_API SlangSession : public Object {
    SGL_OBJECT(SlangSession)
public:
    ~SlangSession();

    /// Fully recreates this session and any loaded modules or linked programs.
    void recreate_session();

    Device* device() const { return m_device; }
    const SlangSessionDesc& desc() const { return m_desc; }

    /// Load a module by name.
    /// Returns the existing module if load_module already loaded the same name and that module is still alive.
    ref<SlangModule> load_module(std::string_view module_name);

    /// Load a module from string source code.
    /// Returns the existing module if load_module_from_source already loaded the same name, source and path
    /// and that module is still alive.
    ref<SlangModule> load_module_from_source(
        std::string_view module_name,
        std::string_view source,
        std::optional<std::filesystem::path> path = {}
    );

    /// Load a module on a background thread, so that a later load_module of the same module is fast.
    ///
    /// Only the device's default session supports prefetching (see Device::prefetch_module), and only until it is
    /// first used: the first call that loads a module, links a program or accesses the Slang session waits for the
    /// background thread and ends prefetching. Later prefetch requests are ignored with a warning.
    ///
    /// Prefetching is a hint: errors are reported by the later load_module, not here.
    void prefetch_module(std::string_view module_name);

    /// Load a module from source on a background thread. Same rules as prefetch_module.
    void prefetch_module_from_source(
        std::string_view module_name,
        std::string_view source,
        std::optional<std::filesystem::path> path = {}
    );

    /// True while module prefetching is possible (see prefetch_module).
    bool is_prefetching() const;

    /// Wait for prefetched modules to finish loading. Ends prefetching (see prefetch_module).
    void wait_for_prefetch() { _finish_prefetch(); }

    /// Compose multiple modules into a single composed module.
    /// The composed module provides a unified layout and entry point access across all source modules.
    /// Unlike loading, every call creates a new module.
    ref<SlangModule> compose_modules(
        std::string_view name,
        std::vector<ref<SlangModule>> modules,
        std::span<const TypeConformance> type_conformances = {}
    );

    /// Link a program with a set of modules and entry points.
    ref<ShaderProgram> link_program(
        std::vector<ref<SlangModule>> modules,
        std::vector<ref<SlangEntryPoint>> entry_points,
        std::optional<SlangLinkOptions> link_options = {}
    );

    /// Load a program from a given module with a set of entry
    /// points. Internally this simply wraps link_program without
    /// requiring the user to explicitly load modules.
    ref<ShaderProgram> load_program(
        std::string_view module_name,
        std::vector<std::string_view> entry_point_names,
        std::optional<std::string_view> additional_source = {},
        std::optional<SlangLinkOptions> link_options = {}
    );

    /// Load the source code for a given module.
    std::string load_source(std::string_view module_name);

    /// Get the Slang session. Ends prefetching and may wait for it (see prefetch_module).
    slang::ISession* get_slang_session() const;

    std::string to_string() const override;

    // Internal functions to link programs+modules to their owning session
    void _register_program(ShaderProgram* program);
    void _unregister_program(ShaderProgram* program);
    void _register_module(SlangModule* module);
    void _unregister_module(SlangModule* module);
    void _forget_loaded_module(SlangModule* module);

    /// End prefetching: stop accepting prefetch requests and wait for the prefetch worker to finish.
    /// Called by every function that uses the Slang session or the device's Slang global session.
    /// Cheap once prefetching has ended.
    void _finish_prefetch() const;

    /// End prefetching, discarding queued requests. Used when closing the device.
    void _stop_prefetch();

    // Internal access to the built session data.
    ref<SlangSessionData> _data() { return m_data; }

private:
    SlangSession(ref<Device> device, SlangSessionDesc desc);
    void init();

    /// Accept prefetch requests until the session is first used. Called by the device for its default session.
    void enable_prefetch();

    /// Queue a module for prefetching, or warn if this session does not prefetch.
    void enqueue_prefetch(SlangModuleDesc desc);

    ref<Device> m_device;

    /// Descriptor containing all info required to build the session.
    SlangSessionDesc m_desc;

    /// Data pointer contains all slang pointers + data resulting from build.
    ref<SlangSessionData> m_data;

    /// Global NVAPI module linked to all programs.
    ref<SlangModule> m_nvapi_module;

    /// All loaded sgl modules (wrappers around IModule returned from load_module).
    /// Note: this is a vector, as order of creation matters.
    std::vector<SlangModule*> m_registered_modules;

    /// Live modules created by load_module and load_module_from_source, by module name.
    /// Entries are removed when the module is destroyed.
    std::map<std::string, SlangModule*, std::less<>> m_loaded_modules;

    /// All created sgl programs (via link_program)
    std::set<ShaderProgram*> m_registered_programs;

    void update_module_cache_and_dependencies();
    void write_module_to_cache(slang::IModule* module);

    /// Load the NVAPI declarations if the session needs them and they are not loaded yet.
    void load_nvapi_module();

    /// Loads modules on a background thread. Only set for the device's default session.
    /// Lives until the session is destroyed, as _finish_prefetch() reads it without synchronization.
    std::unique_ptr<SlangModulePrefetcher> m_prefetcher;

    void create_session(SlangSessionBuild& build);

    /// Helper to create a module, updating cache afterwards.
    ref<SlangModule> create_module(SlangModuleDesc desc);

    /// Return the live module loaded with the same descriptor, or create and remember a new one.
    ref<SlangModule> load_cached_module(SlangModuleDesc desc);

    friend class Device;
    friend class SlangModulePrefetcher;
};

struct SlangModuleDesc {
    /// Required module name
    std::string module_name;

    /// Optional module source. If not specified slang module resolution is used.
    std::optional<std::string> source;

    /// If source specified, additional path for compilation.
    std::optional<std::filesystem::path> path;

    /// Source modules that are composed together to form this module (for composed modules only).
    std::vector<ref<SlangModule>> source_modules;

    /// Type conformances to apply when composing modules.
    std::vector<TypeConformance> type_conformances;

    /// Returns true if this is a composed module (has source modules).
    bool is_composed() const { return !source_modules.empty(); }
};

/// Backing storage for one compilation. Slang components borrow their session.
struct SlangComponentData : detail::ReflectionOwner {
    SlangComponentData(Device* device, slang::ISession* session, slang::IComponentType* component = nullptr)
        : m_device(device)
        , session(session)
        , component(component)
    {
    }

    Device* device() const override { return m_device.get(); }
    slang::IComponentType* slang_component_type() const override { return component.get(); }

private:
    ref<Device> m_device;

public:
    Slang::ComPtr<slang::ISession> session;
    Slang::ComPtr<slang::IComponentType> component;
};

struct SlangModuleData : SlangComponentData {
    SGL_OBJECT(SlangModuleData)
    using SlangComponentData::SlangComponentData;

    /// The underlying slang module (null for composed modules).
    slang::IModule* slang_module = nullptr;

    std::string name;
    std::filesystem::path path;
};

class SGL_API SlangModule : public Object {
    SGL_OBJECT(SlangModule)
public:
    SlangModule(ref<SlangSession> session, const SlangModuleDesc& desc);
    ~SlangModule();

    // Deleted because the hot reload mechanism in SlangSession assumes only objects created by it exist.
    SGL_NON_COPYABLE_AND_MOVABLE(SlangModule);

    /// Loads slang module and outputs the resulting SlangModuleData in current build info.
    void load(SlangSessionBuild& build) const;

    /// Finds this module in current build and updates internal m_data to point at it.
    void store_built_data(SlangSessionBuild& build_data);

    /// Repopulates a build structure with reference to internal m_data ptr.
    void populate_build_data(SlangSessionBuild& build_data) const;

    /// The session from which this module was built.
    SlangSession* session() const { return m_session; }

    /// Descriptor that holds all data required to create this module.
    const SlangModuleDesc& desc() const { return m_desc; }

    /// Returns true if this is a composed module.
    bool is_composed() const { return m_desc.is_composed(); }

    /// Source modules that make up this composed module (empty for non-composed modules).
    const std::vector<ref<SlangModule>>& source_modules() const { return m_desc.source_modules; }

    /// Module name.
    const std::string& name() const { return m_data->name; }

    /// Module source path. This can be empty if the module was generated from a string.
    const std::filesystem::path& path() const { return m_data->path; }

    /// Combined layout reflecting the primary module and all linked modules.
    ref<const ProgramLayout> layout() const;

    /// Return vector of all current entry points in the module.
    std::vector<ref<SlangEntryPoint>> entry_points() const;

    /// Get an entry point, optionally applying type conformances to it.
    ref<SlangEntryPoint>
    entry_point(std::string_view name, std::span<const TypeConformance> type_conformances = {}) const;
    bool has_entry_point(std::string_view name) const;

    /// Get root decl ref for this module.
    /// Throws for composed modules (no single module to reflect).
    ref<const DeclReflection> module_decl() const;

    /// Internal slang module (null for composed modules).
    slang::IModule* slang_module() const { return m_data->slang_module; }

    /// Returns the component type for this module.
    /// For composed modules, returns the composite. For regular modules, returns the slang module.
    slang::IComponentType* slang_component_type() const;

    /// Text summary of the module.
    std::string to_string() const override;

    /// Unlinks the session reference for modules that are referred to by the session to avoid ref loops.
    /// The module is no longer returned by later loads, so callers always get a module that keeps the session alive.
    void break_strong_reference_to_session();


    void _register_entry_point(SlangEntryPoint* entry_point) const;
    void _unregister_entry_point(SlangEntryPoint* entry_point) const;
    ref<SlangModuleData> _data() { return m_data; }
    const SlangModuleData* _data() const { return m_data.get(); }

private:
    /// Create a new entry point with optional type conformances, using full build context.
    ref<SlangEntryPoint>
    create_entry_point(std::string_view name, std::span<const TypeConformance> type_conformances = {}) const;

    breakable_ref<SlangSession> m_session;
    SlangModuleDesc m_desc;
    ref<SlangModuleData> m_data;

    mutable ref<const ProgramLayout> m_cached_layout;
    mutable std::set<SlangEntryPoint*> m_registered_entry_points;
};

/// Kind of specialization argument (mirrors slang::SpecializationArg::Kind).
enum class SpecializationArgKind {
    unknown, ///< An invalid specialization argument.
    type,    ///< Specialize with a type.
    expr,    ///< Specialize with an expression (e.g., integer constant).
};

SGL_ENUM_INFO(
    SpecializationArgKind,
    {
        {SpecializationArgKind::unknown, "unknown"},
        {SpecializationArgKind::type, "type"},
        {SpecializationArgKind::expr, "expr"},
    }
);
SGL_ENUM_REGISTER(SpecializationArgKind);

/// \brief Specialization argument for generic entrypoints.
/// Mirrors slang::SpecializationArg but uses string values for Python compatibility.
struct SGL_API SpecializationArg {
    SpecializationArgKind kind{SpecializationArgKind::type};
    /// Type name (for SpecializationArgKind::type) or expression string (for SpecializationArgKind::expr).
    std::string value;

    SpecializationArg() = default;
    SpecializationArg(SpecializationArgKind kind, std::string_view value)
        : kind(kind)
        , value(value)
    {
    }

    /// Create a type specialization argument.
    static SpecializationArg from_type(std::string_view type_name)
    {
        return SpecializationArg(SpecializationArgKind::type, type_name);
    }

    /// Create an expression specialization argument.
    static SpecializationArg from_expr(std::string_view expr)
    {
        return SpecializationArg(SpecializationArgKind::expr, expr);
    }

    std::string to_string() const;
};

struct SlangEntryPointDesc {
    /// Name of the entry point as declared in its module.
    std::string name;
    /// Name to expose the entry point under, if renamed. Empty to keep the declared name.
    std::string new_name;
    std::vector<TypeConformance> type_conformances;
    /// Specialization arguments for generic entrypoints.
    std::vector<SpecializationArg> specialization_args;
    /// Module to use for type lookups (type conformances, specialization args).
    /// When entry point is from a composed module, this contains the composed module.
    ref<SlangModule> type_lookup_module;
};
struct SlangEntryPointData : SlangComponentData {
    SGL_OBJECT(SlangEntryPointData)
    using SlangComponentData::SlangComponentData;

    std::string name;
    /// Layout of the entry point, owned by component. Computed on first use because it is expensive
    /// for large modules and not needed to link a program.
    slang::EntryPointLayout* layout{nullptr};
};
class SGL_API SlangEntryPoint : public Object {
    SGL_OBJECT(SlangEntryPoint)
public:
    SlangEntryPoint(ref<SlangModule> module, const SlangEntryPointDesc& desc);
    ~SlangEntryPoint();

    /// Inits slang entry point and outputs the resulting SlangEntryPointData in current build info.
    void init(SlangSessionBuild& build) const;

    /// Finds this entry point in current build and updates internal m_data to point at it.
    void store_built_data(SlangSessionBuild& build);

    /// Repopulates a build structure with reference to internal m_data ptr.
    void populate_build_data(SlangSessionBuild& build);

    SlangModule* module() const { return m_module; }

    const std::string& name() const { return m_data->name; }
    const SlangEntryPointDesc& desc() const { return m_desc; }
    ShaderStage stage() const;
    ref<const EntryPointLayout> layout() const;

    ref<SlangEntryPoint> rename(const std::string& new_name);

    /// Returns a copy of the entry point with a new name.
    ref<SlangEntryPoint> with_name(const std::string& name) const;

    /// Returns a specialized version of a generic entry point.
    /// \param specialization_args The specialization arguments for generic parameters.
    ref<SlangEntryPoint> specialize(std::span<const SpecializationArg> specialization_args) const;

    const SlangEntryPointData* _data() const { return m_data.get(); }
    slang::IComponentType* slang_entry_point() const { return m_data->component.get(); }

    /// Slang layout of the entry point, computed on first use.
    slang::EntryPointLayout* slang_layout() const;

    virtual std::string to_string() const override;

private:
    /// Helper to create a build context for entry point operations.
    SlangSessionBuild create_build_context() const;

    ref<SlangModule> m_module;
    SlangEntryPointDesc m_desc;
    ref<SlangEntryPointData> m_data;
};

struct ShaderProgramDesc {
    std::vector<ref<SlangModule>> modules;
    std::vector<ref<SlangEntryPoint>> entry_points;
    std::optional<SlangLinkOptions> link_options;
    std::string label;
};
struct ShaderProgramData : SlangComponentData {
    SGL_OBJECT(ShaderProgramData)
    using SlangComponentData::SlangComponentData;
    Slang::ComPtr<rhi::IShaderProgram> rhi_shader_program;
};
class SGL_API ShaderProgram : public DeviceChild {
    SGL_OBJECT(ShaderProgram)
public:
    ShaderProgram(ref<Device> device, ref<SlangSession> session, const ShaderProgramDesc& desc);
    ~ShaderProgram();

    // Deleted because the hot reload mechanism in SlangSession assumes only objects created by it exist.
    SGL_NON_COPYABLE_AND_MOVABLE(ShaderProgram);

    virtual void _release_rhi_resources() override
    {
        if (m_data)
            m_data->rhi_shader_program.setNull();
    }

    /// Links program and outputs the resulting ShaderProgramData to current build info.
    void link(SlangSessionBuild& build) const;

    /// Finds this program in current build and updates internal m_data to point at it.
    void store_built_data(SlangSessionBuild& build);

    const ShaderProgramDesc& desc() const { return m_desc; }

    ref<const ProgramLayout> layout() const { return detail::from_slang(m_data, m_data->component->getLayout()); }

    ReflectionCursor reflection() const { return ReflectionCursor(this); }

    const ShaderProgramData* _data() const { return m_data.get(); }
    rhi::IShaderProgram* rhi_shader_program() const { return m_data->rhi_shader_program; }

    virtual std::string to_string() const override;

    void _register_pipeline(Pipeline* pipeline);
    void _unregister_pipeline(Pipeline* pipeline);

private:
    ref<SlangSession> m_session;
    ShaderProgramDesc m_desc;
    ref<ShaderProgramData> m_data;
    std::set<Pipeline*> m_registered_pipelines;
};

} // namespace sgl
