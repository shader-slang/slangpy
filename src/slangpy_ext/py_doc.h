/*
  This file contains docstrings for use in the Python bindings.
  Do not edit! They were automatically extracted by pybind11_mkdoc.
 */

#define MKD_EXPAND(x)                                      x
#define MKD_COUNT(_1, _2, _3, _4, _5, _6, _7, COUNT, ...)  COUNT
#define MKD_VA_SIZE(...)                                   MKD_EXPAND(MKD_COUNT(__VA_ARGS__, 7, 6, 5, 4, 3, 2, 1, 0))
#define MKD_CAT1(a, b)                                     a ## b
#define MKD_CAT2(a, b)                                     MKD_CAT1(a, b)
#define MKD_DOC1(n1)                                       mkd_doc_##n1
#define MKD_DOC2(n1, n2)                                   mkd_doc_##n1##_##n2
#define MKD_DOC3(n1, n2, n3)                               mkd_doc_##n1##_##n2##_##n3
#define MKD_DOC4(n1, n2, n3, n4)                           mkd_doc_##n1##_##n2##_##n3##_##n4
#define MKD_DOC5(n1, n2, n3, n4, n5)                       mkd_doc_##n1##_##n2##_##n3##_##n4##_##n5
#define MKD_DOC6(n1, n2, n3, n4, n5, n6)                   mkd_doc_##n1##_##n2##_##n3##_##n4##_##n5##_##n6
#define MKD_DOC7(n1, n2, n3, n4, n5, n6, n7)               mkd_doc_##n1##_##n2##_##n3##_##n4##_##n5##_##n6##_##n7
#define DOC(...)                                           MKD_EXPAND(MKD_EXPAND(MKD_CAT2(MKD_DOC, MKD_VA_SIZE(__VA_ARGS__)))(__VA_ARGS__))

#if defined(__GNUG__)
#pragma GCC diagnostic push
#pragma GCC diagnostic ignored "-Wunused-variable"
#endif


static const char *mkd_doc_ImGui_PushFont = R"doc()doc";

static const char *mkd_doc_SourceLocation =
R"doc(Source location information. This is similar to std::source_location
which unfortunately is still not well supported on all major C++
library implementations.)doc";

static const char *mkd_doc_SourceLocation_column = R"doc()doc";

static const char *mkd_doc_SourceLocation_current = R"doc()doc";

static const char *mkd_doc_SourceLocation_file_name = R"doc()doc";

static const char *mkd_doc_SourceLocation_function_name = R"doc()doc";

static const char *mkd_doc_SourceLocation_line = R"doc()doc";

static const char *mkd_doc_formatter = R"doc()doc";

static const char *mkd_doc_formatter_2 = R"doc()doc";

static const char *mkd_doc_formatter_format = R"doc()doc";

static const char *mkd_doc_formatter_format_2 = R"doc()doc";

static const char *mkd_doc_sgl_AccelerationStructure = R"doc()doc";

static const char *mkd_doc_sgl_AccelerationStructureBuildDesc = R"doc()doc";

static const char *mkd_doc_sgl_AccelerationStructureBuildDescConverter = R"doc()doc";

static const char *mkd_doc_sgl_AccelerationStructureBuildDescConverter_AccelerationStructureBuildDescConverter = R"doc()doc";

static const char *mkd_doc_sgl_AccelerationStructureBuildDescConverter_rhi_build_inputs = R"doc()doc";

static const char *mkd_doc_sgl_AccelerationStructureBuildDescConverter_rhi_desc = R"doc()doc";

static const char *mkd_doc_sgl_AccelerationStructureBuildDescConverter_rhi_opacity_micromap_descs = R"doc()doc";

static const char *mkd_doc_sgl_AccelerationStructureBuildDescConverter_rhi_opacity_micromap_usage_counts = R"doc()doc";

static const char *mkd_doc_sgl_AccelerationStructureBuildDesc_flags = R"doc()doc";

static const char *mkd_doc_sgl_AccelerationStructureBuildDesc_inputs = R"doc(List of build inputs. All inputs must be of the same type.)doc";

static const char *mkd_doc_sgl_AccelerationStructureBuildDesc_mode = R"doc()doc";

static const char *mkd_doc_sgl_AccelerationStructureBuildDesc_motion_options = R"doc()doc";

static const char *mkd_doc_sgl_AccelerationStructureBuildFlags = R"doc()doc";

static const char *mkd_doc_sgl_AccelerationStructureBuildFlags_allow_compaction = R"doc()doc";

static const char *mkd_doc_sgl_AccelerationStructureBuildFlags_allow_disable_opacity_micromaps = R"doc()doc";

static const char *mkd_doc_sgl_AccelerationStructureBuildFlags_allow_opacity_micromap_update = R"doc()doc";

static const char *mkd_doc_sgl_AccelerationStructureBuildFlags_allow_update = R"doc()doc";

static const char *mkd_doc_sgl_AccelerationStructureBuildFlags_info = R"doc()doc";

static const char *mkd_doc_sgl_AccelerationStructureBuildFlags_minimize_memory = R"doc()doc";

static const char *mkd_doc_sgl_AccelerationStructureBuildFlags_none = R"doc()doc";

static const char *mkd_doc_sgl_AccelerationStructureBuildFlags_prefer_fast_build = R"doc()doc";

static const char *mkd_doc_sgl_AccelerationStructureBuildFlags_prefer_fast_trace = R"doc()doc";

static const char *mkd_doc_sgl_AccelerationStructureBuildInputInstances = R"doc()doc";

static const char *mkd_doc_sgl_AccelerationStructureBuildInputInstances_instance_buffer = R"doc()doc";

static const char *mkd_doc_sgl_AccelerationStructureBuildInputInstances_instance_count = R"doc()doc";

static const char *mkd_doc_sgl_AccelerationStructureBuildInputInstances_instance_stride = R"doc()doc";

static const char *mkd_doc_sgl_AccelerationStructureBuildInputLinearSweptSpheres = R"doc()doc";

static const char *mkd_doc_sgl_AccelerationStructureBuildInputLinearSweptSpheres_end_caps_mode = R"doc()doc";

static const char *mkd_doc_sgl_AccelerationStructureBuildInputLinearSweptSpheres_flags = R"doc()doc";

static const char *mkd_doc_sgl_AccelerationStructureBuildInputLinearSweptSpheres_index_buffer = R"doc()doc";

static const char *mkd_doc_sgl_AccelerationStructureBuildInputLinearSweptSpheres_index_count = R"doc()doc";

static const char *mkd_doc_sgl_AccelerationStructureBuildInputLinearSweptSpheres_index_format = R"doc()doc";

static const char *mkd_doc_sgl_AccelerationStructureBuildInputLinearSweptSpheres_indexing_mode = R"doc()doc";

static const char *mkd_doc_sgl_AccelerationStructureBuildInputLinearSweptSpheres_primitive_count = R"doc()doc";

static const char *mkd_doc_sgl_AccelerationStructureBuildInputLinearSweptSpheres_vertex_count = R"doc()doc";

static const char *mkd_doc_sgl_AccelerationStructureBuildInputLinearSweptSpheres_vertex_position_buffers = R"doc()doc";

static const char *mkd_doc_sgl_AccelerationStructureBuildInputLinearSweptSpheres_vertex_position_format = R"doc()doc";

static const char *mkd_doc_sgl_AccelerationStructureBuildInputLinearSweptSpheres_vertex_position_stride = R"doc()doc";

static const char *mkd_doc_sgl_AccelerationStructureBuildInputLinearSweptSpheres_vertex_radius_buffers = R"doc()doc";

static const char *mkd_doc_sgl_AccelerationStructureBuildInputLinearSweptSpheres_vertex_radius_format = R"doc()doc";

static const char *mkd_doc_sgl_AccelerationStructureBuildInputLinearSweptSpheres_vertex_radius_stride = R"doc()doc";

static const char *mkd_doc_sgl_AccelerationStructureBuildInputMotionOptions = R"doc()doc";

static const char *mkd_doc_sgl_AccelerationStructureBuildInputMotionOptions_key_count = R"doc()doc";

static const char *mkd_doc_sgl_AccelerationStructureBuildInputMotionOptions_time_end = R"doc()doc";

static const char *mkd_doc_sgl_AccelerationStructureBuildInputMotionOptions_time_start = R"doc()doc";

static const char *mkd_doc_sgl_AccelerationStructureBuildInputProceduralPrimitives = R"doc()doc";

static const char *mkd_doc_sgl_AccelerationStructureBuildInputProceduralPrimitives_aabb_buffers = R"doc(List of AABB buffers, one for each motion step.)doc";

static const char *mkd_doc_sgl_AccelerationStructureBuildInputProceduralPrimitives_aabb_stride = R"doc()doc";

static const char *mkd_doc_sgl_AccelerationStructureBuildInputProceduralPrimitives_flags = R"doc()doc";

static const char *mkd_doc_sgl_AccelerationStructureBuildInputProceduralPrimitives_primitive_count = R"doc()doc";

static const char *mkd_doc_sgl_AccelerationStructureBuildInputSpheres = R"doc()doc";

static const char *mkd_doc_sgl_AccelerationStructureBuildInputSpheres_flags = R"doc()doc";

static const char *mkd_doc_sgl_AccelerationStructureBuildInputSpheres_index_buffer = R"doc()doc";

static const char *mkd_doc_sgl_AccelerationStructureBuildInputSpheres_index_count = R"doc()doc";

static const char *mkd_doc_sgl_AccelerationStructureBuildInputSpheres_index_format = R"doc()doc";

static const char *mkd_doc_sgl_AccelerationStructureBuildInputSpheres_vertex_count = R"doc()doc";

static const char *mkd_doc_sgl_AccelerationStructureBuildInputSpheres_vertex_position_buffers = R"doc()doc";

static const char *mkd_doc_sgl_AccelerationStructureBuildInputSpheres_vertex_position_format = R"doc()doc";

static const char *mkd_doc_sgl_AccelerationStructureBuildInputSpheres_vertex_position_stride = R"doc()doc";

static const char *mkd_doc_sgl_AccelerationStructureBuildInputSpheres_vertex_radius_buffers = R"doc()doc";

static const char *mkd_doc_sgl_AccelerationStructureBuildInputSpheres_vertex_radius_format = R"doc()doc";

static const char *mkd_doc_sgl_AccelerationStructureBuildInputSpheres_vertex_radius_stride = R"doc()doc";

static const char *mkd_doc_sgl_AccelerationStructureBuildInputTriangles = R"doc()doc";

static const char *mkd_doc_sgl_AccelerationStructureBuildInputTriangles_flags = R"doc()doc";

static const char *mkd_doc_sgl_AccelerationStructureBuildInputTriangles_index_buffer = R"doc()doc";

static const char *mkd_doc_sgl_AccelerationStructureBuildInputTriangles_index_count = R"doc()doc";

static const char *mkd_doc_sgl_AccelerationStructureBuildInputTriangles_index_format = R"doc()doc";

static const char *mkd_doc_sgl_AccelerationStructureBuildInputTriangles_opacity_micromap = R"doc(Optional opacity micromap attachment.)doc";

static const char *mkd_doc_sgl_AccelerationStructureBuildInputTriangles_pre_transform_buffer =
R"doc(Optional buffer containing 3x4 transform matrix applied to each
vertex.)doc";

static const char *mkd_doc_sgl_AccelerationStructureBuildInputTriangles_vertex_buffers = R"doc(List of vertex buffers, one for each motion step.)doc";

static const char *mkd_doc_sgl_AccelerationStructureBuildInputTriangles_vertex_count = R"doc()doc";

static const char *mkd_doc_sgl_AccelerationStructureBuildInputTriangles_vertex_format = R"doc()doc";

static const char *mkd_doc_sgl_AccelerationStructureBuildInputTriangles_vertex_stride = R"doc()doc";

static const char *mkd_doc_sgl_AccelerationStructureBuildMode = R"doc()doc";

static const char *mkd_doc_sgl_AccelerationStructureBuildMode_build = R"doc()doc";

static const char *mkd_doc_sgl_AccelerationStructureBuildMode_info = R"doc()doc";

static const char *mkd_doc_sgl_AccelerationStructureBuildMode_update = R"doc()doc";

static const char *mkd_doc_sgl_AccelerationStructureCopyMode = R"doc()doc";

static const char *mkd_doc_sgl_AccelerationStructureCopyMode_clone = R"doc()doc";

static const char *mkd_doc_sgl_AccelerationStructureCopyMode_compact = R"doc()doc";

static const char *mkd_doc_sgl_AccelerationStructureCopyMode_info = R"doc()doc";

static const char *mkd_doc_sgl_AccelerationStructureDesc = R"doc()doc";

static const char *mkd_doc_sgl_AccelerationStructureDesc_kind = R"doc()doc";

static const char *mkd_doc_sgl_AccelerationStructureDesc_label = R"doc()doc";

static const char *mkd_doc_sgl_AccelerationStructureDesc_size = R"doc()doc";

static const char *mkd_doc_sgl_AccelerationStructureGeometryFlags = R"doc()doc";

static const char *mkd_doc_sgl_AccelerationStructureGeometryFlags_info = R"doc()doc";

static const char *mkd_doc_sgl_AccelerationStructureGeometryFlags_no_duplicate_any_hit_invocation = R"doc()doc";

static const char *mkd_doc_sgl_AccelerationStructureGeometryFlags_none = R"doc()doc";

static const char *mkd_doc_sgl_AccelerationStructureGeometryFlags_opaque = R"doc()doc";

static const char *mkd_doc_sgl_AccelerationStructureInstanceDesc = R"doc()doc";

static const char *mkd_doc_sgl_AccelerationStructureInstanceDesc_acceleration_structure = R"doc()doc";

static const char *mkd_doc_sgl_AccelerationStructureInstanceDesc_flags = R"doc()doc";

static const char *mkd_doc_sgl_AccelerationStructureInstanceDesc_instance_contribution_to_hit_group_index = R"doc()doc";

static const char *mkd_doc_sgl_AccelerationStructureInstanceDesc_instance_id = R"doc()doc";

static const char *mkd_doc_sgl_AccelerationStructureInstanceDesc_instance_mask = R"doc()doc";

static const char *mkd_doc_sgl_AccelerationStructureInstanceDesc_transform = R"doc()doc";

static const char *mkd_doc_sgl_AccelerationStructureInstanceFlags = R"doc()doc";

static const char *mkd_doc_sgl_AccelerationStructureInstanceFlags_disable_opacity_micromaps = R"doc()doc";

static const char *mkd_doc_sgl_AccelerationStructureInstanceFlags_force_opacity_micromap_2_state = R"doc()doc";

static const char *mkd_doc_sgl_AccelerationStructureInstanceFlags_force_opaque = R"doc()doc";

static const char *mkd_doc_sgl_AccelerationStructureInstanceFlags_info = R"doc()doc";

static const char *mkd_doc_sgl_AccelerationStructureInstanceFlags_no_opaque = R"doc()doc";

static const char *mkd_doc_sgl_AccelerationStructureInstanceFlags_none = R"doc()doc";

static const char *mkd_doc_sgl_AccelerationStructureInstanceFlags_triangle_facing_cull_disable = R"doc()doc";

static const char *mkd_doc_sgl_AccelerationStructureInstanceFlags_triangle_front_counter_clockwise = R"doc()doc";

static const char *mkd_doc_sgl_AccelerationStructureInstanceList = R"doc()doc";

static const char *mkd_doc_sgl_AccelerationStructureInstanceList_AccelerationStructureInstanceList = R"doc()doc";

static const char *mkd_doc_sgl_AccelerationStructureInstanceList_buffer = R"doc()doc";

static const char *mkd_doc_sgl_AccelerationStructureInstanceList_build_input_instances = R"doc()doc";

static const char *mkd_doc_sgl_AccelerationStructureInstanceList_class_name = R"doc()doc";

static const char *mkd_doc_sgl_AccelerationStructureInstanceList_instance_stride = R"doc()doc";

static const char *mkd_doc_sgl_AccelerationStructureInstanceList_m_buffer = R"doc()doc";

static const char *mkd_doc_sgl_AccelerationStructureInstanceList_m_dirty = R"doc()doc";

static const char *mkd_doc_sgl_AccelerationStructureInstanceList_m_instance_stride = R"doc()doc";

static const char *mkd_doc_sgl_AccelerationStructureInstanceList_m_instance_type = R"doc()doc";

static const char *mkd_doc_sgl_AccelerationStructureInstanceList_m_instances = R"doc()doc";

static const char *mkd_doc_sgl_AccelerationStructureInstanceList_release_rhi_resources = R"doc()doc";

static const char *mkd_doc_sgl_AccelerationStructureInstanceList_resize = R"doc()doc";

static const char *mkd_doc_sgl_AccelerationStructureInstanceList_size = R"doc()doc";

static const char *mkd_doc_sgl_AccelerationStructureInstanceList_to_string = R"doc()doc";

static const char *mkd_doc_sgl_AccelerationStructureInstanceList_write = R"doc()doc";

static const char *mkd_doc_sgl_AccelerationStructureInstanceList_write_2 = R"doc()doc";

static const char *mkd_doc_sgl_AccelerationStructureKind = R"doc()doc";

static const char *mkd_doc_sgl_AccelerationStructureKind_bottom_level = R"doc()doc";

static const char *mkd_doc_sgl_AccelerationStructureKind_info = R"doc()doc";

static const char *mkd_doc_sgl_AccelerationStructureKind_top_level = R"doc()doc";

static const char *mkd_doc_sgl_AccelerationStructureKind_unknown = R"doc()doc";

static const char *mkd_doc_sgl_AccelerationStructureOpacityMicromapDesc = R"doc()doc";

static const char *mkd_doc_sgl_AccelerationStructureOpacityMicromapDesc_base_micromap_index = R"doc()doc";

static const char *mkd_doc_sgl_AccelerationStructureOpacityMicromapDesc_index_buffer = R"doc()doc";

static const char *mkd_doc_sgl_AccelerationStructureOpacityMicromapDesc_index_format = R"doc()doc";

static const char *mkd_doc_sgl_AccelerationStructureOpacityMicromapDesc_index_stride = R"doc()doc";

static const char *mkd_doc_sgl_AccelerationStructureOpacityMicromapDesc_indexing_mode = R"doc()doc";

static const char *mkd_doc_sgl_AccelerationStructureOpacityMicromapDesc_micromap = R"doc()doc";

static const char *mkd_doc_sgl_AccelerationStructureOpacityMicromapDesc_usage_counts = R"doc()doc";

static const char *mkd_doc_sgl_AccelerationStructureQueryDesc = R"doc()doc";

static const char *mkd_doc_sgl_AccelerationStructureQueryDesc_first_query_index = R"doc()doc";

static const char *mkd_doc_sgl_AccelerationStructureQueryDesc_query_pool = R"doc()doc";

static const char *mkd_doc_sgl_AccelerationStructureQueryDesc_query_type = R"doc()doc";

static const char *mkd_doc_sgl_AccelerationStructureSizes = R"doc()doc";

static const char *mkd_doc_sgl_AccelerationStructureSizes_acceleration_structure_size = R"doc()doc";

static const char *mkd_doc_sgl_AccelerationStructureSizes_scratch_size = R"doc()doc";

static const char *mkd_doc_sgl_AccelerationStructureSizes_update_scratch_size = R"doc()doc";

static const char *mkd_doc_sgl_AccelerationStructure_AccelerationStructure = R"doc()doc";

static const char *mkd_doc_sgl_AccelerationStructure_class_name = R"doc()doc";

static const char *mkd_doc_sgl_AccelerationStructure_copy_micromap_dependencies = R"doc()doc";

static const char *mkd_doc_sgl_AccelerationStructure_desc = R"doc()doc";

static const char *mkd_doc_sgl_AccelerationStructure_handle = R"doc()doc";

static const char *mkd_doc_sgl_AccelerationStructure_m_desc = R"doc()doc";

static const char *mkd_doc_sgl_AccelerationStructure_m_micromap_dependencies = R"doc()doc";

static const char *mkd_doc_sgl_AccelerationStructure_m_rhi_acceleration_structure = R"doc()doc";

static const char *mkd_doc_sgl_AccelerationStructure_release_rhi_resources = R"doc()doc";

static const char *mkd_doc_sgl_AccelerationStructure_rhi_acceleration_structure = R"doc()doc";

static const char *mkd_doc_sgl_AccelerationStructure_set_micromap_dependencies = R"doc()doc";

static const char *mkd_doc_sgl_AccelerationStructure_to_string = R"doc()doc";

static const char *mkd_doc_sgl_AccelerationStructure_write_to_cursor = R"doc(Bind a nullable acceleration structure value to a shader cursor.)doc";

static const char *mkd_doc_sgl_AdapterInfo = R"doc()doc";

static const char *mkd_doc_sgl_AdapterInfo_adapter_type = R"doc(Type of the adapter (e.g. discrete, integrated, software).)doc";

static const char *mkd_doc_sgl_AdapterInfo_device_id =
R"doc(Unique identifier for the physical device among devices from the
vendor (only available for D3D12 and Vulkan).)doc";

static const char *mkd_doc_sgl_AdapterInfo_device_type = R"doc(Device type of the adapter.)doc";

static const char *mkd_doc_sgl_AdapterInfo_luid = R"doc(Logically unique identifier of the adapter.)doc";

static const char *mkd_doc_sgl_AdapterInfo_name = R"doc(Descriptive name of the adapter.)doc";

static const char *mkd_doc_sgl_AdapterInfo_to_string = R"doc()doc";

static const char *mkd_doc_sgl_AdapterInfo_vendor_id =
R"doc(Unique identifier for the vendor (only available for D3D12 and
Vulkan).)doc";

static const char *mkd_doc_sgl_AdapterType = R"doc()doc";

static const char *mkd_doc_sgl_AdapterType_discrete = R"doc()doc";

static const char *mkd_doc_sgl_AdapterType_info = R"doc()doc";

static const char *mkd_doc_sgl_AdapterType_integrated = R"doc()doc";

static const char *mkd_doc_sgl_AdapterType_software = R"doc()doc";

static const char *mkd_doc_sgl_AdapterType_unknown = R"doc()doc";

static const char *mkd_doc_sgl_AnyCursorValue =
R"doc(Dummy type to represent traits of an arbitrary value type usable by
cursors)doc";

static const char *mkd_doc_sgl_App = R"doc()doc";

static const char *mkd_doc_sgl_AppDesc = R"doc()doc";

static const char *mkd_doc_sgl_AppDesc_device =
R"doc(Device to use for rendering. If not provided, a default device will be
created.)doc";

static const char *mkd_doc_sgl_AppWindow = R"doc()doc";

static const char *mkd_doc_sgl_AppWindowDesc = R"doc()doc";

static const char *mkd_doc_sgl_AppWindowDesc_app = R"doc()doc";

static const char *mkd_doc_sgl_AppWindowDesc_enable_vsync = R"doc(Enable/disable vertical synchronization.)doc";

static const char *mkd_doc_sgl_AppWindowDesc_height = R"doc(Height of the window in pixels.)doc";

static const char *mkd_doc_sgl_AppWindowDesc_mode = R"doc(Window mode.)doc";

static const char *mkd_doc_sgl_AppWindowDesc_resizable = R"doc(Whether the window is resizable.)doc";

static const char *mkd_doc_sgl_AppWindowDesc_surface_format = R"doc(Format of the swapchain images.)doc";

static const char *mkd_doc_sgl_AppWindowDesc_title = R"doc(Title of the window.)doc";

static const char *mkd_doc_sgl_AppWindowDesc_width = R"doc(Width of the window in pixels.)doc";

static const char *mkd_doc_sgl_AppWindow_AppWindow = R"doc()doc";

static const char *mkd_doc_sgl_AppWindow_RenderContext = R"doc()doc";

static const char *mkd_doc_sgl_AppWindow_RenderContext_command_encoder = R"doc()doc";

static const char *mkd_doc_sgl_AppWindow_RenderContext_surface_texture = R"doc()doc";

static const char *mkd_doc_sgl_AppWindow_app = R"doc()doc";

static const char *mkd_doc_sgl_AppWindow_class_name = R"doc()doc";

static const char *mkd_doc_sgl_AppWindow_device = R"doc()doc";

static const char *mkd_doc_sgl_AppWindow_handle_drop_files = R"doc()doc";

static const char *mkd_doc_sgl_AppWindow_handle_gamepad_event = R"doc()doc";

static const char *mkd_doc_sgl_AppWindow_handle_keyboard_event = R"doc()doc";

static const char *mkd_doc_sgl_AppWindow_handle_mouse_event = R"doc()doc";

static const char *mkd_doc_sgl_AppWindow_handle_resize = R"doc()doc";

static const char *mkd_doc_sgl_AppWindow_m_app = R"doc()doc";

static const char *mkd_doc_sgl_AppWindow_m_device = R"doc()doc";

static const char *mkd_doc_sgl_AppWindow_m_surface = R"doc()doc";

static const char *mkd_doc_sgl_AppWindow_m_surface_config = R"doc()doc";

static const char *mkd_doc_sgl_AppWindow_m_ui_context = R"doc()doc";

static const char *mkd_doc_sgl_AppWindow_m_window = R"doc()doc";

static const char *mkd_doc_sgl_AppWindow_on_drop_files = R"doc()doc";

static const char *mkd_doc_sgl_AppWindow_on_gamepad_event = R"doc()doc";

static const char *mkd_doc_sgl_AppWindow_on_keyboard_event = R"doc()doc";

static const char *mkd_doc_sgl_AppWindow_on_mouse_event = R"doc()doc";

static const char *mkd_doc_sgl_AppWindow_on_resize = R"doc()doc";

static const char *mkd_doc_sgl_AppWindow_render = R"doc()doc";

static const char *mkd_doc_sgl_AppWindow_render_ui = R"doc()doc";

static const char *mkd_doc_sgl_AppWindow_run_frame = R"doc()doc";

static const char *mkd_doc_sgl_AppWindow_screen = R"doc()doc";

static const char *mkd_doc_sgl_AppWindow_should_close = R"doc()doc";

static const char *mkd_doc_sgl_App_App = R"doc()doc";

static const char *mkd_doc_sgl_App_add_window = R"doc()doc";

static const char *mkd_doc_sgl_App_class_name = R"doc()doc";

static const char *mkd_doc_sgl_App_device = R"doc()doc";

static const char *mkd_doc_sgl_App_m_device = R"doc()doc";

static const char *mkd_doc_sgl_App_m_terminate = R"doc()doc";

static const char *mkd_doc_sgl_App_m_windows = R"doc()doc";

static const char *mkd_doc_sgl_App_remove_window = R"doc()doc";

static const char *mkd_doc_sgl_App_run = R"doc()doc";

static const char *mkd_doc_sgl_App_run_frame = R"doc()doc";

static const char *mkd_doc_sgl_App_terminate = R"doc()doc";

static const char *mkd_doc_sgl_AspectBlendDesc = R"doc()doc";

static const char *mkd_doc_sgl_AspectBlendDesc_dst_factor = R"doc()doc";

static const char *mkd_doc_sgl_AspectBlendDesc_op = R"doc()doc";

static const char *mkd_doc_sgl_AspectBlendDesc_src_factor = R"doc()doc";

static const char *mkd_doc_sgl_Attribute = R"doc()doc";

static const char *mkd_doc_sgl_Attribute_argument_count = R"doc()doc";

static const char *mkd_doc_sgl_Attribute_argument_type = R"doc()doc";

static const char *mkd_doc_sgl_Attribute_argument_value_float = R"doc()doc";

static const char *mkd_doc_sgl_Attribute_argument_value_int = R"doc()doc";

static const char *mkd_doc_sgl_Attribute_argument_value_string = R"doc()doc";

static const char *mkd_doc_sgl_Attribute_name = R"doc()doc";

static const char *mkd_doc_sgl_Attribute_to_string = R"doc()doc";

static const char *mkd_doc_sgl_BCCompressedImage =
R"doc(An owning BC-compressed 2D image, with one or more consecutive mip
levels.)doc";

static const char *mkd_doc_sgl_BCCompressedImage_BCCompressedImage =
R"doc(Validate and take ownership of compressed mip levels, starting at
level zero. Python mip inputs are copied. All levels must use the
supplied format.

)doc";

static const char *mkd_doc_sgl_BCCompressedImage_BCCompressedImage_2 =
R"doc(Load all mip levels from a BC-compressed 2D DDS file. Array, cube, and
volume textures are not supported.

)doc";

static const char *mkd_doc_sgl_BCCompressedImage_BCCompressedImage_3 =
R"doc(Read all mip levels from a BC-compressed 2D DDS stream. Array, cube,
and volume textures are not supported. The stream is not retained.

)doc";

static const char *mkd_doc_sgl_BCCompressedImage_decode =
R"doc(Decode a mip level to an independent Bitmap without changing its
transfer function. BC1/2/3/7 produce RGBA uint8; BC4/5 produce R/RG
uint8 or int8 for SNORM; BC6H produces RGB float16. The sRGB flag is
preserved. Throws for an invalid mip index.

)doc";

static const char *mkd_doc_sgl_BCCompressedImage_format = R"doc(BC format shared by all mip levels.)doc";

static const char *mkd_doc_sgl_BCCompressedImage_height = R"doc(Height of the largest mip level in pixels.)doc";

static const char *mkd_doc_sgl_BCCompressedImage_m_format = R"doc()doc";

static const char *mkd_doc_sgl_BCCompressedImage_m_mip_levels = R"doc()doc";

static const char *mkd_doc_sgl_BCCompressedImage_mip_count = R"doc(Number of mip levels.)doc";

static const char *mkd_doc_sgl_BCCompressedImage_mip_levels =
R"doc(Mip levels from largest to smallest. In Python, each mip keeps its
image alive.

)doc";

static const char *mkd_doc_sgl_BCCompressedImage_width = R"doc(Width of the largest mip level in pixels.)doc";

static const char *mkd_doc_sgl_BCCompressedImage_write_dds = R"doc(Write all mip levels to a DDS file.)doc";

static const char *mkd_doc_sgl_BCCompressedImage_write_dds_2 = R"doc(Write all mip levels to a DDS stream.)doc";

static const char *mkd_doc_sgl_BCCompressedMip =
R"doc(An owning compressed mip level with read-only pixel dimensions and
block data.)doc";

static const char *mkd_doc_sgl_BCCompressedMip_BCCompressedMip = R"doc()doc";

static const char *mkd_doc_sgl_BCCompressedMip_data =
R"doc(Read-only compressed block data. In Python, returns a uint8 NumPy view
that keeps the mip alive; bytes(data) makes a copy.

)doc";

static const char *mkd_doc_sgl_BCCompressedMip_height = R"doc(Height of this mip level in pixels.)doc";

static const char *mkd_doc_sgl_BCCompressedMip_m_data = R"doc()doc";

static const char *mkd_doc_sgl_BCCompressedMip_m_height = R"doc()doc";

static const char *mkd_doc_sgl_BCCompressedMip_m_width = R"doc()doc";

static const char *mkd_doc_sgl_BCCompressedMip_width = R"doc(Width of this mip level in pixels.)doc";

static const char *mkd_doc_sgl_BCEncodeOptions = R"doc(Options shared by the software and NVTT encoders.)doc";

static const char *mkd_doc_sgl_BCEncodeOptions_channel_weights = R"doc(Positive RGBA channel weights. Defaults to equal weights.)doc";

static const char *mkd_doc_sgl_BCEncodeOptions_generate_mipmaps = R"doc(Generate the full mip chain from the source image. Defaults to false.)doc";

static const char *mkd_doc_sgl_BCEncodeOptions_has_alpha =
R"doc(Hint that the image has alpha. Defaults to true; handling depends on
the format and backend.)doc";

static const char *mkd_doc_sgl_BCEncodeOptions_mip_filter =
R"doc(Mipmap reconstruction filter: BoxFilter, TentFilter, or
MitchellFilter. Defaults to BoxFilter.)doc";

static const char *mkd_doc_sgl_BCEncodeOptions_quality = R"doc(Encoding quality and effort. Defaults to normal.)doc";

static const char *mkd_doc_sgl_BCEncodeQuality = R"doc(BC compression quality and encoding effort.)doc";

static const char *mkd_doc_sgl_BCEncodeQuality_fastest = R"doc(Favor encoding speed over quality.)doc";

static const char *mkd_doc_sgl_BCEncodeQuality_highest = R"doc(Use the highest available encoding effort.)doc";

static const char *mkd_doc_sgl_BCEncodeQuality_info = R"doc()doc";

static const char *mkd_doc_sgl_BCEncodeQuality_normal = R"doc(Balance encoding speed and quality.)doc";

static const char *mkd_doc_sgl_BCEncodeQuality_production = R"doc(Spend more encoding effort for production-quality output.)doc";

static const char *mkd_doc_sgl_BCEncoder = R"doc(Reusable BC1-7 block compression encoder. Does not require a Device.)doc";

static const char *mkd_doc_sgl_BCEncoderBackend = R"doc(Encoding backend used by BCEncoder.)doc";

static const char *mkd_doc_sgl_BCEncoderBackend_automatic = R"doc(Prefer the NVTT GPU encoder, then NVTT CPU, then the software encoder.)doc";

static const char *mkd_doc_sgl_BCEncoderBackend_info = R"doc()doc";

static const char *mkd_doc_sgl_BCEncoderBackend_nvtt_cpu = R"doc(Require the optional NVTT encoder and run it on the CPU.)doc";

static const char *mkd_doc_sgl_BCEncoderBackend_nvtt_gpu = R"doc(Require the optional NVTT encoder and CUDA support.)doc";

static const char *mkd_doc_sgl_BCEncoderBackend_software = R"doc(Use the built-in rgbcx/bc7enc software encoder.)doc";

static const char *mkd_doc_sgl_BCEncoder_BCEncoder =
R"doc(Create an encoder using the requested backend. Throws if the requested
backend is unavailable.

)doc";

static const char *mkd_doc_sgl_BCEncoder_BCEncoder_2 = R"doc()doc";

static const char *mkd_doc_sgl_BCEncoder_backend = R"doc(The resolved backend used by this encoder.)doc";

static const char *mkd_doc_sgl_BCEncoder_can_encode = R"doc(True if the selected backend can encode the given format.)doc";

static const char *mkd_doc_sgl_BCEncoder_encode =
R"doc(Encode an image to a BC format. If options.generate_mipmaps is true
the full mip chain is generated from the source image.

)doc";

static const char *mkd_doc_sgl_BCEncoder_encode_2 =
R"doc(Encode a bitmap, converting its color transfer function to match
format. Integer components of all widths are normalized; floating-
point values are used directly. Luminance is expanded to RGB and
luminance/alpha to RGBA. R/RG and multi-channel bitmaps retain channel
order. Multi-channel bitmaps are raw data and must already use the
destination transfer function. The bitmap must be non-null and is
borrowed only for the duration of the call. Calls on a single encoder
are serialized. Do not modify inputs during encoding. Python calls
release the GIL during encoding.

)doc";

static const char *mkd_doc_sgl_BCEncoder_is_backend_available = R"doc(True if the given backend is available in this build.)doc";

static const char *mkd_doc_sgl_BCEncoder_m_backend = R"doc()doc";

static const char *mkd_doc_sgl_BCEncoder_m_impl = R"doc()doc";

static const char *mkd_doc_sgl_BCEncoder_m_mutex = R"doc()doc";

static const char *mkd_doc_sgl_BCEncoder_operator_assign = R"doc()doc";

static const char *mkd_doc_sgl_BCImage =
R"doc(Non-owning immutable view into CPU pixel data in R, RG, RGB, or RGBA
order. Missing color channels are zero and missing alpha is one.
Components are normalized integers or floating-point values. Color
values must already use the transfer function of the destination
format (sRGB for *_srgb, linear otherwise).)doc";

static const char *mkd_doc_sgl_BCImage_channel_count = R"doc(1-4.)doc";

static const char *mkd_doc_sgl_BCImage_component_type = R"doc()doc";

static const char *mkd_doc_sgl_BCImage_data = R"doc()doc";

static const char *mkd_doc_sgl_BCImage_height = R"doc()doc";

static const char *mkd_doc_sgl_BCImage_row_pitch = R"doc(Bytes per row (allows stride).)doc";

static const char *mkd_doc_sgl_BCImage_width = R"doc()doc";

static const char *mkd_doc_sgl_BCMutableImage = R"doc(Non-owning mutable view into CPU pixel data.)doc";

static const char *mkd_doc_sgl_BCMutableImage_channel_count = R"doc()doc";

static const char *mkd_doc_sgl_BCMutableImage_component_type = R"doc()doc";

static const char *mkd_doc_sgl_BCMutableImage_data = R"doc()doc";

static const char *mkd_doc_sgl_BCMutableImage_height = R"doc()doc";

static const char *mkd_doc_sgl_BCMutableImage_row_pitch = R"doc()doc";

static const char *mkd_doc_sgl_BCMutableImage_width = R"doc()doc";

static const char *mkd_doc_sgl_BaseReflectionIndexedList =
R"doc(Base class for read-only lazy evaluation list of search results. To
use it, the search function (e.g. children_of_kind) fills out the
indices of the children matching the search. The list can then be
accessed as usual, and only allocates/evaluates children as they're
requested.)doc";

static const char *mkd_doc_sgl_BaseReflectionIndexedList_BaseReflectionIndexedList = R"doc()doc";

static const char *mkd_doc_sgl_BaseReflectionIndexedList_BaseReflectionIndexedList_2 = R"doc()doc";

static const char *mkd_doc_sgl_BaseReflectionIndexedList_BaseReflectionIndexedList_3 = R"doc()doc";

static const char *mkd_doc_sgl_BaseReflectionIndexedList_m_indices = R"doc()doc";

static const char *mkd_doc_sgl_BaseReflectionIndexedList_operator_array = R"doc(Index operator)doc";

static const char *mkd_doc_sgl_BaseReflectionIndexedList_size = R"doc(Number of search results in list.)doc";

static const char *mkd_doc_sgl_BaseReflectionList =
R"doc(Base class for read-only lazy evaluation list. This only maintains a
reference to the parent, and allocates/returns children on demand.)doc";

static const char *mkd_doc_sgl_BaseReflectionList_BaseReflectionList = R"doc()doc";

static const char *mkd_doc_sgl_BaseReflectionList_BaseReflectionList_2 = R"doc()doc";

static const char *mkd_doc_sgl_BaseReflectionList_BaseReflectionList_3 = R"doc()doc";

static const char *mkd_doc_sgl_BaseReflectionList_Iterator = R"doc()doc";

static const char *mkd_doc_sgl_BaseReflectionList_Iterator_Iterator = R"doc()doc";

static const char *mkd_doc_sgl_BaseReflectionList_Iterator_m_index = R"doc()doc";

static const char *mkd_doc_sgl_BaseReflectionList_Iterator_m_list = R"doc()doc";

static const char *mkd_doc_sgl_BaseReflectionList_Iterator_operator_eq = R"doc()doc";

static const char *mkd_doc_sgl_BaseReflectionList_Iterator_operator_inc = R"doc()doc";

static const char *mkd_doc_sgl_BaseReflectionList_Iterator_operator_inc_2 = R"doc()doc";

static const char *mkd_doc_sgl_BaseReflectionList_Iterator_operator_mul = R"doc()doc";

static const char *mkd_doc_sgl_BaseReflectionList_Iterator_operator_ne = R"doc()doc";

static const char *mkd_doc_sgl_BaseReflectionList_begin = R"doc(Begin iterator)doc";

static const char *mkd_doc_sgl_BaseReflectionList_end = R"doc(End iterator)doc";

static const char *mkd_doc_sgl_BaseReflectionList_evaluate = R"doc(Evaluate and return a specific child in the parent object.)doc";

static const char *mkd_doc_sgl_BaseReflectionList_m_owner = R"doc()doc";

static const char *mkd_doc_sgl_BaseReflectionList_operator_array = R"doc(Index operator)doc";

static const char *mkd_doc_sgl_BaseReflectionList_size = R"doc(Number of entries in list.)doc";

static const char *mkd_doc_sgl_BaseReflectionObject = R"doc()doc";

static const char *mkd_doc_sgl_BaseReflectionObjectImpl = R"doc()doc";

static const char *mkd_doc_sgl_BaseReflectionObjectImpl_BaseReflectionObjectImpl = R"doc()doc";

static const char *mkd_doc_sgl_BaseReflectionObjectImpl_BaseReflectionObjectImpl_2 = R"doc()doc";

static const char *mkd_doc_sgl_BaseReflectionObjectImpl_hot_reload_invalidate = R"doc()doc";

static const char *mkd_doc_sgl_BaseReflectionObjectImpl_m_target = R"doc()doc";

static const char *mkd_doc_sgl_BaseReflectionObjectImpl_slang_target = R"doc()doc";

static const char *mkd_doc_sgl_BaseReflectionObject_BaseReflectionObject = R"doc()doc";

static const char *mkd_doc_sgl_BaseReflectionObject_class_name = R"doc()doc";

static const char *mkd_doc_sgl_BaseReflectionObject_hot_reload_invalidate = R"doc()doc";

static const char *mkd_doc_sgl_BaseReflectionObject_is_valid = R"doc()doc";

static const char *mkd_doc_sgl_BaseReflectionObject_m_owner = R"doc()doc";

static const char *mkd_doc_sgl_BaseReflectionObject_owner = R"doc()doc";

static const char *mkd_doc_sgl_BaseReflectionObject_slang_component_type = R"doc()doc";

static const char *mkd_doc_sgl_BaseReflectionObject_wrap_reflection = R"doc()doc";

static const char *mkd_doc_sgl_BindlessDesc = R"doc()doc";

static const char *mkd_doc_sgl_BindlessDesc_acceleration_structure_count = R"doc()doc";

static const char *mkd_doc_sgl_BindlessDesc_buffer_count = R"doc()doc";

static const char *mkd_doc_sgl_BindlessDesc_sampler_count = R"doc()doc";

static const char *mkd_doc_sgl_BindlessDesc_texture_count = R"doc()doc";

static const char *mkd_doc_sgl_Bitmap = R"doc()doc";

static const char *mkd_doc_sgl_Bitmap_Bitmap = R"doc()doc";

static const char *mkd_doc_sgl_Bitmap_Bitmap_2 = R"doc()doc";

static const char *mkd_doc_sgl_Bitmap_Bitmap_3 = R"doc()doc";

static const char *mkd_doc_sgl_Bitmap_Bitmap_4 = R"doc()doc";

static const char *mkd_doc_sgl_Bitmap_Bitmap_5 = R"doc(Copy constructor.)doc";

static const char *mkd_doc_sgl_Bitmap_Bitmap_6 = R"doc(Move constructor.)doc";

static const char *mkd_doc_sgl_Bitmap_FileFormat = R"doc()doc";

static const char *mkd_doc_sgl_Bitmap_FileFormat_auto = R"doc()doc";

static const char *mkd_doc_sgl_Bitmap_FileFormat_bmp = R"doc()doc";

static const char *mkd_doc_sgl_Bitmap_FileFormat_dds = R"doc()doc";

static const char *mkd_doc_sgl_Bitmap_FileFormat_exr = R"doc()doc";

static const char *mkd_doc_sgl_Bitmap_FileFormat_hdr = R"doc()doc";

static const char *mkd_doc_sgl_Bitmap_FileFormat_info = R"doc()doc";

static const char *mkd_doc_sgl_Bitmap_FileFormat_jpg = R"doc()doc";

static const char *mkd_doc_sgl_Bitmap_FileFormat_png = R"doc()doc";

static const char *mkd_doc_sgl_Bitmap_FileFormat_tga = R"doc()doc";

static const char *mkd_doc_sgl_Bitmap_FileFormat_unknown = R"doc()doc";

static const char *mkd_doc_sgl_Bitmap_Info = R"doc(Decoded image layout, obtained without loading pixels.)doc";

static const char *mkd_doc_sgl_Bitmap_Info_channel_count = R"doc(Number of channels per pixel.)doc";

static const char *mkd_doc_sgl_Bitmap_Info_component_type = R"doc(Decoded component type.)doc";

static const char *mkd_doc_sgl_Bitmap_Info_height = R"doc(Height in pixels.)doc";

static const char *mkd_doc_sgl_Bitmap_Info_pixel_format = R"doc(Decoded pixel format.)doc";

static const char *mkd_doc_sgl_Bitmap_Info_srgb_gamma =
R"doc(True if the decoded bitmap is sRGB encoded, matching
`Bitmap::srgb_gamma` after loading. PNG uses its sRGB or gAMA tags
when present (an unrecognized ICC profile is treated as linear).
Untagged 8-bit RGB/RGBA PNGs, RGB JPGs, and RGB/RGBA BMP and TGA
images are assumed to be sRGB. Grayscale and 16-bit untagged images,
HDR and EXR are linear. DDS reports whether the format is sRGB.)doc";

static const char *mkd_doc_sgl_Bitmap_Info_width = R"doc(Width in pixels.)doc";

static const char *mkd_doc_sgl_Bitmap_PixelFormat = R"doc()doc";

static const char *mkd_doc_sgl_Bitmap_PixelFormat_info = R"doc()doc";

static const char *mkd_doc_sgl_Bitmap_PixelFormat_multi_channel = R"doc(Arbitrary multi-channel.)doc";

static const char *mkd_doc_sgl_Bitmap_PixelFormat_r = R"doc(Red.)doc";

static const char *mkd_doc_sgl_Bitmap_PixelFormat_rg = R"doc(Red + green.)doc";

static const char *mkd_doc_sgl_Bitmap_PixelFormat_rgb = R"doc(RGB.)doc";

static const char *mkd_doc_sgl_Bitmap_PixelFormat_rgba = R"doc(RGB + alpha.)doc";

static const char *mkd_doc_sgl_Bitmap_PixelFormat_y = R"doc(Luminance only.)doc";

static const char *mkd_doc_sgl_Bitmap_PixelFormat_ya = R"doc(Luminance + alpha.)doc";

static const char *mkd_doc_sgl_Bitmap_ReadOptions = R"doc(Options for reading images.)doc";

static const char *mkd_doc_sgl_Bitmap_ReadOptions_expand_to_rgba =
R"doc(Decode Y, YA and RGB images directly to RGBA where the decoder
supports it: PNG (Y, YA, RGB), JPEG (Y, RGB) and OpenEXR (RGB channels
without layer prefix). Luminance is replicated to RGB and a missing
alpha channel is set to one (the maximum value for integer
components), as convert() does. Other images are read unchanged.)doc";

static const char *mkd_doc_sgl_Bitmap_allocate_data = R"doc()doc";

static const char *mkd_doc_sgl_Bitmap_buffer_size = R"doc(The total size of the bitmap in bytes.)doc";

static const char *mkd_doc_sgl_Bitmap_bytes_per_pixel = R"doc(The number of bytes per pixel.)doc";

static const char *mkd_doc_sgl_Bitmap_channel_count = R"doc(The number of channels in the bitmap.)doc";

static const char *mkd_doc_sgl_Bitmap_channel_names = R"doc(The names of the channels in the bitmap.)doc";

static const char *mkd_doc_sgl_Bitmap_check_required_format = R"doc()doc";

static const char *mkd_doc_sgl_Bitmap_class_name = R"doc()doc";

static const char *mkd_doc_sgl_Bitmap_clear = R"doc(Clears the bitmap to zeros.)doc";

static const char *mkd_doc_sgl_Bitmap_component_type = R"doc(The component type.)doc";

static const char *mkd_doc_sgl_Bitmap_convert = R"doc()doc";

static const char *mkd_doc_sgl_Bitmap_convert_2 = R"doc()doc";

static const char *mkd_doc_sgl_Bitmap_data = R"doc(The raw image data.)doc";

static const char *mkd_doc_sgl_Bitmap_data_2 = R"doc()doc";

static const char *mkd_doc_sgl_Bitmap_data_as = R"doc()doc";

static const char *mkd_doc_sgl_Bitmap_data_as_2 = R"doc()doc";

static const char *mkd_doc_sgl_Bitmap_detect_file_format = R"doc()doc";

static const char *mkd_doc_sgl_Bitmap_empty = R"doc(True if bitmap is empty.)doc";

static const char *mkd_doc_sgl_Bitmap_has_alpha = R"doc(Returns true if the bitmap has an alpha channel.)doc";

static const char *mkd_doc_sgl_Bitmap_height = R"doc(The height of the bitmap in pixels.)doc";

static const char *mkd_doc_sgl_Bitmap_m_component_type = R"doc()doc";

static const char *mkd_doc_sgl_Bitmap_m_data = R"doc()doc";

static const char *mkd_doc_sgl_Bitmap_m_height = R"doc()doc";

static const char *mkd_doc_sgl_Bitmap_m_owned_data = R"doc()doc";

static const char *mkd_doc_sgl_Bitmap_m_pixel_format = R"doc()doc";

static const char *mkd_doc_sgl_Bitmap_m_pixel_struct = R"doc()doc";

static const char *mkd_doc_sgl_Bitmap_m_srgb_gamma = R"doc()doc";

static const char *mkd_doc_sgl_Bitmap_m_width = R"doc()doc";

static const char *mkd_doc_sgl_Bitmap_operator_eq = R"doc(Equality operator.)doc";

static const char *mkd_doc_sgl_Bitmap_operator_ne = R"doc(Inequality operator.)doc";

static const char *mkd_doc_sgl_Bitmap_pixel_count = R"doc(The total number of pixels in the bitmap.)doc";

static const char *mkd_doc_sgl_Bitmap_pixel_format = R"doc(The pixel format.)doc";

static const char *mkd_doc_sgl_Bitmap_pixel_struct = R"doc(DataStruct describing the pixel layout.)doc";

static const char *mkd_doc_sgl_Bitmap_read = R"doc()doc";

static const char *mkd_doc_sgl_Bitmap_read_bmp = R"doc()doc";

static const char *mkd_doc_sgl_Bitmap_read_dds = R"doc()doc";

static const char *mkd_doc_sgl_Bitmap_read_exr = R"doc()doc";

static const char *mkd_doc_sgl_Bitmap_read_hdr = R"doc()doc";

static const char *mkd_doc_sgl_Bitmap_read_info =
R"doc(Read image layout without decoding pixels. Supports all bitmap formats
except DDS.

Args:
    path: Image file path.
    format: File format, or auto_ to detect it.

Returns:
    Decoded image layout.

)doc";

static const char *mkd_doc_sgl_Bitmap_read_info_2 =
R"doc(Read image layout without decoding pixels. Supports all bitmap formats
except DDS. Preserves the readable, seekable stream's position on
success and failure.

Args:
    stream: Image stream, positioned at the image start.
    format: File format, or auto_ to detect it.

Returns:
    Decoded image layout.

)doc";

static const char *mkd_doc_sgl_Bitmap_read_jpg = R"doc()doc";

static const char *mkd_doc_sgl_Bitmap_read_multiple =
R"doc(Load a list of bitmaps from multiple paths. Uses multi-threading to
load bitmaps in parallel.

)doc";

static const char *mkd_doc_sgl_Bitmap_read_png = R"doc()doc";

static const char *mkd_doc_sgl_Bitmap_read_stb = R"doc()doc";

static const char *mkd_doc_sgl_Bitmap_read_tga = R"doc()doc";

static const char *mkd_doc_sgl_Bitmap_rebuild_pixel_struct = R"doc()doc";

static const char *mkd_doc_sgl_Bitmap_resample =
R"doc(Resample into a pre-allocated target bitmap using a separable filter.

Source and target must have the same pixel format, component type and
channel count.

Only supports float16 and float32 component types.

Args:
    target: Pre-allocated target bitmap.
    filter: Reconstruction filter to use.
    bc: Horizontal and vertical boundary conditions for out-of-bounds
        lookups.
    clamp: Optional (min, max) range to clamp output values.

)doc";

static const char *mkd_doc_sgl_Bitmap_resample_2 =
R"doc(Resample to arbitrary resolution using a separable filter.

Only supports float16 and float32 component types.

Args:
    width: Target width.
    height: Target height.
    filter: Reconstruction filter to use.
    bc: Horizontal and vertical boundary conditions for out-of-bounds
        lookups.
    clamp: Optional (min, max) range to clamp output values.

Returns:
    Returns a new bitmap containing the resampled image.

)doc";

static const char *mkd_doc_sgl_Bitmap_set_srgb_gamma =
R"doc(Set the sRGB gamma flag. Note that this does not convert the pixel
values, it only sets the flag and adjusts the pixel struct.

)doc";

static const char *mkd_doc_sgl_Bitmap_split =
R"doc(Split bitmap into multiple bitmaps, each containing the channels with
the same prefix.

For example, if the bitmap has channels `albedo.R`, `albedo.G`,
`albedo.B`, `normal.R`, `normal.G`, `normal.B`, this function will
return two bitmaps, one containing the channels `albedo.R`,
`albedo.G`, `albedo.B` and the other containing the channels
`normal.R`, `normal.G`, `normal.B`.

Common pixel formats (e.g. `y`, `rgb`, `rgba`) are automatically
detected and used for the split bitmaps.

Any channels that do not have a prefix will be returned in the bitmap
with the empty prefix.

Returns:
    Returns a list of (prefix, bitmap) pairs.

)doc";

static const char *mkd_doc_sgl_Bitmap_srgb_gamma = R"doc(True if the bitmap is in sRGB gamma space.)doc";

static const char *mkd_doc_sgl_Bitmap_static_init = R"doc()doc";

static const char *mkd_doc_sgl_Bitmap_static_shutdown = R"doc()doc";

static const char *mkd_doc_sgl_Bitmap_supports_png_metadata = R"doc(Whether this build can read PNG transfer metadata through libpng.)doc";

static const char *mkd_doc_sgl_Bitmap_to_string = R"doc()doc";

static const char *mkd_doc_sgl_Bitmap_uint8_data = R"doc(The raw image data as uint8_t.)doc";

static const char *mkd_doc_sgl_Bitmap_uint8_data_2 = R"doc()doc";

static const char *mkd_doc_sgl_Bitmap_vflip = R"doc(Vertically flip the bitmap.)doc";

static const char *mkd_doc_sgl_Bitmap_width = R"doc(The width of the bitmap in pixels.)doc";

static const char *mkd_doc_sgl_Bitmap_write = R"doc()doc";

static const char *mkd_doc_sgl_Bitmap_write_2 = R"doc()doc";

static const char *mkd_doc_sgl_Bitmap_write_async = R"doc()doc";

static const char *mkd_doc_sgl_Bitmap_write_bmp = R"doc()doc";

static const char *mkd_doc_sgl_Bitmap_write_exr = R"doc()doc";

static const char *mkd_doc_sgl_Bitmap_write_hdr = R"doc()doc";

static const char *mkd_doc_sgl_Bitmap_write_jpg = R"doc()doc";

static const char *mkd_doc_sgl_Bitmap_write_png = R"doc()doc";

static const char *mkd_doc_sgl_Bitmap_write_tga = R"doc()doc";

static const char *mkd_doc_sgl_BlendFactor = R"doc()doc";

static const char *mkd_doc_sgl_BlendFactor_blend_color = R"doc()doc";

static const char *mkd_doc_sgl_BlendFactor_dest_alpha = R"doc()doc";

static const char *mkd_doc_sgl_BlendFactor_dest_color = R"doc()doc";

static const char *mkd_doc_sgl_BlendFactor_info = R"doc()doc";

static const char *mkd_doc_sgl_BlendFactor_inv_blend_color = R"doc()doc";

static const char *mkd_doc_sgl_BlendFactor_inv_dest_alpha = R"doc()doc";

static const char *mkd_doc_sgl_BlendFactor_inv_dest_color = R"doc()doc";

static const char *mkd_doc_sgl_BlendFactor_inv_secondary_src_alpha = R"doc()doc";

static const char *mkd_doc_sgl_BlendFactor_inv_secondary_src_color = R"doc()doc";

static const char *mkd_doc_sgl_BlendFactor_inv_src_alpha = R"doc()doc";

static const char *mkd_doc_sgl_BlendFactor_inv_src_color = R"doc()doc";

static const char *mkd_doc_sgl_BlendFactor_one = R"doc()doc";

static const char *mkd_doc_sgl_BlendFactor_secondary_src_alpha = R"doc()doc";

static const char *mkd_doc_sgl_BlendFactor_secondary_src_color = R"doc()doc";

static const char *mkd_doc_sgl_BlendFactor_src_alpha = R"doc()doc";

static const char *mkd_doc_sgl_BlendFactor_src_alpha_saturate = R"doc()doc";

static const char *mkd_doc_sgl_BlendFactor_src_color = R"doc()doc";

static const char *mkd_doc_sgl_BlendFactor_zero = R"doc()doc";

static const char *mkd_doc_sgl_BlendOp = R"doc()doc";

static const char *mkd_doc_sgl_BlendOp_add = R"doc()doc";

static const char *mkd_doc_sgl_BlendOp_info = R"doc()doc";

static const char *mkd_doc_sgl_BlendOp_max = R"doc()doc";

static const char *mkd_doc_sgl_BlendOp_min = R"doc()doc";

static const char *mkd_doc_sgl_BlendOp_reverse_subtract = R"doc()doc";

static const char *mkd_doc_sgl_BlendOp_subtract = R"doc()doc";

static const char *mkd_doc_sgl_Blitter =
R"doc(Utility class for blitting textures and generating mipmaps.

Because compute shaders have limited support for UAV texture formats,
this class uses a graphics pipeline to blit a texture to a render
target.)doc";

static const char *mkd_doc_sgl_Blitter_Blitter = R"doc()doc";

static const char *mkd_doc_sgl_Blitter_ProgramKey = R"doc()doc";

static const char *mkd_doc_sgl_Blitter_ProgramKey_dst_channel_count = R"doc()doc";

static const char *mkd_doc_sgl_Blitter_ProgramKey_dst_format = R"doc()doc";

static const char *mkd_doc_sgl_Blitter_ProgramKey_dst_kind = R"doc()doc";

static const char *mkd_doc_sgl_Blitter_ProgramKey_hash = R"doc()doc";

static const char *mkd_doc_sgl_Blitter_ProgramKey_operator_le = R"doc()doc";

static const char *mkd_doc_sgl_Blitter_ProgramKey_src_channel_count = R"doc()doc";

static const char *mkd_doc_sgl_Blitter_ProgramKey_src_kind = R"doc()doc";

static const char *mkd_doc_sgl_Blitter_ProgramKey_src_layout = R"doc()doc";

static const char *mkd_doc_sgl_Blitter_TextureDataKind = R"doc()doc";

static const char *mkd_doc_sgl_Blitter_TextureDataKind_float = R"doc()doc";

static const char *mkd_doc_sgl_Blitter_TextureDataKind_int = R"doc()doc";

static const char *mkd_doc_sgl_Blitter_TextureLayout = R"doc()doc";

static const char *mkd_doc_sgl_Blitter_TextureLayout_texture_2d = R"doc()doc";

static const char *mkd_doc_sgl_Blitter_TextureLayout_texture_2d_array = R"doc()doc";

static const char *mkd_doc_sgl_Blitter_blit =
R"doc(Blit a texture (SRV) to another texture (RTV).

Blits the full extent of the source texture to the destination
texture.

Args:
    command_encoder: Command encoder.
    dst: View of the destination texture.
    src: View of the source texture.
    filter: Filtering mode to use.

)doc";

static const char *mkd_doc_sgl_Blitter_blit_2 = R"doc()doc";

static const char *mkd_doc_sgl_Blitter_class_name = R"doc()doc";

static const char *mkd_doc_sgl_Blitter_generate_defines = R"doc()doc";

static const char *mkd_doc_sgl_Blitter_generate_mips =
R"doc(Generate mipmaps for a texture.

Repetatively blits the texture to a smaller mip level until the
smallest mip level is reached. The texture needs to have mip levels
pre-allocated and have usage flags for SRV and RTV. Supports both 2D
and 2D array textures.

Args:
    command_encoder: Command encoder.
    texture: Texture to generate mipmaps for.
    layer: Array layer to generate mipmaps for.

)doc";

static const char *mkd_doc_sgl_Blitter_get_compute_pipeline = R"doc()doc";

static const char *mkd_doc_sgl_Blitter_get_compute_program = R"doc()doc";

static const char *mkd_doc_sgl_Blitter_get_render_pipeline = R"doc()doc";

static const char *mkd_doc_sgl_Blitter_get_render_program = R"doc()doc";

static const char *mkd_doc_sgl_Blitter_m_compute_pipeline_cache = R"doc()doc";

static const char *mkd_doc_sgl_Blitter_m_compute_program_cache = R"doc()doc";

static const char *mkd_doc_sgl_Blitter_m_device = R"doc()doc";

static const char *mkd_doc_sgl_Blitter_m_linear_sampler = R"doc()doc";

static const char *mkd_doc_sgl_Blitter_m_point_sampler = R"doc()doc";

static const char *mkd_doc_sgl_Blitter_m_render_pipeline_cache = R"doc()doc";

static const char *mkd_doc_sgl_Blitter_m_render_program_cache = R"doc()doc";

static const char *mkd_doc_sgl_BlockAllocator =
R"doc(Block allocator for fixed-size objects. Allocates fixed-size blocks of
sizeof(T) out of larger pages. Thread-safe for concurrent allocations
and deallocations using a mutex.

This allocator never frees pages, which means it can only grow in size
and never shrink.)doc";

static const char *mkd_doc_sgl_BlockAllocator_BlockAllocator =
R"doc(Constructor.

Args:
    blocks_per_page: Number of blocks to allocate per page (default:
                     256).

)doc";

static const char *mkd_doc_sgl_BlockAllocator_BlockAllocator_2 = R"doc()doc";

static const char *mkd_doc_sgl_BlockAllocator_BlockAllocator_3 = R"doc()doc";

static const char *mkd_doc_sgl_BlockAllocator_FreeBlock = R"doc(Free block - stores next pointer when block is unused.)doc";

static const char *mkd_doc_sgl_BlockAllocator_FreeBlock_next = R"doc()doc";

static const char *mkd_doc_sgl_BlockAllocator_Page =
R"doc(A page contains multiple blocks and a link to the next page.
Note: blocks[1] is a flexible array member pattern - actual size is
      m_blocks_per_page.)doc";

static const char *mkd_doc_sgl_BlockAllocator_Page_blocks = R"doc()doc";

static const char *mkd_doc_sgl_BlockAllocator_Page_next = R"doc()doc";

static const char *mkd_doc_sgl_BlockAllocator_allocate =
R"doc(Allocate a block (thread safe).

Returns:
    Pointer to allocated block, or nullptr if allocation fails.

)doc";

static const char *mkd_doc_sgl_BlockAllocator_allocate_from_new_page_locked =
R"doc(Allocate a new page and return a block from it. Called while m_mutex
is already held.

)doc";

static const char *mkd_doc_sgl_BlockAllocator_free =
R"doc(Free a block (thread safe).

Args:
    ptr: Pointer to block to free.

)doc";

static const char *mkd_doc_sgl_BlockAllocator_m_blocks_per_page = R"doc()doc";

static const char *mkd_doc_sgl_BlockAllocator_m_free_list = R"doc()doc";

static const char *mkd_doc_sgl_BlockAllocator_m_mutex = R"doc()doc";

static const char *mkd_doc_sgl_BlockAllocator_m_num_pages = R"doc()doc";

static const char *mkd_doc_sgl_BlockAllocator_m_page_list_head = R"doc()doc";

static const char *mkd_doc_sgl_BlockAllocator_num_pages = R"doc(Get the number of allocated pages.)doc";

static const char *mkd_doc_sgl_BlockAllocator_operator_assign = R"doc()doc";

static const char *mkd_doc_sgl_BlockAllocator_operator_assign_2 = R"doc()doc";

static const char *mkd_doc_sgl_BlockAllocator_owns =
R"doc(Check if a pointer is owned by this allocator (thread safe).

Args:
    ptr: Pointer to check.

Returns:
    true if the pointer is within any page managed by this allocator.

)doc";

static const char *mkd_doc_sgl_BlockAllocator_reset =
R"doc(Reset the allocator, rebuilding the free list from all pages (NOT
thread safe).

)doc";

static const char *mkd_doc_sgl_BoxFilter = R"doc()doc";

static const char *mkd_doc_sgl_BoxFilter_BoxFilter = R"doc()doc";

static const char *mkd_doc_sgl_BoxFilter_eval = R"doc()doc";

static const char *mkd_doc_sgl_BoxFilter_radius = R"doc()doc";

static const char *mkd_doc_sgl_Buffer = R"doc()doc";

static const char *mkd_doc_sgl_BufferCursor =
R"doc(Represents a list of elements in a block of memory, and provides
simple interface to get a BufferElementCursor for each one. As this
can be the owner of its data, it is a ref counted object that elements
refer to.)doc";

static const char *mkd_doc_sgl_BufferCursor_BufferCursor = R"doc()doc";

static const char *mkd_doc_sgl_BufferCursor_BufferCursor_2 =
R"doc(Create with none-owning view of specific block of memory. Number of
elements is inferred from the size of the block and the type layout.

)doc";

static const char *mkd_doc_sgl_BufferCursor_BufferCursor_3 =
R"doc(Create buffer + allocate space internally for a given number of
elements.

)doc";

static const char *mkd_doc_sgl_BufferCursor_BufferCursor_4 =
R"doc(Create as a view onto a buffer resource. Disable load_before_write to
prevent automatic loading of current buffer state before writing data
to it.

)doc";

static const char *mkd_doc_sgl_BufferCursor_BufferCursor_5 =
R"doc(Create as a view onto a section of a buffer resource. Disable
load_before_write to prevent automatic loading of current buffer state
before writing data to it.

)doc";

static const char *mkd_doc_sgl_BufferCursor_apply = R"doc(In case of GPU only buffers, pushes all data to the GPU.)doc";

static const char *mkd_doc_sgl_BufferCursor_element_count = R"doc(Number of elements in the buffer.)doc";

static const char *mkd_doc_sgl_BufferCursor_element_size = R"doc(Size of element.)doc";

static const char *mkd_doc_sgl_BufferCursor_element_stride = R"doc(Stride of elements.)doc";

static const char *mkd_doc_sgl_BufferCursor_element_type = R"doc(Get type of an element of the cursor.)doc";

static const char *mkd_doc_sgl_BufferCursor_element_type_layout = R"doc(Get type layout of an element of the cursor.)doc";

static const char *mkd_doc_sgl_BufferCursor_find_element = R"doc(Get element at a given index.)doc";

static const char *mkd_doc_sgl_BufferCursor_get_device_type = R"doc(Get device type that determines the data layout rules.)doc";

static const char *mkd_doc_sgl_BufferCursor_is_loaded = R"doc(Check if internal buffer exists.)doc";

static const char *mkd_doc_sgl_BufferCursor_load = R"doc(In case of GPU only buffers, loads all data from GPU.)doc";

static const char *mkd_doc_sgl_BufferCursor_m_buffer = R"doc()doc";

static const char *mkd_doc_sgl_BufferCursor_m_device_type = R"doc()doc";

static const char *mkd_doc_sgl_BufferCursor_m_element_type_layout = R"doc()doc";

static const char *mkd_doc_sgl_BufferCursor_m_load_before_write = R"doc()doc";

static const char *mkd_doc_sgl_BufferCursor_m_offset = R"doc()doc";

static const char *mkd_doc_sgl_BufferCursor_m_owner = R"doc()doc";

static const char *mkd_doc_sgl_BufferCursor_m_resource = R"doc()doc";

static const char *mkd_doc_sgl_BufferCursor_m_size = R"doc()doc";

static const char *mkd_doc_sgl_BufferCursor_operator_array = R"doc(Index operator to get element at a given index.)doc";

static const char *mkd_doc_sgl_BufferCursor_read_data = R"doc(Reads data from buffer (note: reads only from host memory).)doc";

static const char *mkd_doc_sgl_BufferCursor_resource = R"doc(Get the resource this cursor represents (if any).)doc";

static const char *mkd_doc_sgl_BufferCursor_size = R"doc(Size of whole buffer.)doc";

static const char *mkd_doc_sgl_BufferCursor_write_data = R"doc(Write data to buffer (note: writes only to host memory).)doc";

static const char *mkd_doc_sgl_BufferDesc = R"doc()doc";

static const char *mkd_doc_sgl_BufferDesc_data = R"doc(Initial data to upload to the buffer.)doc";

static const char *mkd_doc_sgl_BufferDesc_data_size = R"doc(Size of the initial data in bytes.)doc";

static const char *mkd_doc_sgl_BufferDesc_default_state = R"doc(Initial resource state.)doc";

static const char *mkd_doc_sgl_BufferDesc_element_count =
R"doc(Buffer size in number of struct elements. Can be used instead of
``size.``)doc";

static const char *mkd_doc_sgl_BufferDesc_format = R"doc(Buffer format. Used when creating typed buffer views.)doc";

static const char *mkd_doc_sgl_BufferDesc_label = R"doc(Debug label.)doc";

static const char *mkd_doc_sgl_BufferDesc_memory_type = R"doc(Memory type.)doc";

static const char *mkd_doc_sgl_BufferDesc_resource_type_layout =
R"doc(Resource type layout of the buffer. Can be used instead of
``struct_size`` to specify the size of the struct.)doc";

static const char *mkd_doc_sgl_BufferDesc_size = R"doc(Buffer size in bytes.)doc";

static const char *mkd_doc_sgl_BufferDesc_struct_size = R"doc(Struct size in bytes.)doc";

static const char *mkd_doc_sgl_BufferDesc_usage = R"doc(Resource usage flags.)doc";

static const char *mkd_doc_sgl_BufferElementCursor =
R"doc(Represents a single element of a given type in a block of memory, and
provides read/write tools to access its members via reflection.)doc";

static const char *mkd_doc_sgl_BufferElementCursor_BufferElementCursor = R"doc()doc";

static const char *mkd_doc_sgl_BufferElementCursor_BufferElementCursor_2 = R"doc(Create with none-owning view of specific block of memory)doc";

static const char *mkd_doc_sgl_BufferElementCursor_as = R"doc()doc";

static const char *mkd_doc_sgl_BufferElementCursor_find_element = R"doc()doc";

static const char *mkd_doc_sgl_BufferElementCursor_find_field = R"doc()doc";

static const char *mkd_doc_sgl_BufferElementCursor_get = R"doc()doc";

static const char *mkd_doc_sgl_BufferElementCursor_get_data = R"doc()doc";

static const char *mkd_doc_sgl_BufferElementCursor_get_device_type = R"doc()doc";

static const char *mkd_doc_sgl_BufferElementCursor_get_offset = R"doc()doc";

static const char *mkd_doc_sgl_BufferElementCursor_has_element = R"doc()doc";

static const char *mkd_doc_sgl_BufferElementCursor_has_field = R"doc()doc";

static const char *mkd_doc_sgl_BufferElementCursor_increment_offset = R"doc()doc";

static const char *mkd_doc_sgl_BufferElementCursor_is_valid = R"doc()doc";

static const char *mkd_doc_sgl_BufferElementCursor_m_buffer = R"doc()doc";

static const char *mkd_doc_sgl_BufferElementCursor_m_offset = R"doc()doc";

static const char *mkd_doc_sgl_BufferElementCursor_m_type_layout = R"doc()doc";

static const char *mkd_doc_sgl_BufferElementCursor_offset = R"doc()doc";

static const char *mkd_doc_sgl_BufferElementCursor_operator_array = R"doc()doc";

static const char *mkd_doc_sgl_BufferElementCursor_operator_array_2 = R"doc()doc";

static const char *mkd_doc_sgl_BufferElementCursor_operator_assign = R"doc()doc";

static const char *mkd_doc_sgl_BufferElementCursor_read_data = R"doc()doc";

static const char *mkd_doc_sgl_BufferElementCursor_reinterpret = R"doc(Reinterpret the current cursor using a different type layout.)doc";

static const char *mkd_doc_sgl_BufferElementCursor_set = R"doc()doc";

static const char *mkd_doc_sgl_BufferElementCursor_set_2 = R"doc()doc";

static const char *mkd_doc_sgl_BufferElementCursor_set_3 = R"doc()doc";

static const char *mkd_doc_sgl_BufferElementCursor_set_data = R"doc()doc";

static const char *mkd_doc_sgl_BufferElementCursor_set_data_2 = R"doc(CursorWriteWrappers, CursorReadWrappers)doc";

static const char *mkd_doc_sgl_BufferElementCursor_set_offset = R"doc()doc";

static const char *mkd_doc_sgl_BufferElementCursor_set_pointer = R"doc()doc";

static const char *mkd_doc_sgl_BufferElementCursor_slang_type_layout = R"doc()doc";

static const char *mkd_doc_sgl_BufferElementCursor_to_string = R"doc()doc";

static const char *mkd_doc_sgl_BufferElementCursor_type = R"doc()doc";

static const char *mkd_doc_sgl_BufferElementCursor_type_layout = R"doc()doc";

static const char *mkd_doc_sgl_BufferElementCursor_write_data = R"doc()doc";

static const char *mkd_doc_sgl_BufferOffsetPair = R"doc()doc";

static const char *mkd_doc_sgl_BufferOffsetPair_BufferOffsetPair = R"doc()doc";

static const char *mkd_doc_sgl_BufferOffsetPair_BufferOffsetPair_2 = R"doc()doc";

static const char *mkd_doc_sgl_BufferOffsetPair_BufferOffsetPair_3 = R"doc()doc";

static const char *mkd_doc_sgl_BufferOffsetPair_buffer = R"doc()doc";

static const char *mkd_doc_sgl_BufferOffsetPair_offset = R"doc()doc";

static const char *mkd_doc_sgl_BufferRange = R"doc()doc";

static const char *mkd_doc_sgl_BufferRange_offset = R"doc()doc";

static const char *mkd_doc_sgl_BufferRange_operator_le = R"doc()doc";

static const char *mkd_doc_sgl_BufferRange_size = R"doc()doc";

static const char *mkd_doc_sgl_BufferRange_to_string = R"doc()doc";

static const char *mkd_doc_sgl_BufferUsage = R"doc()doc";

static const char *mkd_doc_sgl_BufferUsage_acceleration_structure = R"doc()doc";

static const char *mkd_doc_sgl_BufferUsage_acceleration_structure_build_input = R"doc()doc";

static const char *mkd_doc_sgl_BufferUsage_constant_buffer = R"doc()doc";

static const char *mkd_doc_sgl_BufferUsage_copy_destination = R"doc()doc";

static const char *mkd_doc_sgl_BufferUsage_copy_source = R"doc()doc";

static const char *mkd_doc_sgl_BufferUsage_index_buffer = R"doc()doc";

static const char *mkd_doc_sgl_BufferUsage_indirect_argument = R"doc()doc";

static const char *mkd_doc_sgl_BufferUsage_info = R"doc()doc";

static const char *mkd_doc_sgl_BufferUsage_micromap_build_input = R"doc()doc";

static const char *mkd_doc_sgl_BufferUsage_micromap_storage = R"doc()doc";

static const char *mkd_doc_sgl_BufferUsage_none = R"doc()doc";

static const char *mkd_doc_sgl_BufferUsage_shader_resource = R"doc()doc";

static const char *mkd_doc_sgl_BufferUsage_shader_table = R"doc()doc";

static const char *mkd_doc_sgl_BufferUsage_shared = R"doc()doc";

static const char *mkd_doc_sgl_BufferUsage_unordered_access = R"doc()doc";

static const char *mkd_doc_sgl_BufferUsage_vertex_buffer = R"doc()doc";

static const char *mkd_doc_sgl_BufferView = R"doc()doc";

static const char *mkd_doc_sgl_BufferViewDesc = R"doc()doc";

static const char *mkd_doc_sgl_BufferViewDesc_format = R"doc()doc";

static const char *mkd_doc_sgl_BufferViewDesc_label = R"doc()doc";

static const char *mkd_doc_sgl_BufferViewDesc_range = R"doc()doc";

static const char *mkd_doc_sgl_BufferView_BufferView = R"doc()doc";

static const char *mkd_doc_sgl_BufferView_buffer = R"doc()doc";

static const char *mkd_doc_sgl_BufferView_class_name = R"doc()doc";

static const char *mkd_doc_sgl_BufferView_desc = R"doc()doc";

static const char *mkd_doc_sgl_BufferView_format = R"doc()doc";

static const char *mkd_doc_sgl_BufferView_label = R"doc()doc";

static const char *mkd_doc_sgl_BufferView_m_buffer = R"doc()doc";

static const char *mkd_doc_sgl_BufferView_m_desc = R"doc()doc";

static const char *mkd_doc_sgl_BufferView_native_handle = R"doc(Get the native buffer view handle.)doc";

static const char *mkd_doc_sgl_BufferView_range = R"doc()doc";

static const char *mkd_doc_sgl_BufferView_release_rhi_resources = R"doc()doc";

static const char *mkd_doc_sgl_BufferView_to_string = R"doc()doc";

static const char *mkd_doc_sgl_BufferView_write_to_cursor = R"doc(Bind a nullable buffer view value to a shader cursor.)doc";

static const char *mkd_doc_sgl_Buffer_Buffer = R"doc()doc";

static const char *mkd_doc_sgl_Buffer_Buffer_2 = R"doc()doc";

static const char *mkd_doc_sgl_Buffer_class_name = R"doc()doc";

static const char *mkd_doc_sgl_Buffer_create_view = R"doc()doc";

static const char *mkd_doc_sgl_Buffer_cuda_memory =
R"doc(Returns a pointer to the CUDA memory. This is only supported if the
buffer was created with ResourceUsage::shared and the device has CUDA
interop enabled.

)doc";

static const char *mkd_doc_sgl_Buffer_desc = R"doc()doc";

static const char *mkd_doc_sgl_Buffer_descriptor_handle_ro = R"doc(Get bindless descriptor handle for read access.)doc";

static const char *mkd_doc_sgl_Buffer_descriptor_handle_rw = R"doc(Get bindless descriptor handle for read-write access.)doc";

static const char *mkd_doc_sgl_Buffer_device_address = R"doc()doc";

static const char *mkd_doc_sgl_Buffer_format = R"doc()doc";

static const char *mkd_doc_sgl_Buffer_get_data =
R"doc(Get buffer data to host memory.

Args:
    data: Data buffer to read to.
    size: Size of the data in bytes.
    offset: Offset in the buffer to read from.

Note:
    If the buffer is in device local memory, this will wait until the
    data is copied back to host memory.

)doc";

static const char *mkd_doc_sgl_Buffer_get_element = R"doc()doc";

static const char *mkd_doc_sgl_Buffer_get_elements = R"doc()doc";

static const char *mkd_doc_sgl_Buffer_is_mapped = R"doc(Returns true if buffer is currently mapped.)doc";

static const char *mkd_doc_sgl_Buffer_m_cached_device_address = R"doc()doc";

static const char *mkd_doc_sgl_Buffer_m_cuda_memory = R"doc()doc";

static const char *mkd_doc_sgl_Buffer_m_desc = R"doc()doc";

static const char *mkd_doc_sgl_Buffer_m_mapped_ptr = R"doc()doc";

static const char *mkd_doc_sgl_Buffer_m_rhi_buffer = R"doc()doc";

static const char *mkd_doc_sgl_Buffer_map =
R"doc(Map the whole buffer. Only available for buffers created with
``MemoryType::upload`` or ``MemoryType::read_back.``

)doc";

static const char *mkd_doc_sgl_Buffer_map_2 = R"doc()doc";

static const char *mkd_doc_sgl_Buffer_memory_type = R"doc()doc";

static const char *mkd_doc_sgl_Buffer_memory_usage = R"doc()doc";

static const char *mkd_doc_sgl_Buffer_release_rhi_resources = R"doc()doc";

static const char *mkd_doc_sgl_Buffer_rhi_buffer = R"doc()doc";

static const char *mkd_doc_sgl_Buffer_rhi_resource = R"doc()doc";

static const char *mkd_doc_sgl_Buffer_set_data =
R"doc(Set buffer data from host memory.

Args:
    data: Data to write.
    size: Size of the data in bytes.
    offset: Offset in the buffer to write to.

)doc";

static const char *mkd_doc_sgl_Buffer_set_element = R"doc()doc";

static const char *mkd_doc_sgl_Buffer_set_elements = R"doc()doc";

static const char *mkd_doc_sgl_Buffer_shared_handle =
R"doc(Get the shared resource handle.

Note:
    Buffer must be created with the ``BufferUsage::shared`` usage
    flag.

)doc";

static const char *mkd_doc_sgl_Buffer_size = R"doc()doc";

static const char *mkd_doc_sgl_Buffer_struct_size = R"doc()doc";

static const char *mkd_doc_sgl_Buffer_to_string = R"doc()doc";

static const char *mkd_doc_sgl_Buffer_unmap = R"doc(Unmap the buffer.)doc";

static const char *mkd_doc_sgl_Buffer_write_slangpy_signature = R"doc(Write the SlangPy cache signature used by functional dispatch.)doc";

static const char *mkd_doc_sgl_Buffer_write_to_cursor = R"doc(Bind a nullable buffer value to a shader cursor.)doc";

static const char *mkd_doc_sgl_CacheWriter = R"doc(Background worker for best-effort cache write jobs.)doc";

static const char *mkd_doc_sgl_CacheWriter_CacheWriter = R"doc()doc";

static const char *mkd_doc_sgl_CacheWriter_Job = R"doc()doc";

static const char *mkd_doc_sgl_CacheWriter_Job_byte_size = R"doc()doc";

static const char *mkd_doc_sgl_CacheWriter_Job_func = R"doc()doc";

static const char *mkd_doc_sgl_CacheWriter_class_name = R"doc()doc";

static const char *mkd_doc_sgl_CacheWriter_enqueue = R"doc()doc";

static const char *mkd_doc_sgl_CacheWriter_enqueue_2 = R"doc()doc";

static const char *mkd_doc_sgl_CacheWriter_flush = R"doc()doc";

static const char *mkd_doc_sgl_CacheWriter_m_cv = R"doc()doc";

static const char *mkd_doc_sgl_CacheWriter_m_jobs = R"doc()doc";

static const char *mkd_doc_sgl_CacheWriter_m_max_pending_bytes = R"doc()doc";

static const char *mkd_doc_sgl_CacheWriter_m_mutex = R"doc()doc";

static const char *mkd_doc_sgl_CacheWriter_m_pending_bytes = R"doc()doc";

static const char *mkd_doc_sgl_CacheWriter_m_pending_jobs = R"doc()doc";

static const char *mkd_doc_sgl_CacheWriter_m_space_cv = R"doc()doc";

static const char *mkd_doc_sgl_CacheWriter_m_stop = R"doc()doc";

static const char *mkd_doc_sgl_CacheWriter_m_thread = R"doc()doc";

static const char *mkd_doc_sgl_CacheWriter_release = R"doc()doc";

static const char *mkd_doc_sgl_CacheWriter_reserve = R"doc()doc";

static const char *mkd_doc_sgl_CacheWriter_run = R"doc()doc";

static const char *mkd_doc_sgl_CallbackList = R"doc()doc";

static const char *mkd_doc_sgl_CallbackList_CallbackList = R"doc()doc";

static const char *mkd_doc_sgl_CallbackList_CallbackList_2 = R"doc()doc";

static const char *mkd_doc_sgl_CallbackList_Entry = R"doc()doc";

static const char *mkd_doc_sgl_CallbackList_Entry_callback = R"doc()doc";

static const char *mkd_doc_sgl_CallbackList_Entry_id = R"doc()doc";

static const char *mkd_doc_sgl_CallbackList_clear =
R"doc(Release callbacks without allocating or destroying their captures
under the mutex.

)doc";

static const char *mkd_doc_sgl_CallbackList_m_callbacks = R"doc()doc";

static const char *mkd_doc_sgl_CallbackList_m_mutex = R"doc()doc";

static const char *mkd_doc_sgl_CallbackList_notify = R"doc(Notify callbacks, stopping and propagating the first exception.)doc";

static const char *mkd_doc_sgl_CallbackList_notify_no_throw =
R"doc(Continue after callback exceptions and return the first exception, or
nullptr on success.

)doc";

static const char *mkd_doc_sgl_CallbackList_operator_assign = R"doc()doc";

static const char *mkd_doc_sgl_CallbackList_register_callback = R"doc()doc";

static const char *mkd_doc_sgl_CallbackList_snapshot = R"doc()doc";

static const char *mkd_doc_sgl_CallbackList_unregister_callback = R"doc()doc";

static const char *mkd_doc_sgl_CaptureLoggerOutput =
R"doc(Logger output that records messages in memory.

Messages are stored without calling into Python, so this output can be
attached from Python while a native call that holds the GIL waits for
worker threads that log. A Python implementation of LoggerOutput needs
the GIL to run and deadlocks in that situation.)doc";

static const char *mkd_doc_sgl_CaptureLoggerOutput_CaptureLoggerOutput =
R"doc(Args:
    level: Messages below this level are ignored.

)doc";

static const char *mkd_doc_sgl_CaptureLoggerOutput_level = R"doc()doc";

static const char *mkd_doc_sgl_CaptureLoggerOutput_m_level = R"doc()doc";

static const char *mkd_doc_sgl_CaptureLoggerOutput_m_messages = R"doc()doc";

static const char *mkd_doc_sgl_CaptureLoggerOutput_m_mutex = R"doc()doc";

static const char *mkd_doc_sgl_CaptureLoggerOutput_take =
R"doc(Return the messages recorded since the previous call, in the order
they were logged, and clear them.

)doc";

static const char *mkd_doc_sgl_CaptureLoggerOutput_to_string = R"doc()doc";

static const char *mkd_doc_sgl_CaptureLoggerOutput_write = R"doc()doc";

static const char *mkd_doc_sgl_ClusterOperationBlasBuildParams = R"doc()doc";

static const char *mkd_doc_sgl_ClusterOperationBlasBuildParams_max_clas_count = R"doc()doc";

static const char *mkd_doc_sgl_ClusterOperationBlasBuildParams_max_total_clas_count = R"doc()doc";

static const char *mkd_doc_sgl_ClusterOperationClasBuildParams = R"doc()doc";

static const char *mkd_doc_sgl_ClusterOperationClasBuildParams_max_geometry_index = R"doc()doc";

static const char *mkd_doc_sgl_ClusterOperationClasBuildParams_max_total_triangle_count = R"doc()doc";

static const char *mkd_doc_sgl_ClusterOperationClasBuildParams_max_total_vertex_count = R"doc()doc";

static const char *mkd_doc_sgl_ClusterOperationClasBuildParams_max_triangle_count = R"doc()doc";

static const char *mkd_doc_sgl_ClusterOperationClasBuildParams_max_unique_geometry_count = R"doc()doc";

static const char *mkd_doc_sgl_ClusterOperationClasBuildParams_max_vertex_count = R"doc()doc";

static const char *mkd_doc_sgl_ClusterOperationClasBuildParams_min_position_truncate_bit_count = R"doc()doc";

static const char *mkd_doc_sgl_ClusterOperationClasBuildParams_vertex_format = R"doc()doc";

static const char *mkd_doc_sgl_ClusterOperationDesc = R"doc()doc";

static const char *mkd_doc_sgl_ClusterOperationDesc_addresses_buffer = R"doc()doc";

static const char *mkd_doc_sgl_ClusterOperationDesc_addresses_buffer_stride = R"doc()doc";

static const char *mkd_doc_sgl_ClusterOperationDesc_arg_count_buffer = R"doc()doc";

static const char *mkd_doc_sgl_ClusterOperationDesc_args_buffer = R"doc()doc";

static const char *mkd_doc_sgl_ClusterOperationDesc_args_buffer_stride = R"doc()doc";

static const char *mkd_doc_sgl_ClusterOperationDesc_params = R"doc()doc";

static const char *mkd_doc_sgl_ClusterOperationDesc_result_buffer = R"doc()doc";

static const char *mkd_doc_sgl_ClusterOperationDesc_scratch_buffer = R"doc()doc";

static const char *mkd_doc_sgl_ClusterOperationDesc_sizes_buffer = R"doc()doc";

static const char *mkd_doc_sgl_ClusterOperationDesc_sizes_buffer_stride = R"doc()doc";

static const char *mkd_doc_sgl_ClusterOperationFlags = R"doc()doc";

static const char *mkd_doc_sgl_ClusterOperationFlags_allow_omm = R"doc()doc";

static const char *mkd_doc_sgl_ClusterOperationFlags_fast_build = R"doc()doc";

static const char *mkd_doc_sgl_ClusterOperationFlags_fast_trace = R"doc()doc";

static const char *mkd_doc_sgl_ClusterOperationFlags_info = R"doc()doc";

static const char *mkd_doc_sgl_ClusterOperationFlags_no_overlap = R"doc()doc";

static const char *mkd_doc_sgl_ClusterOperationFlags_none = R"doc()doc";

static const char *mkd_doc_sgl_ClusterOperationMode = R"doc()doc";

static const char *mkd_doc_sgl_ClusterOperationMode_explicit_destinations = R"doc()doc";

static const char *mkd_doc_sgl_ClusterOperationMode_get_sizes = R"doc()doc";

static const char *mkd_doc_sgl_ClusterOperationMode_implicit_destinations = R"doc()doc";

static const char *mkd_doc_sgl_ClusterOperationMode_info = R"doc()doc";

static const char *mkd_doc_sgl_ClusterOperationMoveParams = R"doc()doc";

static const char *mkd_doc_sgl_ClusterOperationMoveParams_max_size = R"doc()doc";

static const char *mkd_doc_sgl_ClusterOperationMoveParams_type = R"doc()doc";

static const char *mkd_doc_sgl_ClusterOperationMoveType = R"doc()doc";

static const char *mkd_doc_sgl_ClusterOperationMoveType_bottom_level = R"doc()doc";

static const char *mkd_doc_sgl_ClusterOperationMoveType_cluster_level = R"doc()doc";

static const char *mkd_doc_sgl_ClusterOperationMoveType_info = R"doc()doc";

static const char *mkd_doc_sgl_ClusterOperationMoveType_template = R"doc()doc";

static const char *mkd_doc_sgl_ClusterOperationParams = R"doc()doc";

static const char *mkd_doc_sgl_ClusterOperationParams_blas = R"doc()doc";

static const char *mkd_doc_sgl_ClusterOperationParams_clas = R"doc()doc";

static const char *mkd_doc_sgl_ClusterOperationParams_flags = R"doc()doc";

static const char *mkd_doc_sgl_ClusterOperationParams_max_arg_count = R"doc()doc";

static const char *mkd_doc_sgl_ClusterOperationParams_mode = R"doc()doc";

static const char *mkd_doc_sgl_ClusterOperationParams_move = R"doc()doc";

static const char *mkd_doc_sgl_ClusterOperationParams_type = R"doc()doc";

static const char *mkd_doc_sgl_ClusterOperationSizes = R"doc()doc";

static const char *mkd_doc_sgl_ClusterOperationSizes_result_size = R"doc()doc";

static const char *mkd_doc_sgl_ClusterOperationSizes_scratch_size = R"doc()doc";

static const char *mkd_doc_sgl_ClusterOperationType = R"doc()doc";

static const char *mkd_doc_sgl_ClusterOperationType_blas_from_clas = R"doc()doc";

static const char *mkd_doc_sgl_ClusterOperationType_clas_from_templates = R"doc()doc";

static const char *mkd_doc_sgl_ClusterOperationType_clas_from_triangles = R"doc()doc";

static const char *mkd_doc_sgl_ClusterOperationType_info = R"doc()doc";

static const char *mkd_doc_sgl_ClusterOperationType_move_objects = R"doc()doc";

static const char *mkd_doc_sgl_ClusterOperationType_templates_from_triangles = R"doc()doc";

static const char *mkd_doc_sgl_ColorTargetDesc = R"doc()doc";

static const char *mkd_doc_sgl_ColorTargetDesc_alpha = R"doc()doc";

static const char *mkd_doc_sgl_ColorTargetDesc_color = R"doc()doc";

static const char *mkd_doc_sgl_ColorTargetDesc_enable_blend = R"doc()doc";

static const char *mkd_doc_sgl_ColorTargetDesc_format = R"doc()doc";

static const char *mkd_doc_sgl_ColorTargetDesc_logic_op = R"doc()doc";

static const char *mkd_doc_sgl_ColorTargetDesc_write_mask = R"doc()doc";

static const char *mkd_doc_sgl_CommandBuffer = R"doc()doc";

static const char *mkd_doc_sgl_CommandBuffer_CommandBuffer = R"doc()doc";

static const char *mkd_doc_sgl_CommandBuffer_class_name = R"doc()doc";

static const char *mkd_doc_sgl_CommandBuffer_m_cuda_interop_buffers = R"doc()doc";

static const char *mkd_doc_sgl_CommandBuffer_m_queue = R"doc()doc";

static const char *mkd_doc_sgl_CommandBuffer_m_recording_id = R"doc()doc";

static const char *mkd_doc_sgl_CommandBuffer_m_rhi_command_buffer = R"doc()doc";

static const char *mkd_doc_sgl_CommandBuffer_m_submitted = R"doc()doc";

static const char *mkd_doc_sgl_CommandBuffer_notify_submitted = R"doc()doc";

static const char *mkd_doc_sgl_CommandBuffer_queue = R"doc(Command queue this command buffer is recorded for.)doc";

static const char *mkd_doc_sgl_CommandBuffer_recording_id =
R"doc(Command recording ID, which is unique for each recording of a command
buffer.

)doc";

static const char *mkd_doc_sgl_CommandBuffer_release_rhi_resources = R"doc()doc";

static const char *mkd_doc_sgl_CommandBuffer_rhi_command_buffer = R"doc()doc";

static const char *mkd_doc_sgl_CommandBuffer_to_string = R"doc()doc";

static const char *mkd_doc_sgl_CommandEncoder = R"doc()doc";

static const char *mkd_doc_sgl_CommandEncoder_CommandEncoder = R"doc()doc";

static const char *mkd_doc_sgl_CommandEncoder_begin_compute_pass = R"doc()doc";

static const char *mkd_doc_sgl_CommandEncoder_begin_ray_tracing_pass = R"doc()doc";

static const char *mkd_doc_sgl_CommandEncoder_begin_render_pass = R"doc()doc";

static const char *mkd_doc_sgl_CommandEncoder_blit =
R"doc(Blit a texture view.

Blits the full extent of the source texture to the destination
texture.

Args:
    dst: View of the destination texture.
    src: View of the source texture.
    filter: Filtering mode to use.

)doc";

static const char *mkd_doc_sgl_CommandEncoder_blit_2 =
R"doc(Blit a texture.

Blits the full extent of the source texture to the destination
texture.

Args:
    dst: Destination texture.
    src: Source texture.
    filter: Filtering mode to use.

)doc";

static const char *mkd_doc_sgl_CommandEncoder_build_acceleration_structure = R"doc()doc";

static const char *mkd_doc_sgl_CommandEncoder_build_micromap = R"doc()doc";

static const char *mkd_doc_sgl_CommandEncoder_class_name = R"doc()doc";

static const char *mkd_doc_sgl_CommandEncoder_clear_buffer = R"doc()doc";

static const char *mkd_doc_sgl_CommandEncoder_clear_texture_depth_stencil = R"doc()doc";

static const char *mkd_doc_sgl_CommandEncoder_clear_texture_float = R"doc()doc";

static const char *mkd_doc_sgl_CommandEncoder_clear_texture_sint = R"doc()doc";

static const char *mkd_doc_sgl_CommandEncoder_clear_texture_uint = R"doc()doc";

static const char *mkd_doc_sgl_CommandEncoder_convert_coop_vec_matrices = R"doc()doc";

static const char *mkd_doc_sgl_CommandEncoder_convert_coop_vec_matrix = R"doc()doc";

static const char *mkd_doc_sgl_CommandEncoder_copy_acceleration_structure = R"doc()doc";

static const char *mkd_doc_sgl_CommandEncoder_copy_buffer =
R"doc(Copy a buffer region.

Args:
    dst: Destination buffer.
    dst_offset: Destination offset in bytes.
    src: Source buffer.
    src_offset: Source offset in bytes.
    size: Size in bytes.

)doc";

static const char *mkd_doc_sgl_CommandEncoder_copy_buffer_to_texture =
R"doc(Copy a buffer to a texture.

Args:
    dst: Destination texture.
    dst_layer: Destination layer.
    dst_mip: Destination mip level.
    dst_offset: Destination offset in texels.
    src: Source buffer.
    src_offset: Source offset in bytes.
    src_size: Size in bytes.
    src_row_pitch: Source row stride in bytes.
    extent: Extent in texels (-1 for maximum possible extent).

)doc";

static const char *mkd_doc_sgl_CommandEncoder_copy_texture =
R"doc(Copy a texture region.

Args:
    dst: Destination texture.
    dst_subresource_range: Destination subresource range.
    dst_offset: Destination offset in texels.
    src: Source texture.
    src_subresource_range: Source subresource range.
    src_offset: Source offset in texels.
    extent: Size in texels (-1 for maximum possible size).

)doc";

static const char *mkd_doc_sgl_CommandEncoder_copy_texture_2 =
R"doc(Copy a texture region.

Args:
    dst: Destination texture.
    dst_layer: Destination layer.
    dst_mip: Destination mip level.
    dst_offset: Destination offset in texels.
    src: Source texture.
    src_layer: Source layer.
    src_mip: Source mip level.
    src_offset: Source offset in texels.
    extent: Size in texels (-1 for maximum possible size).

)doc";

static const char *mkd_doc_sgl_CommandEncoder_copy_texture_to_buffer =
R"doc(Copy a texture to a buffer.

Args:
    dst: Destination buffer.
    dst_offset: Destination offset in bytes.
    dst_size: Destination size in bytes.
    dst_row_pitch: Destination row stride in bytes.
    src: Source texture.
    src_layer: Source layer.
    src_mip: Source mip level.
    src_offset: Source offset in texels.
    extent: Extent in texels (-1 for maximum possible extent).

)doc";

static const char *mkd_doc_sgl_CommandEncoder_execute_callback =
R"doc(Execute a callback while recording/executing the active native command
context.

The callback descriptor mirrors slang-rhi, including explicit user-
object retain/release hooks and copied user-data. Use user_data for
non-retained one-shot data. If user_object is set, retain_user_object
and release_user_object must also be set.

)doc";

static const char *mkd_doc_sgl_CommandEncoder_execute_callback_2 =
R"doc(Execute a lambda callback while recording/executing the active native
command context.

This is a convenience wrapper around ExecuteCallbackDesc. The callback
is heap allocated and retained until the command buffer releases it,
resulting in objects captured by the lambda are kept alive for the
duration of the command buffer.

)doc";

static const char *mkd_doc_sgl_CommandEncoder_execute_cluster_operation = R"doc(Execute an indirect cluster acceleration structure operation.)doc";

static const char *mkd_doc_sgl_CommandEncoder_finish = R"doc()doc";

static const char *mkd_doc_sgl_CommandEncoder_generate_mips = R"doc()doc";

static const char *mkd_doc_sgl_CommandEncoder_get_root_object = R"doc()doc";

static const char *mkd_doc_sgl_CommandEncoder_global_barrier =
R"doc(Insert a global barrier that ensures all previous writes are visible
to subsequent reads.

Note:
    This is not necessary for typical bindings, as state management is
    automatic, however global barriers are useful for cross-api
    synchronization (eg 2 slangpy devices constructed from the same
    native handle), or as brute force tools for synchronizing
    pointer/bindless operations.

)doc";

static const char *mkd_doc_sgl_CommandEncoder_insert_debug_marker =
R"doc(Insert a debug marker.

Args:
    name: Name of the marker.
    color: Color of the marker.

)doc";

static const char *mkd_doc_sgl_CommandEncoder_m_compute_pass_encoder = R"doc()doc";

static const char *mkd_doc_sgl_CommandEncoder_m_cuda_interop_buffers = R"doc()doc";

static const char *mkd_doc_sgl_CommandEncoder_m_open = R"doc()doc";

static const char *mkd_doc_sgl_CommandEncoder_m_queue = R"doc()doc";

static const char *mkd_doc_sgl_CommandEncoder_m_ray_tracing_pass_encoder = R"doc()doc";

static const char *mkd_doc_sgl_CommandEncoder_m_recording_id = R"doc()doc";

static const char *mkd_doc_sgl_CommandEncoder_m_render_pass_encoder = R"doc()doc";

static const char *mkd_doc_sgl_CommandEncoder_m_rhi_command_encoder = R"doc()doc";

static const char *mkd_doc_sgl_CommandEncoder_m_root_object = R"doc()doc";

static const char *mkd_doc_sgl_CommandEncoder_native_handle = R"doc(Get the command encoder handle.)doc";

static const char *mkd_doc_sgl_CommandEncoder_pop_debug_group = R"doc(Pop a debug group.)doc";

static const char *mkd_doc_sgl_CommandEncoder_push_debug_group = R"doc(Push a debug group.)doc";

static const char *mkd_doc_sgl_CommandEncoder_query_acceleration_structure_properties = R"doc()doc";

static const char *mkd_doc_sgl_CommandEncoder_queue = R"doc(Command queue this encoder is recording for.)doc";

static const char *mkd_doc_sgl_CommandEncoder_recording_id =
R"doc(Command recording ID, which is unique for each recording of a command
buffer.

)doc";

static const char *mkd_doc_sgl_CommandEncoder_release_rhi_resources = R"doc()doc";

static const char *mkd_doc_sgl_CommandEncoder_resolve_query = R"doc()doc";

static const char *mkd_doc_sgl_CommandEncoder_rhi_command_encoder = R"doc()doc";

static const char *mkd_doc_sgl_CommandEncoder_set_buffer_state =
R"doc(Transition resource state of a buffer and add a barrier if state has
changed.

Args:
    buffer: Buffer
    state: New state

)doc";

static const char *mkd_doc_sgl_CommandEncoder_set_texture_state =
R"doc(Transition resource state of a texture and add a barrier if state has
changed.

Args:
    texture: Texture
    state: New state

)doc";

static const char *mkd_doc_sgl_CommandEncoder_set_texture_state_2 =
R"doc(Transition resource state of texture sub-resources and add a barrier
if state has changed.

Args:
    texture: Texture
    range: Subresource range
    state: New state

)doc";

static const char *mkd_doc_sgl_CommandEncoder_to_string = R"doc()doc";

static const char *mkd_doc_sgl_CommandEncoder_upload_buffer_data =
R"doc(Upload host memory to a buffer.

Args:
    buffer: Buffer to write to.
    offset: Buffer offset in bytes.
    size: Number of bytes to write.
    data: Host memory to write.

)doc";

static const char *mkd_doc_sgl_CommandEncoder_upload_texture_data = R"doc()doc";

static const char *mkd_doc_sgl_CommandEncoder_upload_texture_data_2 = R"doc()doc";

static const char *mkd_doc_sgl_CommandEncoder_write_timestamp =
R"doc(Write a timestamp.

Args:
    query_pool: Query pool.
    index: Index of the query.

)doc";

static const char *mkd_doc_sgl_CommandQueueType = R"doc()doc";

static const char *mkd_doc_sgl_CommandQueueType_graphics = R"doc()doc";

static const char *mkd_doc_sgl_CommandQueueType_info = R"doc()doc";

static const char *mkd_doc_sgl_CommandRecordingDiscardedEvent = R"doc(Event data for command recording discarded callback.)doc";

static const char *mkd_doc_sgl_CommandRecordingDiscardedEvent_device = R"doc()doc";

static const char *mkd_doc_sgl_CommandRecordingDiscardedEvent_id = R"doc()doc";

static const char *mkd_doc_sgl_CommandRecordingSubmittedEvent = R"doc(Event data for command recording submission callback.)doc";

static const char *mkd_doc_sgl_CommandRecordingSubmittedEvent_command_buffer = R"doc()doc";

static const char *mkd_doc_sgl_CommandRecordingSubmittedEvent_device = R"doc()doc";

static const char *mkd_doc_sgl_CommandRecordingSubmittedEvent_id = R"doc()doc";

static const char *mkd_doc_sgl_CommandRecordingSubmittedEvent_submit_id = R"doc()doc";

static const char *mkd_doc_sgl_ComparisonFunc = R"doc()doc";

static const char *mkd_doc_sgl_ComparisonFunc_always = R"doc()doc";

static const char *mkd_doc_sgl_ComparisonFunc_equal = R"doc()doc";

static const char *mkd_doc_sgl_ComparisonFunc_greater = R"doc()doc";

static const char *mkd_doc_sgl_ComparisonFunc_greater_equal = R"doc()doc";

static const char *mkd_doc_sgl_ComparisonFunc_info = R"doc()doc";

static const char *mkd_doc_sgl_ComparisonFunc_less = R"doc()doc";

static const char *mkd_doc_sgl_ComparisonFunc_less_equal = R"doc()doc";

static const char *mkd_doc_sgl_ComparisonFunc_never = R"doc()doc";

static const char *mkd_doc_sgl_ComparisonFunc_not_equal = R"doc()doc";

static const char *mkd_doc_sgl_ComputeKernel = R"doc()doc";

static const char *mkd_doc_sgl_ComputeKernelDesc = R"doc()doc";

static const char *mkd_doc_sgl_ComputeKernelDesc_program = R"doc()doc";

static const char *mkd_doc_sgl_ComputeKernel_ComputeKernel = R"doc()doc";

static const char *mkd_doc_sgl_ComputeKernel_class_name = R"doc()doc";

static const char *mkd_doc_sgl_ComputeKernel_dispatch = R"doc()doc";

static const char *mkd_doc_sgl_ComputeKernel_dispatch_2 = R"doc()doc";

static const char *mkd_doc_sgl_ComputeKernel_m_pipeline = R"doc()doc";

static const char *mkd_doc_sgl_ComputeKernel_m_thread_group_size = R"doc()doc";

static const char *mkd_doc_sgl_ComputeKernel_pipeline = R"doc()doc";

static const char *mkd_doc_sgl_ComputePassEncoder = R"doc()doc";

static const char *mkd_doc_sgl_ComputePassEncoder_bind_pipeline = R"doc()doc";

static const char *mkd_doc_sgl_ComputePassEncoder_bind_pipeline_2 = R"doc()doc";

static const char *mkd_doc_sgl_ComputePassEncoder_class_name = R"doc()doc";

static const char *mkd_doc_sgl_ComputePassEncoder_dispatch = R"doc()doc";

static const char *mkd_doc_sgl_ComputePassEncoder_dispatch_compute = R"doc()doc";

static const char *mkd_doc_sgl_ComputePassEncoder_dispatch_compute_indirect = R"doc()doc";

static const char *mkd_doc_sgl_ComputePassEncoder_end = R"doc()doc";

static const char *mkd_doc_sgl_ComputePassEncoder_m_rhi_compute_pass_encoder = R"doc()doc";

static const char *mkd_doc_sgl_ComputePassEncoder_m_thread_group_size = R"doc()doc";

static const char *mkd_doc_sgl_ComputePipeline = R"doc(Compute pipeline.)doc";

static const char *mkd_doc_sgl_ComputePipelineDesc = R"doc()doc";

static const char *mkd_doc_sgl_ComputePipelineDesc_compilation_policy = R"doc()doc";

static const char *mkd_doc_sgl_ComputePipelineDesc_label = R"doc()doc";

static const char *mkd_doc_sgl_ComputePipelineDesc_program = R"doc()doc";

static const char *mkd_doc_sgl_ComputePipeline_ComputePipeline = R"doc()doc";

static const char *mkd_doc_sgl_ComputePipeline_desc = R"doc()doc";

static const char *mkd_doc_sgl_ComputePipeline_m_desc = R"doc()doc";

static const char *mkd_doc_sgl_ComputePipeline_m_rhi_pipeline = R"doc()doc";

static const char *mkd_doc_sgl_ComputePipeline_m_thread_group_size = R"doc()doc";

static const char *mkd_doc_sgl_ComputePipeline_native_handle = R"doc(Get the native pipeline handle.)doc";

static const char *mkd_doc_sgl_ComputePipeline_recreate = R"doc()doc";

static const char *mkd_doc_sgl_ComputePipeline_release_rhi_resources = R"doc()doc";

static const char *mkd_doc_sgl_ComputePipeline_rhi_pipeline = R"doc()doc";

static const char *mkd_doc_sgl_ComputePipeline_thread_group_size =
R"doc(Thread group size. Used to determine the number of thread groups to
dispatch.

)doc";

static const char *mkd_doc_sgl_ComputePipeline_to_string = R"doc()doc";

static const char *mkd_doc_sgl_ConsoleLoggerOutput =
R"doc(Logger output that writes to the console. Error messages are printed
to stderr, all other messages to stdout. Messages are optionally
colored.)doc";

static const char *mkd_doc_sgl_ConsoleLoggerOutput_ConsoleLoggerOutput = R"doc()doc";

static const char *mkd_doc_sgl_ConsoleLoggerOutput_enable_ansi_control_sequences = R"doc()doc";

static const char *mkd_doc_sgl_ConsoleLoggerOutput_m_colored = R"doc()doc";

static const char *mkd_doc_sgl_ConsoleLoggerOutput_to_string = R"doc()doc";

static const char *mkd_doc_sgl_ConsoleLoggerOutput_write = R"doc()doc";

static const char *mkd_doc_sgl_CoopVecMatrixDesc = R"doc()doc";

static const char *mkd_doc_sgl_CoopVecMatrixDesc_cols = R"doc()doc";

static const char *mkd_doc_sgl_CoopVecMatrixDesc_element_type = R"doc()doc";

static const char *mkd_doc_sgl_CoopVecMatrixDesc_layout = R"doc()doc";

static const char *mkd_doc_sgl_CoopVecMatrixDesc_offset = R"doc(Offset (in bytes) from start of buffer.)doc";

static const char *mkd_doc_sgl_CoopVecMatrixDesc_row_col_stride = R"doc(Stride (in bytes) between rows or columns.)doc";

static const char *mkd_doc_sgl_CoopVecMatrixDesc_rows = R"doc()doc";

static const char *mkd_doc_sgl_CoopVecMatrixDesc_size = R"doc(Size (in bytes) of the matrix.)doc";

static const char *mkd_doc_sgl_CoopVecMatrixLayout = R"doc()doc";

static const char *mkd_doc_sgl_CoopVecMatrixLayout_column_major = R"doc()doc";

static const char *mkd_doc_sgl_CoopVecMatrixLayout_inferencing_optimal = R"doc()doc";

static const char *mkd_doc_sgl_CoopVecMatrixLayout_info = R"doc()doc";

static const char *mkd_doc_sgl_CoopVecMatrixLayout_row_major = R"doc()doc";

static const char *mkd_doc_sgl_CoopVecMatrixLayout_training_optimal = R"doc()doc";

static const char *mkd_doc_sgl_CpuTimestampDomain = R"doc()doc";

static const char *mkd_doc_sgl_CpuTimestampDomain_clock_monotonic = R"doc()doc";

static const char *mkd_doc_sgl_CpuTimestampDomain_clock_monotonic_raw = R"doc()doc";

static const char *mkd_doc_sgl_CpuTimestampDomain_info = R"doc()doc";

static const char *mkd_doc_sgl_CpuTimestampDomain_mach_absolute_time = R"doc()doc";

static const char *mkd_doc_sgl_CpuTimestampDomain_query_performance_counter = R"doc()doc";

static const char *mkd_doc_sgl_CpuTimestampDomain_unknown = R"doc()doc";

static const char *mkd_doc_sgl_CullMode = R"doc()doc";

static const char *mkd_doc_sgl_CullMode_back = R"doc()doc";

static const char *mkd_doc_sgl_CullMode_front = R"doc()doc";

static const char *mkd_doc_sgl_CullMode_info = R"doc()doc";

static const char *mkd_doc_sgl_CullMode_none = R"doc()doc";

static const char *mkd_doc_sgl_CursorMode = R"doc(Mouse cursor modes.)doc";

static const char *mkd_doc_sgl_CursorMode_disabled = R"doc(The cursor is hidden and locked to the window.)doc";

static const char *mkd_doc_sgl_CursorMode_hidden = R"doc(The cursor is hidden when over the window.)doc";

static const char *mkd_doc_sgl_CursorMode_info = R"doc()doc";

static const char *mkd_doc_sgl_CursorMode_normal = R"doc(The cursor is visible and behaves normally.)doc";

static const char *mkd_doc_sgl_CursorReadWrappers = R"doc()doc";

static const char *mkd_doc_sgl_CursorReadWrappers_CursorReadWrappers = R"doc()doc";

static const char *mkd_doc_sgl_CursorReadWrappers_check_bool_conversion = R"doc()doc";

static const char *mkd_doc_sgl_CursorReadWrappers_get_array = R"doc()doc";

static const char *mkd_doc_sgl_CursorReadWrappers_get_array_or_vector = R"doc()doc";

static const char *mkd_doc_sgl_CursorReadWrappers_get_data_internal = R"doc()doc";

static const char *mkd_doc_sgl_CursorReadWrappers_get_matrix = R"doc()doc";

static const char *mkd_doc_sgl_CursorReadWrappers_get_offset_internal = R"doc()doc";

static const char *mkd_doc_sgl_CursorReadWrappers_get_scalar = R"doc()doc";

static const char *mkd_doc_sgl_CursorReadWrappers_get_slang_type_layout = R"doc()doc";

static const char *mkd_doc_sgl_CursorReadWrappers_get_vector = R"doc()doc";

static const char *mkd_doc_sgl_CursorReadWrappers_increment_offset_internal = R"doc()doc";

static const char *mkd_doc_sgl_CursorShape = R"doc(Mouse cursor shapes.)doc";

static const char *mkd_doc_sgl_CursorShape_arrow = R"doc(Arrow cursor shape.)doc";

static const char *mkd_doc_sgl_CursorShape_crosshair = R"doc(Crosshair cursor shape.)doc";

static const char *mkd_doc_sgl_CursorShape_hand = R"doc(Hand cursor shape (for links and dragging).)doc";

static const char *mkd_doc_sgl_CursorShape_hresize = R"doc(Horizontal resize cursor shape.)doc";

static const char *mkd_doc_sgl_CursorShape_ibeam = R"doc(I-beam cursor shape (for text editing).)doc";

static const char *mkd_doc_sgl_CursorShape_info = R"doc()doc";

static const char *mkd_doc_sgl_CursorShape_vresize = R"doc(Vertical resize cursor shape.)doc";

static const char *mkd_doc_sgl_CursorWriteWrappers = R"doc()doc";

static const char *mkd_doc_sgl_CursorWriteWrappers_CursorWriteWrappers = R"doc()doc";

static const char *mkd_doc_sgl_CursorWriteWrappers_check_bool_conversion = R"doc()doc";

static const char *mkd_doc_sgl_CursorWriteWrappers_get_offset_internal = R"doc()doc";

static const char *mkd_doc_sgl_CursorWriteWrappers_get_slang_type_layout = R"doc()doc";

static const char *mkd_doc_sgl_CursorWriteWrappers_increment_offset_internal = R"doc()doc";

static const char *mkd_doc_sgl_CursorWriteWrappers_set_array = R"doc()doc";

static const char *mkd_doc_sgl_CursorWriteWrappers_set_array_or_vector = R"doc()doc";

static const char *mkd_doc_sgl_CursorWriteWrappers_set_data_internal = R"doc()doc";

static const char *mkd_doc_sgl_CursorWriteWrappers_set_matrix = R"doc()doc";

static const char *mkd_doc_sgl_CursorWriteWrappers_set_scalar = R"doc()doc";

static const char *mkd_doc_sgl_CursorWriteWrappers_set_vector = R"doc()doc";

static const char *mkd_doc_sgl_DDSFile = R"doc(Helper class for loading DDS files.)doc";

static const char *mkd_doc_sgl_DDSFile_DDSFile = R"doc()doc";

static const char *mkd_doc_sgl_DDSFile_DDSFile_2 = R"doc()doc";

static const char *mkd_doc_sgl_DDSFile_DDSFile_3 =
R"doc(Read a DDS file extending from the current stream position to the end
of the stream.

)doc";

static const char *mkd_doc_sgl_DDSFile_DDSFile_4 = R"doc()doc";

static const char *mkd_doc_sgl_DDSFile_DDSFile_5 = R"doc()doc";

static const char *mkd_doc_sgl_DDSFile_Info = R"doc(DDS properties decoded from the file header.)doc";

static const char *mkd_doc_sgl_DDSFile_Info_array_size = R"doc()doc";

static const char *mkd_doc_sgl_DDSFile_Info_compressed = R"doc()doc";

static const char *mkd_doc_sgl_DDSFile_Info_depth = R"doc()doc";

static const char *mkd_doc_sgl_DDSFile_Info_dxgi_format = R"doc()doc";

static const char *mkd_doc_sgl_DDSFile_Info_height = R"doc()doc";

static const char *mkd_doc_sgl_DDSFile_Info_mip_count = R"doc()doc";

static const char *mkd_doc_sgl_DDSFile_Info_srgb = R"doc()doc";

static const char *mkd_doc_sgl_DDSFile_Info_type = R"doc()doc";

static const char *mkd_doc_sgl_DDSFile_Info_width = R"doc()doc";

static const char *mkd_doc_sgl_DDSFile_TextureType = R"doc()doc";

static const char *mkd_doc_sgl_DDSFile_TextureType_info = R"doc()doc";

static const char *mkd_doc_sgl_DDSFile_TextureType_texture_1d = R"doc()doc";

static const char *mkd_doc_sgl_DDSFile_TextureType_texture_2d = R"doc()doc";

static const char *mkd_doc_sgl_DDSFile_TextureType_texture_3d = R"doc()doc";

static const char *mkd_doc_sgl_DDSFile_TextureType_texture_cube = R"doc()doc";

static const char *mkd_doc_sgl_DDSFile_array_size = R"doc()doc";

static const char *mkd_doc_sgl_DDSFile_bits_per_pixel_or_block = R"doc()doc";

static const char *mkd_doc_sgl_DDSFile_block_height = R"doc()doc";

static const char *mkd_doc_sgl_DDSFile_block_width = R"doc()doc";

static const char *mkd_doc_sgl_DDSFile_class_name = R"doc()doc";

static const char *mkd_doc_sgl_DDSFile_compressed = R"doc()doc";

static const char *mkd_doc_sgl_DDSFile_data = R"doc()doc";

static const char *mkd_doc_sgl_DDSFile_decode_header =
R"doc(Decode the header from the first data_size bytes and validate it
against the total file_size.

)doc";

static const char *mkd_doc_sgl_DDSFile_depth = R"doc()doc";

static const char *mkd_doc_sgl_DDSFile_detect_dds_file = R"doc()doc";

static const char *mkd_doc_sgl_DDSFile_dxgi_format = R"doc()doc";

static const char *mkd_doc_sgl_DDSFile_get_required_resource_size = R"doc()doc";

static const char *mkd_doc_sgl_DDSFile_get_subresource_data =
R"doc(Get a pointer to the start of the data for the specified mip and
slice.

Args:
    mip: Mip level.
    slice: Slice index (array index, face index  or volume slice
           index).

Returns:
    Pointer to the start of the data.

)doc";

static const char *mkd_doc_sgl_DDSFile_get_subresource_offset = R"doc()doc";

static const char *mkd_doc_sgl_DDSFile_get_subresource_pitch = R"doc()doc";

static const char *mkd_doc_sgl_DDSFile_height = R"doc()doc";

static const char *mkd_doc_sgl_DDSFile_info = R"doc(Properties of this file.)doc";

static const char *mkd_doc_sgl_DDSFile_m_array_size = R"doc()doc";

static const char *mkd_doc_sgl_DDSFile_m_bits_per_pixel_or_block = R"doc()doc";

static const char *mkd_doc_sgl_DDSFile_m_block_height = R"doc()doc";

static const char *mkd_doc_sgl_DDSFile_m_block_width = R"doc()doc";

static const char *mkd_doc_sgl_DDSFile_m_compressed = R"doc()doc";

static const char *mkd_doc_sgl_DDSFile_m_data = R"doc()doc";

static const char *mkd_doc_sgl_DDSFile_m_depth = R"doc()doc";

static const char *mkd_doc_sgl_DDSFile_m_dxgi_format = R"doc()doc";

static const char *mkd_doc_sgl_DDSFile_m_header_size = R"doc()doc";

static const char *mkd_doc_sgl_DDSFile_m_height = R"doc()doc";

static const char *mkd_doc_sgl_DDSFile_m_mip_count = R"doc()doc";

static const char *mkd_doc_sgl_DDSFile_m_row_pitch = R"doc()doc";

static const char *mkd_doc_sgl_DDSFile_m_slice_pitch = R"doc()doc";

static const char *mkd_doc_sgl_DDSFile_m_srgb = R"doc()doc";

static const char *mkd_doc_sgl_DDSFile_m_type = R"doc()doc";

static const char *mkd_doc_sgl_DDSFile_m_width = R"doc()doc";

static const char *mkd_doc_sgl_DDSFile_mip_count = R"doc()doc";

static const char *mkd_doc_sgl_DDSFile_operator_assign = R"doc()doc";

static const char *mkd_doc_sgl_DDSFile_operator_assign_2 = R"doc()doc";

static const char *mkd_doc_sgl_DDSFile_read_info =
R"doc(Read DDS properties from the header without loading the resource data.
Validates the header and the file size like the constructor. The
stream position is restored.

)doc";

static const char *mkd_doc_sgl_DDSFile_resource_data = R"doc()doc";

static const char *mkd_doc_sgl_DDSFile_resource_size = R"doc()doc";

static const char *mkd_doc_sgl_DDSFile_row_pitch = R"doc()doc";

static const char *mkd_doc_sgl_DDSFile_size = R"doc()doc";

static const char *mkd_doc_sgl_DDSFile_slice_pitch = R"doc()doc";

static const char *mkd_doc_sgl_DDSFile_srgb = R"doc()doc";

static const char *mkd_doc_sgl_DDSFile_to_string = R"doc()doc";

static const char *mkd_doc_sgl_DDSFile_type = R"doc()doc";

static const char *mkd_doc_sgl_DDSFile_width = R"doc()doc";

static const char *mkd_doc_sgl_DDSFile_write_dds = R"doc(Write a DDS file to a stream.)doc";

static const char *mkd_doc_sgl_DDSFile_write_dds_2 = R"doc(Write a DDS file to a file path.)doc";

static const char *mkd_doc_sgl_DataStruct =
R"doc(Structured data definition.

This class is used to describe a structured data type layout. It is
used by the DataStructConverter class to convert between different
layouts.)doc";

static const char *mkd_doc_sgl_DataStructConverter =
R"doc(Data struct converter.

This helper class can be used to convert between structs with
different layouts.)doc";

static const char *mkd_doc_sgl_DataStructConverter_DataStructConverter =
R"doc(Constructor.

Args:
    src: Source struct definition.
    dst: Destination struct definition.

)doc";

static const char *mkd_doc_sgl_DataStructConverter_class_name = R"doc()doc";

static const char *mkd_doc_sgl_DataStructConverter_convert =
R"doc(Convert data from source struct to destination struct.

Args:
    src: Source data.
    dst: Destination data.
    count: Number of structs to convert.

)doc";

static const char *mkd_doc_sgl_DataStructConverter_dst = R"doc(The destination struct definition.)doc";

static const char *mkd_doc_sgl_DataStructConverter_m_dst = R"doc()doc";

static const char *mkd_doc_sgl_DataStructConverter_m_src = R"doc()doc";

static const char *mkd_doc_sgl_DataStructConverter_src = R"doc(The source struct definition.)doc";

static const char *mkd_doc_sgl_DataStructConverter_to_string = R"doc()doc";

static const char *mkd_doc_sgl_DataStruct_ByteOrder = R"doc(Byte order.)doc";

static const char *mkd_doc_sgl_DataStruct_ByteOrder_big_endian = R"doc()doc";

static const char *mkd_doc_sgl_DataStruct_ByteOrder_host = R"doc()doc";

static const char *mkd_doc_sgl_DataStruct_ByteOrder_info = R"doc()doc";

static const char *mkd_doc_sgl_DataStruct_ByteOrder_little_endian = R"doc()doc";

static const char *mkd_doc_sgl_DataStruct_DataStruct =
R"doc(Constructor.

Args:
    pack: If true, the struct will be packed.
    byte_order: Byte order of the struct.

)doc";

static const char *mkd_doc_sgl_DataStruct_Field = R"doc(Struct field.)doc";

static const char *mkd_doc_sgl_DataStruct_Field_blend =
R"doc(List of blend weights and names. If set, the ``DataStructConverter``
will blend fields from the source struct with the specified weights to
generate the destination field. Blending is done in linear space.)doc";

static const char *mkd_doc_sgl_DataStruct_Field_default_value = R"doc(Default value.)doc";

static const char *mkd_doc_sgl_DataStruct_Field_flags = R"doc(Field flags.)doc";

static const char *mkd_doc_sgl_DataStruct_Field_is_float = R"doc(Check if the field is a floating point type.)doc";

static const char *mkd_doc_sgl_DataStruct_Field_is_integer = R"doc(Check if the field is an integer type.)doc";

static const char *mkd_doc_sgl_DataStruct_Field_is_signed = R"doc(Check if the field is a signed type.)doc";

static const char *mkd_doc_sgl_DataStruct_Field_is_unsigned = R"doc(Check if the field is an unsigned type.)doc";

static const char *mkd_doc_sgl_DataStruct_Field_name = R"doc(Name of the field.)doc";

static const char *mkd_doc_sgl_DataStruct_Field_offset = R"doc(Offset of the field in bytes.)doc";

static const char *mkd_doc_sgl_DataStruct_Field_operator_eq = R"doc(Equality operator.)doc";

static const char *mkd_doc_sgl_DataStruct_Field_operator_ne = R"doc(Inequality operator.)doc";

static const char *mkd_doc_sgl_DataStruct_Field_size = R"doc(Size of the field in bytes.)doc";

static const char *mkd_doc_sgl_DataStruct_Field_to_string = R"doc()doc";

static const char *mkd_doc_sgl_DataStruct_Field_type = R"doc(Type of the field.)doc";

static const char *mkd_doc_sgl_DataStruct_Flags = R"doc(Struct field flags.)doc";

static const char *mkd_doc_sgl_DataStruct_Flags_default =
R"doc(Use default when field is not present in the source struct during
conversion.)doc";

static const char *mkd_doc_sgl_DataStruct_Flags_info = R"doc()doc";

static const char *mkd_doc_sgl_DataStruct_Flags_none = R"doc()doc";

static const char *mkd_doc_sgl_DataStruct_Flags_normalized = R"doc(Integer fields represent normalized values in the range [0, 1].)doc";

static const char *mkd_doc_sgl_DataStruct_Flags_srgb_gamma = R"doc(Field encodes an sRGB gamma-corrected value.)doc";

static const char *mkd_doc_sgl_DataStruct_Type = R"doc(Struct field type.)doc";

static const char *mkd_doc_sgl_DataStruct_Type_float16 = R"doc()doc";

static const char *mkd_doc_sgl_DataStruct_Type_float32 = R"doc()doc";

static const char *mkd_doc_sgl_DataStruct_Type_float64 = R"doc()doc";

static const char *mkd_doc_sgl_DataStruct_Type_info = R"doc()doc";

static const char *mkd_doc_sgl_DataStruct_Type_int16 = R"doc()doc";

static const char *mkd_doc_sgl_DataStruct_Type_int32 = R"doc()doc";

static const char *mkd_doc_sgl_DataStruct_Type_int64 = R"doc()doc";

static const char *mkd_doc_sgl_DataStruct_Type_int8 = R"doc()doc";

static const char *mkd_doc_sgl_DataStruct_Type_uint16 = R"doc()doc";

static const char *mkd_doc_sgl_DataStruct_Type_uint32 = R"doc()doc";

static const char *mkd_doc_sgl_DataStruct_Type_uint64 = R"doc()doc";

static const char *mkd_doc_sgl_DataStruct_Type_uint8 = R"doc()doc";

static const char *mkd_doc_sgl_DataStruct_alignment = R"doc(The alignment of the struct in bytes.)doc";

static const char *mkd_doc_sgl_DataStruct_append = R"doc(Append a field to the struct.)doc";

static const char *mkd_doc_sgl_DataStruct_append_2 =
R"doc(Append a field to the struct.

Args:
    name: Name of the field.
    type: Type of the field.
    flags: Field flags.
    default_value: Default value.
    blend: List of blend weights/names.

Returns:
    Reference to the struct.

)doc";

static const char *mkd_doc_sgl_DataStruct_begin = R"doc(Field iterator (begin).)doc";

static const char *mkd_doc_sgl_DataStruct_begin_2 = R"doc(Const field iterator (begin).)doc";

static const char *mkd_doc_sgl_DataStruct_byte_order = R"doc(The byte order of the struct.)doc";

static const char *mkd_doc_sgl_DataStruct_class_name = R"doc()doc";

static const char *mkd_doc_sgl_DataStruct_end = R"doc(Field iterator (end).)doc";

static const char *mkd_doc_sgl_DataStruct_end_2 = R"doc(Const field iterator (end).)doc";

static const char *mkd_doc_sgl_DataStruct_field = R"doc(Access field by name. Throws if field is not found.)doc";

static const char *mkd_doc_sgl_DataStruct_field_2 = R"doc(Access field by name. Throws if field is not found.)doc";

static const char *mkd_doc_sgl_DataStruct_field_count = R"doc(The number of fields in the struct.)doc";

static const char *mkd_doc_sgl_DataStruct_has_field = R"doc(Check if a field with the specified name exists.)doc";

static const char *mkd_doc_sgl_DataStruct_host_byte_order = R"doc(The host byte order.)doc";

static const char *mkd_doc_sgl_DataStruct_is_float = R"doc(Check if ``type`` is a floating point type.)doc";

static const char *mkd_doc_sgl_DataStruct_is_integer = R"doc(Check if ``type`` is an integer type.)doc";

static const char *mkd_doc_sgl_DataStruct_is_signed = R"doc(Check if ``type`` is a signed type.)doc";

static const char *mkd_doc_sgl_DataStruct_is_unsigned = R"doc(Check if ``type`` is an unsigned type.)doc";

static const char *mkd_doc_sgl_DataStruct_m_byte_order = R"doc()doc";

static const char *mkd_doc_sgl_DataStruct_m_fields = R"doc()doc";

static const char *mkd_doc_sgl_DataStruct_m_pack = R"doc()doc";

static const char *mkd_doc_sgl_DataStruct_operator_array = R"doc(Access field by index.)doc";

static const char *mkd_doc_sgl_DataStruct_operator_array_2 = R"doc(Access field by index.)doc";

static const char *mkd_doc_sgl_DataStruct_operator_eq = R"doc(Equality operator.)doc";

static const char *mkd_doc_sgl_DataStruct_operator_ne = R"doc(Inequality operator.)doc";

static const char *mkd_doc_sgl_DataStruct_size = R"doc(The size of the struct in bytes (with padding).)doc";

static const char *mkd_doc_sgl_DataStruct_to_string = R"doc()doc";

static const char *mkd_doc_sgl_DataStruct_type_range = R"doc(Get the numeric range of a type.)doc";

static const char *mkd_doc_sgl_DataStruct_type_size = R"doc(Get the size of a type in bytes.)doc";

static const char *mkd_doc_sgl_DataType = R"doc()doc";

static const char *mkd_doc_sgl_DataType_bool = R"doc()doc";

static const char *mkd_doc_sgl_DataType_float16 = R"doc()doc";

static const char *mkd_doc_sgl_DataType_float32 = R"doc()doc";

static const char *mkd_doc_sgl_DataType_float64 = R"doc()doc";

static const char *mkd_doc_sgl_DataType_float8_e4m3 = R"doc()doc";

static const char *mkd_doc_sgl_DataType_float8_e5m2 = R"doc()doc";

static const char *mkd_doc_sgl_DataType_info = R"doc()doc";

static const char *mkd_doc_sgl_DataType_int16 = R"doc()doc";

static const char *mkd_doc_sgl_DataType_int32 = R"doc()doc";

static const char *mkd_doc_sgl_DataType_int64 = R"doc()doc";

static const char *mkd_doc_sgl_DataType_int8 = R"doc()doc";

static const char *mkd_doc_sgl_DataType_uint16 = R"doc()doc";

static const char *mkd_doc_sgl_DataType_uint32 = R"doc()doc";

static const char *mkd_doc_sgl_DataType_uint64 = R"doc()doc";

static const char *mkd_doc_sgl_DataType_uint8 = R"doc()doc";

static const char *mkd_doc_sgl_DataType_void = R"doc()doc";

static const char *mkd_doc_sgl_DebugConsoleLoggerOutput = R"doc(Logger output that writes to the debug console (Windows only).)doc";

static const char *mkd_doc_sgl_DebugConsoleLoggerOutput_to_string = R"doc()doc";

static const char *mkd_doc_sgl_DebugConsoleLoggerOutput_write = R"doc()doc";

static const char *mkd_doc_sgl_DebugLogger = R"doc()doc";

static const char *mkd_doc_sgl_DebugLogger_DebugLogger = R"doc()doc";

static const char *mkd_doc_sgl_DebugLogger_get_messages = R"doc()doc";

static const char *mkd_doc_sgl_DebugLogger_handleMessage = R"doc()doc";

static const char *mkd_doc_sgl_DebugLogger_m_driver_log_level = R"doc()doc";

static const char *mkd_doc_sgl_DebugLogger_m_layer_log_level = R"doc()doc";

static const char *mkd_doc_sgl_DebugLogger_m_logger = R"doc()doc";

static const char *mkd_doc_sgl_DebugLogger_m_message_count = R"doc()doc";

static const char *mkd_doc_sgl_DebugLogger_m_messages = R"doc()doc";

static const char *mkd_doc_sgl_DebugLogger_m_mutex = R"doc()doc";

static const char *mkd_doc_sgl_DebugLogger_m_slang_log_level = R"doc()doc";

static const char *mkd_doc_sgl_DebugLogger_message_count = R"doc()doc";

static const char *mkd_doc_sgl_DebugPrinter =
R"doc(Debug printer.

This class implements host-side support for shader debug printing.)doc";

static const char *mkd_doc_sgl_DebugPrinter_DebugPrinter = R"doc()doc";

static const char *mkd_doc_sgl_DebugPrinter_add_hashed_strings =
R"doc(Add a map of hashed strings to the printer. This needs to be called
for any shader that uses debug printing.

)doc";

static const char *mkd_doc_sgl_DebugPrinter_bind = R"doc()doc";

static const char *mkd_doc_sgl_DebugPrinter_flush = R"doc(Flush the print buffer and output any messages to stdout.)doc";

static const char *mkd_doc_sgl_DebugPrinter_flush_device = R"doc()doc";

static const char *mkd_doc_sgl_DebugPrinter_flush_to_string = R"doc(Flush the print buffer and output any messages as a string.)doc";

static const char *mkd_doc_sgl_DebugPrinter_m_buffer = R"doc()doc";

static const char *mkd_doc_sgl_DebugPrinter_m_device = R"doc()doc";

static const char *mkd_doc_sgl_DebugPrinter_m_hashed_strings = R"doc()doc";

static const char *mkd_doc_sgl_DebugPrinter_m_readback_buffer = R"doc()doc";

static const char *mkd_doc_sgl_DeclReflection = R"doc()doc";

static const char *mkd_doc_sgl_DeclReflectionChildList = R"doc(DeclReflection lazy child list evaluation.)doc";

static const char *mkd_doc_sgl_DeclReflectionChildList_DeclReflectionChildList = R"doc()doc";

static const char *mkd_doc_sgl_DeclReflectionChildList_evaluate = R"doc(Get a specific search result.)doc";

static const char *mkd_doc_sgl_DeclReflectionChildList_size = R"doc(Number of entries in list.)doc";

static const char *mkd_doc_sgl_DeclReflectionIndexedChildList = R"doc(DeclReflection lazy search result evaluation.)doc";

static const char *mkd_doc_sgl_DeclReflectionIndexedChildList_DeclReflectionIndexedChildList = R"doc()doc";

static const char *mkd_doc_sgl_DeclReflectionIndexedChildList_evaluate = R"doc(Get a specific search result.)doc";

static const char *mkd_doc_sgl_DeclReflection_Kind = R"doc(Different kinds of decl slang can return.)doc";

static const char *mkd_doc_sgl_DeclReflection_Kind_func = R"doc()doc";

static const char *mkd_doc_sgl_DeclReflection_Kind_generic = R"doc()doc";

static const char *mkd_doc_sgl_DeclReflection_Kind_info = R"doc()doc";

static const char *mkd_doc_sgl_DeclReflection_Kind_module = R"doc()doc";

static const char *mkd_doc_sgl_DeclReflection_Kind_struct = R"doc()doc";

static const char *mkd_doc_sgl_DeclReflection_Kind_unsupported = R"doc()doc";

static const char *mkd_doc_sgl_DeclReflection_Kind_variable = R"doc()doc";

static const char *mkd_doc_sgl_DeclReflection_as_function = R"doc(Get function corresponding to this decl ref.)doc";

static const char *mkd_doc_sgl_DeclReflection_as_type = R"doc(Get type corresponding to this decl ref.)doc";

static const char *mkd_doc_sgl_DeclReflection_as_variable = R"doc(Get variable corresponding to this decl ref.)doc";

static const char *mkd_doc_sgl_DeclReflection_child = R"doc(Get a child by index.)doc";

static const char *mkd_doc_sgl_DeclReflection_child_count = R"doc(Get number of children.)doc";

static const char *mkd_doc_sgl_DeclReflection_children = R"doc(List of children of this cursor.)doc";

static const char *mkd_doc_sgl_DeclReflection_children_of_kind = R"doc(List of children of this cursor of a specific kind.)doc";

static const char *mkd_doc_sgl_DeclReflection_class_name = R"doc()doc";

static const char *mkd_doc_sgl_DeclReflection_find_children_of_kind =
R"doc(Finds all children of a specific kind with a given name.
Note: Only supported for types, functions and variables.

)doc";

static const char *mkd_doc_sgl_DeclReflection_find_first_child_of_kind =
R"doc(Finds the first child of a specific kind with a given name.
Note: Only supported for types, functions and variables.

)doc";

static const char *mkd_doc_sgl_DeclReflection_kind = R"doc(Decl kind (struct/function/module/generic/variable).)doc";

static const char *mkd_doc_sgl_DeclReflection_name =
R"doc(Get the name of this decl (if it is of a kind that has a name).
Note: Only supported for types, functions and variables.

)doc";

static const char *mkd_doc_sgl_DeclReflection_operator_array = R"doc(Index operator to get nth child.)doc";

static const char *mkd_doc_sgl_DeclReflection_to_string = R"doc(Description as string.)doc";

static const char *mkd_doc_sgl_Deferred =
R"doc(Runs a callback when it goes out of scope, on normal exit as well as
during stack unwinding. The destructor is noexcept, so the callback
must not throw; an escaping exception calls std::terminate. Use the
`SGL_DEFERRED` macro instead of creating instances directly.)doc";

static const char *mkd_doc_sgl_Deferred_Deferred = R"doc()doc";

static const char *mkd_doc_sgl_Deferred_Deferred_2 = R"doc()doc";

static const char *mkd_doc_sgl_Deferred_Deferred_3 = R"doc()doc";

static const char *mkd_doc_sgl_Deferred_m_callback = R"doc()doc";

static const char *mkd_doc_sgl_Deferred_operator_assign = R"doc()doc";

static const char *mkd_doc_sgl_Deferred_operator_assign_2 = R"doc()doc";

static const char *mkd_doc_sgl_DepthStencilDesc = R"doc()doc";

static const char *mkd_doc_sgl_DepthStencilDesc_back_face = R"doc()doc";

static const char *mkd_doc_sgl_DepthStencilDesc_depth_func = R"doc()doc";

static const char *mkd_doc_sgl_DepthStencilDesc_depth_test_enable = R"doc()doc";

static const char *mkd_doc_sgl_DepthStencilDesc_depth_write_enable = R"doc()doc";

static const char *mkd_doc_sgl_DepthStencilDesc_format = R"doc()doc";

static const char *mkd_doc_sgl_DepthStencilDesc_front_face = R"doc()doc";

static const char *mkd_doc_sgl_DepthStencilDesc_stencil_enable = R"doc()doc";

static const char *mkd_doc_sgl_DepthStencilDesc_stencil_read_mask = R"doc()doc";

static const char *mkd_doc_sgl_DepthStencilDesc_stencil_write_mask = R"doc()doc";

static const char *mkd_doc_sgl_DepthStencilOpDesc = R"doc()doc";

static const char *mkd_doc_sgl_DepthStencilOpDesc_stencil_depth_fail_op = R"doc()doc";

static const char *mkd_doc_sgl_DepthStencilOpDesc_stencil_fail_op = R"doc()doc";

static const char *mkd_doc_sgl_DepthStencilOpDesc_stencil_func = R"doc()doc";

static const char *mkd_doc_sgl_DepthStencilOpDesc_stencil_pass_op = R"doc()doc";

static const char *mkd_doc_sgl_DescriptorHandle = R"doc()doc";

static const char *mkd_doc_sgl_DescriptorHandleType = R"doc()doc";

static const char *mkd_doc_sgl_DescriptorHandleType_acceleration_structure = R"doc()doc";

static const char *mkd_doc_sgl_DescriptorHandleType_buffer = R"doc()doc";

static const char *mkd_doc_sgl_DescriptorHandleType_combined_texture_sampler = R"doc()doc";

static const char *mkd_doc_sgl_DescriptorHandleType_info = R"doc()doc";

static const char *mkd_doc_sgl_DescriptorHandleType_rw_buffer = R"doc()doc";

static const char *mkd_doc_sgl_DescriptorHandleType_rw_texture = R"doc()doc";

static const char *mkd_doc_sgl_DescriptorHandleType_sampler = R"doc()doc";

static const char *mkd_doc_sgl_DescriptorHandleType_texture = R"doc()doc";

static const char *mkd_doc_sgl_DescriptorHandleType_undefined = R"doc()doc";

static const char *mkd_doc_sgl_DescriptorHandle_DescriptorHandle = R"doc()doc";

static const char *mkd_doc_sgl_DescriptorHandle_DescriptorHandle_2 = R"doc()doc";

static const char *mkd_doc_sgl_DescriptorHandle_is_valid = R"doc()doc";

static const char *mkd_doc_sgl_DescriptorHandle_operator_bool = R"doc()doc";

static const char *mkd_doc_sgl_DescriptorHandle_to_string = R"doc()doc";

static const char *mkd_doc_sgl_DescriptorHandle_type = R"doc()doc";

static const char *mkd_doc_sgl_DescriptorHandle_value = R"doc()doc";

static const char *mkd_doc_sgl_DescriptorHandle_write_to_cursor = R"doc(Write a bindless descriptor handle to a shader cursor.)doc";

static const char *mkd_doc_sgl_DescriptorHandle_write_to_cursor_2 = R"doc(Write a bindless descriptor handle value into buffer cursor storage.)doc";

static const char *mkd_doc_sgl_Device = R"doc()doc";

static const char *mkd_doc_sgl_DeviceChild = R"doc()doc";

static const char *mkd_doc_sgl_DeviceChild_DeviceChild = R"doc()doc";

static const char *mkd_doc_sgl_DeviceChild_MemoryUsage = R"doc()doc";

static const char *mkd_doc_sgl_DeviceChild_MemoryUsage_device = R"doc(The amount of memory in bytes used on the device.)doc";

static const char *mkd_doc_sgl_DeviceChild_MemoryUsage_host = R"doc(The amount of memory in bytes used on the host.)doc";

static const char *mkd_doc_sgl_DeviceChild_class_name = R"doc()doc";

static const char *mkd_doc_sgl_DeviceChild_device = R"doc()doc";

static const char *mkd_doc_sgl_DeviceChild_m_device = R"doc()doc";

static const char *mkd_doc_sgl_DeviceChild_memory_usage = R"doc(The memory usage by this resource.)doc";

static const char *mkd_doc_sgl_DeviceChild_release_rhi_resources =
R"doc(Release all underlying slang-rhi resources. This is used as a
workaround during shutdown, to ensure all resources are released when
slangpy fails to clean up properly due to reference cycles introduced
in Python.

)doc";

static const char *mkd_doc_sgl_DeviceDesc = R"doc()doc";

static const char *mkd_doc_sgl_DeviceDesc_adapter_luid = R"doc(Adapter LUID to select adapter on which the device will be created.)doc";

static const char *mkd_doc_sgl_DeviceDesc_additional_vulkan_device_extensions =
R"doc(Additional Vulkan device extensions to enable when SGL creates the
Vulkan device.)doc";

static const char *mkd_doc_sgl_DeviceDesc_additional_vulkan_instance_extensions =
R"doc(Additional Vulkan instance extensions to enable when SGL creates the
Vulkan instance.)doc";

static const char *mkd_doc_sgl_DeviceDesc_bindless_options = R"doc()doc";

static const char *mkd_doc_sgl_DeviceDesc_compiler_options = R"doc(Compiler options (used for default slang session).)doc";

static const char *mkd_doc_sgl_DeviceDesc_debug_layers_log_level = R"doc(Debug layers log level (only applicable if debug layers are enabled).)doc";

static const char *mkd_doc_sgl_DeviceDesc_enable_aftermath = R"doc(Enable NVIDIA Aftermath.)doc";

static const char *mkd_doc_sgl_DeviceDesc_enable_compilation_reports = R"doc(Enable compilation reports.)doc";

static const char *mkd_doc_sgl_DeviceDesc_enable_cuda_interop = R"doc(Enable CUDA interoperability.)doc";

static const char *mkd_doc_sgl_DeviceDesc_enable_cuda_launch_from_gfx =
R"doc(Enable launching CUDA kernels from inside graphics command buffers
(Vulkan only, via VK_NVX_binary_import + VK_NVX_image_view_handle). On
by default. Set to false if the application doesn't need
vkCmdCuLaunchKernelNVX; enabling these extensions has been observed to
interfere with concurrent cuDNN usage on some driver/GPU pairs.)doc";

static const char *mkd_doc_sgl_DeviceDesc_enable_debug_layers = R"doc(Enable debug layers.)doc";

static const char *mkd_doc_sgl_DeviceDesc_enable_hot_reload =
R"doc(Enable automatic shader reload in response to file changes.
Note: Currently windows and linux only.)doc";

static const char *mkd_doc_sgl_DeviceDesc_enable_print = R"doc(Enable device side printing (adds performance overhead).)doc";

static const char *mkd_doc_sgl_DeviceDesc_enable_ray_tracing =
R"doc(Enable Vulkan ray tracing extensions (acceleration_structure,
ray_tracing_pipeline, ray_query, ray_tracing_position_fetch, plus NV
variants). On by default. Set to false if the application doesn't use
ray tracing; enabling these extensions has been observed to interfere
with concurrent cuDNN usage on some driver/GPU pairs.)doc";

static const char *mkd_doc_sgl_DeviceDesc_enable_ray_tracing_validation = R"doc(Enable ray-tracing validation.)doc";

static const char *mkd_doc_sgl_DeviceDesc_enable_rhi_validation = R"doc(Enable RHI validation layer.)doc";

static const char *mkd_doc_sgl_DeviceDesc_existing_device_handles =
R"doc(Native device handles for initializing with externally created device.
For D3D12, the first handle is the ID3D12Device. For Vulkan, the
handles are the VkInstance, VkPhysicalDevice and VkDevice. Importing a
VkDevice is not supported, so leave the third handle empty: a new
VkDevice is then created on the given instance and physical device.
Its resources cannot be used by other VkDevices. For CUDA, the handles
are a CUdevice and/or CUcontext. When using CUDA interop on a non-CUDA
device, a CUdevice or CUcontext handle selects the CUDA device or
context to use for interop.)doc";

static const char *mkd_doc_sgl_DeviceDesc_label = R"doc(Debug label)doc";

static const char *mkd_doc_sgl_DeviceDesc_module_cache_path =
R"doc(Path to the module cache directory (optional). If a relative path is
used, the cache is stored in the application data directory.)doc";

static const char *mkd_doc_sgl_DeviceDesc_pipeline_compilation_mode =
R"doc(Control the default pipeline compilation policy and resolution of
deferred pipelines.)doc";

static const char *mkd_doc_sgl_DeviceDesc_prefetch_modules =
R"doc(Slang modules to load on a background thread while the application
does other work after device creation. Equivalent to calling
Device::prefetch_module for each module right after creating the
device.)doc";

static const char *mkd_doc_sgl_DeviceDesc_rhi_validation_log_level =
R"doc(RHI validation layer log level (only applicable if RHI validation is
enabled).)doc";

static const char *mkd_doc_sgl_DeviceDesc_shader_cache_path =
R"doc(Path to the shader and pipeline cache directory (optional). If a
relative path is used, the cache is stored in the application data
directory.)doc";

static const char *mkd_doc_sgl_DeviceDesc_shader_cache_size =
R"doc(Maximum size of the persistent cache used to cache both shaders and
pipelines.)doc";

static const char *mkd_doc_sgl_DeviceDesc_type = R"doc(The type of the device.)doc";

static const char *mkd_doc_sgl_DeviceInfo = R"doc()doc";

static const char *mkd_doc_sgl_DeviceInfo_adapter_luid = R"doc(The logically unique identifier of the graphics adapter.)doc";

static const char *mkd_doc_sgl_DeviceInfo_adapter_name = R"doc(The name of the graphics adapter.)doc";

static const char *mkd_doc_sgl_DeviceInfo_api_name = R"doc(The name of the graphics API being used by this device.)doc";

static const char *mkd_doc_sgl_DeviceInfo_limits = R"doc(Limits of the device.)doc";

static const char *mkd_doc_sgl_DeviceInfo_optix_version =
R"doc(The version of OptiX used by the device (0 if OptiX is not supported).
The format matches the OPTIX_VERSION macro, e.g. 90000 for version
9.0.0.)doc";

static const char *mkd_doc_sgl_DeviceInfo_timestamp_frequency =
R"doc(The frequency of the timestamp counter. To resolve a timestamp to
seconds, divide by this value.)doc";

static const char *mkd_doc_sgl_DeviceInfo_type = R"doc(The type of the device.)doc";

static const char *mkd_doc_sgl_DeviceLimits = R"doc()doc";

static const char *mkd_doc_sgl_DeviceLimits_max_compute_dispatch_thread_groups = R"doc(Maximum number of thread groups per dimension in a single dispatch.)doc";

static const char *mkd_doc_sgl_DeviceLimits_max_compute_thread_group_size = R"doc(Maximum dimensions of a thread group.)doc";

static const char *mkd_doc_sgl_DeviceLimits_max_compute_threads_per_group = R"doc(Maximum number of threads per thread group.)doc";

static const char *mkd_doc_sgl_DeviceLimits_max_entry_point_uniform_size =
R"doc(Maximum size in bytes of inline-uniform data for entry-point
parameters. On Vulkan this corresponds to push constant size (minimum
128 bytes). On D3D12 this corresponds to root constant space (~256
bytes). On CUDA this corresponds to the kernel parameter block (~4096
bytes).)doc";

static const char *mkd_doc_sgl_DeviceLimits_max_framebuffer_dimensions = R"doc(Maximum framebuffer dimensions.)doc";

static const char *mkd_doc_sgl_DeviceLimits_max_shader_visible_samplers = R"doc(Maximum samplers visible in a shader stage.)doc";

static const char *mkd_doc_sgl_DeviceLimits_max_texture_dimension_1d = R"doc(Maximum dimension for 1D textures.)doc";

static const char *mkd_doc_sgl_DeviceLimits_max_texture_dimension_2d = R"doc(Maximum dimensions for 2D textures.)doc";

static const char *mkd_doc_sgl_DeviceLimits_max_texture_dimension_3d = R"doc(Maximum dimensions for 3D textures.)doc";

static const char *mkd_doc_sgl_DeviceLimits_max_texture_dimension_cube = R"doc(Maximum dimensions for cube textures.)doc";

static const char *mkd_doc_sgl_DeviceLimits_max_texture_layers = R"doc(Maximum number of texture layers.)doc";

static const char *mkd_doc_sgl_DeviceLimits_max_vertex_input_element_offset = R"doc(Maximum offset of a vertex input element in the vertex stream.)doc";

static const char *mkd_doc_sgl_DeviceLimits_max_vertex_input_elements = R"doc(Maximum number of vertex input elements in a graphics pipeline.)doc";

static const char *mkd_doc_sgl_DeviceLimits_max_vertex_stream_stride = R"doc(Maximum stride of a vertex stream.)doc";

static const char *mkd_doc_sgl_DeviceLimits_max_vertex_streams = R"doc(Maximum number of vertex streams in a graphics pipeline.)doc";

static const char *mkd_doc_sgl_DeviceLimits_max_viewport_dimensions = R"doc(Maximum viewport dimensions.)doc";

static const char *mkd_doc_sgl_DeviceLimits_max_viewports = R"doc(Maximum number of viewports per pipeline.)doc";

static const char *mkd_doc_sgl_DeviceLimits_max_wave_size =
R"doc(Maximum number of lanes in a wave/subgroup/warp. 0 if the size is
unknown or not applicable.)doc";

static const char *mkd_doc_sgl_DeviceLimits_min_wave_size =
R"doc(Minimum number of lanes in a wave/subgroup/warp. 0 if the size is
unknown or not applicable.)doc";

static const char *mkd_doc_sgl_DeviceScope =
R"doc(RAII scope that pushes a device on construction and pops it on
destruction.

The device stack must not be externally mutated (push/pop) while a
DeviceScope is active; doing so may cause the destructor to pop the
wrong device. In debug builds an assertion checks LIFO ordering.

Usage:
```
{
    DeviceScope scope(device);
    auto buf = create_buffer(desc);
}
```)doc";

static const char *mkd_doc_sgl_DeviceScope_DeviceScope = R"doc()doc";

static const char *mkd_doc_sgl_DeviceScope_DeviceScope_2 = R"doc()doc";

static const char *mkd_doc_sgl_DeviceScope_DeviceScope_3 = R"doc()doc";

static const char *mkd_doc_sgl_DeviceScope_m_active = R"doc()doc";

static const char *mkd_doc_sgl_DeviceScope_m_device = R"doc()doc";

static const char *mkd_doc_sgl_DeviceScope_operator_assign = R"doc()doc";

static const char *mkd_doc_sgl_DeviceScope_operator_assign_2 = R"doc()doc";

static const char *mkd_doc_sgl_DeviceType = R"doc()doc";

static const char *mkd_doc_sgl_DeviceType_automatic = R"doc()doc";

static const char *mkd_doc_sgl_DeviceType_cpu = R"doc()doc";

static const char *mkd_doc_sgl_DeviceType_cuda = R"doc()doc";

static const char *mkd_doc_sgl_DeviceType_d3d12 = R"doc()doc";

static const char *mkd_doc_sgl_DeviceType_info = R"doc()doc";

static const char *mkd_doc_sgl_DeviceType_metal = R"doc()doc";

static const char *mkd_doc_sgl_DeviceType_vulkan = R"doc()doc";

static const char *mkd_doc_sgl_DeviceType_wgpu = R"doc()doc";

static const char *mkd_doc_sgl_Device_Device = R"doc()doc";

static const char *mkd_doc_sgl_Device_State = R"doc()doc";

static const char *mkd_doc_sgl_Device_State_closed = R"doc()doc";

static const char *mkd_doc_sgl_Device_State_initializing = R"doc()doc";

static const char *mkd_doc_sgl_Device_State_ready = R"doc()doc";

static const char *mkd_doc_sgl_Device_allocate_callback_id = R"doc()doc";

static const char *mkd_doc_sgl_Device_allocate_command_recording_id = R"doc()doc";

static const char *mkd_doc_sgl_Device_begin_retain_command_buffers =
R"doc(Start keeping every command buffer submitted to this device alive.

Until the matching call to ``end_retain_command_buffers,`` the device
holds a reference to each command buffer passed to
``submit_command_buffers.`` Calls may be nested; a command buffer
submitted in an inner scope is also retained by the enclosing scopes.

This exists for work that is recorded for later execution, with no
completion the device can track. The case in mind is a submission to a
CUDA stream that is being captured into a CUDA
graph: the graph's nodes point into the command buffers' memory, so
       they must outlive the graph.

)doc";

static const char *mkd_doc_sgl_Device_blitter = R"doc()doc";

static const char *mkd_doc_sgl_Device_builtin_layout = R"doc(Return the cached reflection layout for the built-in support module.)doc";

static const char *mkd_doc_sgl_Device_cache_writer = R"doc()doc";

static const char *mkd_doc_sgl_Device_capabilities = R"doc(List of capabilities reported by the device backend.)doc";

static const char *mkd_doc_sgl_Device_class_name = R"doc()doc";

static const char *mkd_doc_sgl_Device_close =
R"doc(Close the device.

This function should be called before the device is released. It waits
for all pending work to be completed and releases internal resources,
removing all cyclic references that might prevent the device from
being destroyed. After closing the device, no new resources must be
created and no new work must be submitted. All close callbacks and
cleanup run even if a callback throws. The first error is rethrown
after cleanup. Reentrant and repeated close calls are no-ops.

Note:
    The Python extension will automatically close all open devices
    when the interpreter is terminated through an `atexit` handler. If
    a device is to be destroyed at runtime, it must be closed
    explicitly.

)doc";

static const char *mkd_doc_sgl_Device_close_all_devices = R"doc(Close all open devices.)doc";

static const char *mkd_doc_sgl_Device_compose_modules = R"doc(Compose multiple slang modules into one.)doc";

static const char *mkd_doc_sgl_Device_convert_coop_vec_matrices = R"doc(Convert multiple cooperative vector matrices between formats.)doc";

static const char *mkd_doc_sgl_Device_convert_coop_vec_matrix = R"doc(Convert a single cooperative vector matrix between formats.)doc";

static const char *mkd_doc_sgl_Device_create =
R"doc(Create and initialize a device. Failed initialization releases all
acquired resources.

)doc";

static const char *mkd_doc_sgl_Device_create_acceleration_structure = R"doc(Create a new acceleration structure.)doc";

static const char *mkd_doc_sgl_Device_create_acceleration_structure_instance_list = R"doc(Create a new acceleration structure instance list.)doc";

static const char *mkd_doc_sgl_Device_create_buffer =
R"doc(Create a new buffer.

Args:
    size: Buffer size in bytes.
    element_count: Buffer size in number of struct elements. Can be
                   used instead of ``size.``
    struct_size: Struct size in bytes.
    resource_type_layout: Resource type layout of the buffer. Can be
                          used instead of ``struct_size`` to specify
                          the size of the struct.
    format: Buffer format. Used when creating typed buffer views.
    initial_state: Initial resource state.
    usage: Resource usage flags.
    memory_type: Memory type.
    label: Debug label.
    data: Initial data to upload to the buffer.
    data_size: Size of the initial data in bytes.

Returns:
    New buffer object.

)doc";

static const char *mkd_doc_sgl_Device_create_buffer_from_native_handle =
R"doc(Create a new buffer wrapping an existing native buffer without
copying.

The expected handle type depends on the device type: ``D3D12Resource``
on D3D12, ``VkBuffer`` on Vulkan, ``MTLBuffer`` on Metal,
``CUdeviceptr`` on CUDA and ``WGPUBuffer`` on WGPU.

Args:
    desc: Buffer description. The size must not exceed the native
          allocation.
    handle: Native buffer handle to wrap.

Returns:
    New buffer object.

)doc";

static const char *mkd_doc_sgl_Device_create_buffer_view = R"doc(Create a new buffer view.)doc";

static const char *mkd_doc_sgl_Device_create_command_encoder = R"doc(Create a command encoder.)doc";

static const char *mkd_doc_sgl_Device_create_compute_kernel = R"doc(Create a compute kernel.)doc";

static const char *mkd_doc_sgl_Device_create_compute_pipeline = R"doc(Create a compute pipeline.)doc";

static const char *mkd_doc_sgl_Device_create_coop_vec_matrix_desc = R"doc(Create a cooperative vector matrix descriptor.)doc";

static const char *mkd_doc_sgl_Device_create_fence =
R"doc(Create a new fence.

Args:
    initial_value: Initial fence value.
    shared: Create a shared fence.

Returns:
    New fence object.

)doc";

static const char *mkd_doc_sgl_Device_create_input_layout =
R"doc(Create a new input layout.

Args:
    input_elements: List of input elements (see InputElementDesc for
                    details).
    vertex_streams: List of vertex streams (see VertexStreamDesc for
                    details).

Returns:
    New input layout object.

)doc";

static const char *mkd_doc_sgl_Device_create_micromap = R"doc(Create a new micromap.)doc";

static const char *mkd_doc_sgl_Device_create_query_pool =
R"doc(Create a new query pool.

Args:
    type: Query type.
    count: Number of queries in the pool.

Returns:
    New query pool object.

)doc";

static const char *mkd_doc_sgl_Device_create_ray_tracing_pipeline = R"doc(Create a ray tracing pipeline.)doc";

static const char *mkd_doc_sgl_Device_create_render_pipeline = R"doc(Create a render pipeline.)doc";

static const char *mkd_doc_sgl_Device_create_root_shader_object = R"doc(Create a root shader object for a shader program.)doc";

static const char *mkd_doc_sgl_Device_create_sampler =
R"doc(Create a new sampler.

Args:
    min_filter: Minification filter.
    mag_filter: Magnification filter.
    mip_filter: Mip-map filter.
    reduction_op: Reduction operation.
    address_u: Texture addressing mode for the U coordinate.
    address_v: Texture addressing mode for the V coordinate.
    address_w: Texture addressing mode for the W coordinate.
    mip_lod_bias: Mip-map LOD bias.
    max_anisotropy: Maximum anisotropy.
    comparison_func: Comparison function.
    border_color: Border color.
    min_lod: Minimum LOD level.
    max_lod: Maximum LOD level.
    label: Debug label.

Returns:
    New sampler object.

)doc";

static const char *mkd_doc_sgl_Device_create_shader_object =
R"doc(Create a shader object from a type layout. For a reflected parameter
block, pass the field's type layout, including the container, so the
backend can select the block's storage layout.

)doc";

static const char *mkd_doc_sgl_Device_create_shader_object_2 = R"doc(Create a shader object from a reflection cursor.)doc";

static const char *mkd_doc_sgl_Device_create_shader_table = R"doc(Create a new shader table.)doc";

static const char *mkd_doc_sgl_Device_create_slang_session =
R"doc(Create a new slang session.

Args:
    compiler_options: Compiler options (see SlangCompilerOptions for
                      details).

Returns:
    New slang session object.

)doc";

static const char *mkd_doc_sgl_Device_create_surface =
R"doc(Create a new surface.

Args:
    window: Window to create the surface for.

Returns:
    New surface object.

)doc";

static const char *mkd_doc_sgl_Device_create_surface_2 =
R"doc(Create a new surface.

Args:
    window_handle: Native window handle to create the surface for.

Returns:
    New surface object.

)doc";

static const char *mkd_doc_sgl_Device_create_texture =
R"doc(Create a new texture.

Args:
    type: Texture type.
    format: Texture format.
    width: Width in pixels.
    height: Height in pixels.
    depth: Depth in pixels.
    array_length: Array length.
    mip_count: Mip level count. Number of mip levels (ALL_MIPS for all
               mip levels).
    sample_count: Number of samples for multisampled textures.
    quality: Quality level for multisampled textures.
    usage: Resource usage.
    memory_type: Memory type.
    label: Debug label.
    data: Initial data.

Returns:
    New texture object.

)doc";

static const char *mkd_doc_sgl_Device_create_texture_from_resource = R"doc(Create a texture from an existing RHI resource.)doc";

static const char *mkd_doc_sgl_Device_create_texture_view = R"doc(Create a new texture view.)doc";

static const char *mkd_doc_sgl_Device_cuda_device = R"doc()doc";

static const char *mkd_doc_sgl_Device_debug_logger = R"doc()doc";

static const char *mkd_doc_sgl_Device_debug_printer = R"doc()doc";

static const char *mkd_doc_sgl_Device_desc = R"doc()doc";

static const char *mkd_doc_sgl_Device_enable_agility_sdk =
R"doc(Try to enable D3D12 Agility SDK at runtime.
Note: This must be called before creating a device to have any effect.

Prefer adding SGL_EXPORT_AGILITY_SDK to the main translation unit of
executables to tag the application binary to load the D3D12 Agility
SDK.

When using sgl through as a Python extension tagging the main
application (Python interpreter) is not possible. The alternative is
to use the D3D12SDKConfiguration API introduced in Windows SDK 20348.
This however requires "Developer Mode" to be enabled and the executed
Python interpreter to be stored on the same drive as the sgl library.

Returns:
    Return true if D3D12 Agility SDK was successfully enabled.

)doc";

static const char *mkd_doc_sgl_Device_end_retain_command_buffers =
R"doc(Stop the innermost retain scope started with
``begin_retain_command_buffers.``

Returns:
    The command buffers submitted since the matching begin call, in
    submission order. The caller now owns the references the device
    was holding for this scope.

)doc";

static const char *mkd_doc_sgl_Device_enumerate_adapters = R"doc(Enumerates all available adapters of a given device type.)doc";

static const char *mkd_doc_sgl_Device_features = R"doc(List of features supported by the device.)doc";

static const char *mkd_doc_sgl_Device_flush_print = R"doc(Block and flush all shader side debug print output.)doc";

static const char *mkd_doc_sgl_Device_flush_print_to_string = R"doc(Block and flush all shader side debug print output to a string.)doc";

static const char *mkd_doc_sgl_Device_get_acceleration_structure_sizes =
R"doc(Query the device for buffer sizes required for acceleration structure
builds.

Args:
    desc: Acceleration structure build description.

Returns:
    Acceleration structure sizes.

)doc";

static const char *mkd_doc_sgl_Device_get_cluster_operation_sizes = R"doc(Query the device for buffer sizes required for a cluster operation.)doc";

static const char *mkd_doc_sgl_Device_get_coop_vec_matrix_size = R"doc(Get the size of a cooperative vector matrix in bytes.)doc";

static const char *mkd_doc_sgl_Device_get_created_devices = R"doc(Lists all created devices)doc";

static const char *mkd_doc_sgl_Device_get_format_support = R"doc(Returns the supported resource states for a given format.)doc";

static const char *mkd_doc_sgl_Device_get_micromap_sizes = R"doc(Query the device for buffer sizes required for a micromap build.)doc";

static const char *mkd_doc_sgl_Device_get_native_command_queue_handle =
R"doc(Returns the native API handle for the command queue:
- D3D12: ID3D12CommandQueue* - Vulkan: VkQueue (Vulkan)

)doc";

static const char *mkd_doc_sgl_Device_get_timestamp_calibration =
R"doc(Get timestamp calibration data for a queue.

This can be used to synchronize CPU and GPU timestamps, which is
necessary for accurate profiling and debugging.

Args:
    queue: Command queue to get timestamp calibration data for.

Returns:
    Timestamp calibration data

)doc";

static const char *mkd_doc_sgl_Device_global_session =
R"doc(Slang global session shared by all slang sessions of the device. Ends
prefetching (see prefetch_module).

)doc";

static const char *mkd_doc_sgl_Device_has_capability = R"doc(Check if the device supports a given capability.)doc";

static const char *mkd_doc_sgl_Device_has_feature = R"doc(Check if the device supports a given feature.)doc";

static const char *mkd_doc_sgl_Device_hot_reload = R"doc()doc";

static const char *mkd_doc_sgl_Device_info = R"doc(Device information.)doc";

static const char *mkd_doc_sgl_Device_init = R"doc()doc";

static const char *mkd_doc_sgl_Device_is_closed = R"doc(Check if the device is closed.)doc";

static const char *mkd_doc_sgl_Device_is_prefetching = R"doc(True while module prefetching is possible (see prefetch_module).)doc";

static const char *mkd_doc_sgl_Device_is_retaining_command_buffers =
R"doc(True if a retain scope started with ``begin_retain_command_buffers``
is open.

)doc";

static const char *mkd_doc_sgl_Device_is_submit_finished =
R"doc(Check if a submission is finished executing.

Args:
    id: Submission ID.

Returns:
    True if the submission is finished executing.

)doc";

static const char *mkd_doc_sgl_Device_link_program = R"doc(Link modules and entry points into a shader program.)doc";

static const char *mkd_doc_sgl_Device_load_module =
R"doc(Load a slang module by name. Returns the existing module if
load_module already loaded the same name and that module is still
alive.

)doc";

static const char *mkd_doc_sgl_Device_load_module_from_source =
R"doc(Load a slang module from source code. Returns the existing module if
load_module_from_source already loaded the same name, source and path
and that module is still alive.

)doc";

static const char *mkd_doc_sgl_Device_load_program = R"doc(Load a module and link a shader program in one step.)doc";

static const char *mkd_doc_sgl_Device_m_blitter = R"doc()doc";

static const char *mkd_doc_sgl_Device_m_builtin_layout = R"doc()doc";

static const char *mkd_doc_sgl_Device_m_cache_writer = R"doc()doc";

static const char *mkd_doc_sgl_Device_m_capabilities = R"doc()doc";

static const char *mkd_doc_sgl_Device_m_command_recording_discarded_callbacks = R"doc()doc";

static const char *mkd_doc_sgl_Device_m_command_recording_submitted_callbacks = R"doc()doc";

static const char *mkd_doc_sgl_Device_m_cuda_device = R"doc()doc";

static const char *mkd_doc_sgl_Device_m_cuda_semaphore =
R"doc(CUDA import of the global fence. CUDA only waits on it (device ->
CUDA).)doc";

static const char *mkd_doc_sgl_Device_m_cuda_to_device_fence =
R"doc(Shared fence signaled only by CUDA and waited on by the graphics queue
(CUDA -> device).)doc";

static const char *mkd_doc_sgl_Device_m_cuda_to_device_semaphore = R"doc(CUDA import of m_cuda_to_device_fence.)doc";

static const char *mkd_doc_sgl_Device_m_debug_logger = R"doc()doc";

static const char *mkd_doc_sgl_Device_m_debug_printer = R"doc()doc";

static const char *mkd_doc_sgl_Device_m_desc = R"doc()doc";

static const char *mkd_doc_sgl_Device_m_device_children = R"doc()doc";

static const char *mkd_doc_sgl_Device_m_device_children_mutex = R"doc()doc";

static const char *mkd_doc_sgl_Device_m_device_close_callbacks = R"doc()doc";

static const char *mkd_doc_sgl_Device_m_features = R"doc()doc";

static const char *mkd_doc_sgl_Device_m_global_fence = R"doc()doc";

static const char *mkd_doc_sgl_Device_m_global_session = R"doc()doc";

static const char *mkd_doc_sgl_Device_m_hot_reload = R"doc()doc";

static const char *mkd_doc_sgl_Device_m_info = R"doc()doc";

static const char *mkd_doc_sgl_Device_m_module_cache_path = R"doc()doc";

static const char *mkd_doc_sgl_Device_m_next_callback_id = R"doc()doc";

static const char *mkd_doc_sgl_Device_m_nvrtc_supported_architectures = R"doc()doc";

static const char *mkd_doc_sgl_Device_m_persistent_cache = R"doc()doc";

static const char *mkd_doc_sgl_Device_m_retained_command_buffers =
R"doc(One list per open retain scope (see begin_retain_command_buffers),
innermost last.)doc";

static const char *mkd_doc_sgl_Device_m_rhi_device = R"doc()doc";

static const char *mkd_doc_sgl_Device_m_rhi_graphics_queue = R"doc()doc";

static const char *mkd_doc_sgl_Device_m_shader_cache_path = R"doc()doc";

static const char *mkd_doc_sgl_Device_m_shader_hot_reload_callbacks = R"doc()doc";

static const char *mkd_doc_sgl_Device_m_slang_capabilities = R"doc()doc";

static const char *mkd_doc_sgl_Device_m_slang_session = R"doc()doc";

static const char *mkd_doc_sgl_Device_m_state = R"doc()doc";

static const char *mkd_doc_sgl_Device_m_supports_cuda_interop = R"doc()doc";

static const char *mkd_doc_sgl_Device_native_handles = R"doc(Get the native device handles.)doc";

static const char *mkd_doc_sgl_Device_notify_command_recording_discarded = R"doc()doc";

static const char *mkd_doc_sgl_Device_notify_command_recording_submitted = R"doc()doc";

static const char *mkd_doc_sgl_Device_nvrtc_supported_architectures = R"doc()doc";

static const char *mkd_doc_sgl_Device_on_hot_reload = R"doc(Called by hot reload system after reload occurs, to trigger the hooks.)doc";

static const char *mkd_doc_sgl_Device_pop_cuda_context =
R"doc(Pop the CUDA context from the current thread's context stack. For non-
CUDA devices, this is a no-op.

)doc";

static const char *mkd_doc_sgl_Device_prefetch_module =
R"doc(Load a slang module on a background thread, so that a later
load_module of the same module is fast.

The device's default slang session loads prefetched modules on a
background thread. This only works until the session is first used:
the first call that loads a module, links a program or accesses the
Slang session waits for the background thread and ends prefetching.
Creating another slang session also ends it, as all sessions share the
device's Slang global session. Later prefetch requests are ignored
with a warning. Typical use is to prefetch the modules an application
needs right after creating the device, and do other startup work
(scene loading etc.) before using them.

Prefetching is a hint: errors are reported by the later load_module,
not here. See SlangSession::prefetch_module.

)doc";

static const char *mkd_doc_sgl_Device_prefetch_module_from_source =
R"doc(Load a slang module from source on a background thread. Same rules as
prefetch_module.

)doc";

static const char *mkd_doc_sgl_Device_publish = R"doc()doc";

static const char *mkd_doc_sgl_Device_push_cuda_context =
R"doc(Push the device's CUDA context onto the current thread's context
stack. Must be paired with pop_cuda_context(). For non-CUDA devices,
this is a no-op.

)doc";

static const char *mkd_doc_sgl_Device_read_buffer_data =
R"doc(Read buffer data to host memory.

Args:
    buffer: Buffer to read from.
    data: Data to buffer to read to.
    size: Size of the data in bytes.
    offset: Offset in the buffer to read from.

Note:
    This will wait until the data is copied back to host memory.

)doc";

static const char *mkd_doc_sgl_Device_read_texture_data =
R"doc(Read texture data to host memory.

Args:
    texture: Texture to read from.
    layer: Layer index.
    mip: Mip level.

Returns:
    Subresource data in host memory.

Note:
    This will wait until the data is copied back to host memory.

)doc";

static const char *mkd_doc_sgl_Device_register_command_recording_discarded_callback =
R"doc(Register a callback to be called when a command recording is discarded
(not submitted). Called from command encoder/buffer destructors.
Callbacks must not throw: an escaping exception invokes
std::terminate, including for Python callbacks.

)doc";

static const char *mkd_doc_sgl_Device_register_command_recording_submitted_callback =
R"doc(Register a callback to be called when a command recording is
submitted.

)doc";

static const char *mkd_doc_sgl_Device_register_device_child = R"doc()doc";

static const char *mkd_doc_sgl_Device_register_device_close_callback = R"doc(Register a device close callback, called at start of device close.)doc";

static const char *mkd_doc_sgl_Device_register_shader_hot_reload_callback =
R"doc(Register a hot reload hook, called immediately after any module is
reloaded.

)doc";

static const char *mkd_doc_sgl_Device_release_all_rhi_resources =
R"doc(Release all slang-rhi resources from all devices. This is used as a
workaround during shutdown, to ensure all resources are released when
slangpy fails to clean up properly due to reference cycles introduced
in Python. This MUST NOT be called by the user!

)doc";

static const char *mkd_doc_sgl_Device_release_rhi_resources =
R"doc(Release all underlying slang-rhi resources. This is used as a
workaround during shutdown, to ensure all resources are released when
slangpy fails to clean up properly due to reference cycles introduced
in Python.

)doc";

static const char *mkd_doc_sgl_Device_reload_all_programs = R"doc(Reload all shader programs.)doc";

static const char *mkd_doc_sgl_Device_reload_builtin_layout = R"doc()doc";

static const char *mkd_doc_sgl_Device_report_heaps =
R"doc(Report status of internal heaps used by the device.

Returns:
    List of heap reports containing heap names and allocation
    information.

)doc";

static const char *mkd_doc_sgl_Device_report_live_objects =
R"doc(Report live objects in the rhi layer. This is useful for checking
clean shutdown with all resources released properly.

)doc";

static const char *mkd_doc_sgl_Device_rhi_device = R"doc()doc";

static const char *mkd_doc_sgl_Device_rhi_graphics_queue = R"doc()doc";

static const char *mkd_doc_sgl_Device_set_cuda_context_current =
R"doc(Set the device's CUDA context as current on this thread. For non-CUDA
devices, this is a no-op.

)doc";

static const char *mkd_doc_sgl_Device_shader_cache_stats = R"doc(Shader cache statistics.)doc";

static const char *mkd_doc_sgl_Device_shutdown = R"doc()doc";

static const char *mkd_doc_sgl_Device_slang_capabilities = R"doc()doc";

static const char *mkd_doc_sgl_Device_slang_session = R"doc(Default slang session.)doc";

static const char *mkd_doc_sgl_Device_submit_command_buffer =
R"doc(Submit a command buffer to the device.

The returned submission ID can be used to wait for the submission to
complete.

Args:
    command_buffer: Command buffer to submit.
    queue: Command queue to submit to.

Returns:
    Submission ID.

)doc";

static const char *mkd_doc_sgl_Device_submit_command_buffers =
R"doc(Submit a list of command buffers to the device.

The returned submission ID can be used to wait for the submission to
complete.

The wait fence values are optional. If not provided, the fence values
will be set to AUTO, which means waiting for the last signaled value.

The signal fence values are optional. If not provided, the fence
values will be set to AUTO, which means incrementing the last signaled
value by 1.     *

Args:
    command_buffers: List of command buffers to submit.
    wait_fences: List of fences to wait for before executing the
                 command buffers.
    wait_fence_values: List of fence values to wait for before
                       executing the command buffers.
    signal_fences: List of fences to signal after executing the
                   command buffers.
    signal_fence_values: List of fence values to signal after
                         executing the command buffers.
    queue: Command queue to submit to.
    cuda_stream: On none-CUDA backends, when interop is enabled, this
                 is the stream to sync with before/after submission
                 (assuming any resources are shared with CUDA) and use
                 for internal copies. If not specified, sync will
                 happen with the NULL (default) CUDA stream. On CUDA
                 backends, this is the CUDA stream to use for the
                 submission. If not specified, the default stream of
                 the command queue will be used, which for
                 CommandQueueType::graphics is the NULL stream. It is
                 an error to specify a stream for none-CUDA backends
                 that have interop disabled.

Returns:
    Submission ID.

)doc";

static const char *mkd_doc_sgl_Device_supports_cuda_interop = R"doc(True if the device supports CUDA interoperability.)doc";

static const char *mkd_doc_sgl_Device_sync_to_cuda =
R"doc(Synchronize CUDA -> device.

This signals a shared CUDA semaphore from the CUDA stream and then
waits for the signal on the command queue.

Args:
    cuda_stream: CUDA stream

)doc";

static const char *mkd_doc_sgl_Device_sync_to_device =
R"doc(Synchronize device -> CUDA.

This waits for a shared CUDA semaphore on the CUDA stream, making sure
all commands on the device have completed.

Args:
    cuda_stream: CUDA stream

)doc";

static const char *mkd_doc_sgl_Device_to_string = R"doc()doc";

static const char *mkd_doc_sgl_Device_type = R"doc(Type of the graphics API used by this device.)doc";

static const char *mkd_doc_sgl_Device_unregister_command_recording_discarded_callback = R"doc(Unregister a command recording discarded callback.)doc";

static const char *mkd_doc_sgl_Device_unregister_command_recording_submitted_callback = R"doc(Unregister a command recording submitted callback.)doc";

static const char *mkd_doc_sgl_Device_unregister_device_child = R"doc()doc";

static const char *mkd_doc_sgl_Device_unregister_device_close_callback = R"doc(Unregister a device close callback.)doc";

static const char *mkd_doc_sgl_Device_unregister_shader_hot_reload_callback = R"doc(Unregister a hot reload hook.)doc";

static const char *mkd_doc_sgl_Device_upload_buffer_data =
R"doc(Upload host memory to buffer.

Args:
    buffer: Buffer to write to.
    offset: Offset in the buffer to write to.
    size: Size of the data in bytes.
    data: Data to write.

)doc";

static const char *mkd_doc_sgl_Device_upload_texture_data =
R"doc(Upload host memory to texture.

Args:
    texture: Texture to write to.
    subresource: Subresource index.
    subresource_data: Subresource data.

)doc";

static const char *mkd_doc_sgl_Device_upload_texture_data_2 = R"doc()doc";

static const char *mkd_doc_sgl_Device_wait = R"doc(Wait for all device work to complete.)doc";

static const char *mkd_doc_sgl_Device_wait_for_idle =
R"doc(Wait for the command queue to be idle.

Args:
    queue: Command queue to wait for.

)doc";

static const char *mkd_doc_sgl_Device_wait_for_prefetch =
R"doc(Wait for prefetched modules to finish loading. Ends prefetching (see
prefetch_module).

)doc";

static const char *mkd_doc_sgl_Device_wait_for_submit =
R"doc(Wait for a submission to finish execution.

Args:
    id: Submission ID.

)doc";

static const char *mkd_doc_sgl_DrawArguments = R"doc()doc";

static const char *mkd_doc_sgl_DrawArguments_instance_count = R"doc()doc";

static const char *mkd_doc_sgl_DrawArguments_start_index_location = R"doc()doc";

static const char *mkd_doc_sgl_DrawArguments_start_instance_location = R"doc()doc";

static const char *mkd_doc_sgl_DrawArguments_start_vertex_location = R"doc()doc";

static const char *mkd_doc_sgl_DrawArguments_vertex_count = R"doc()doc";

static const char *mkd_doc_sgl_EOFException = R"doc()doc";

static const char *mkd_doc_sgl_EOFException_EOFException = R"doc()doc";

static const char *mkd_doc_sgl_EOFException_gcount = R"doc()doc";

static const char *mkd_doc_sgl_EOFException_m_gcount = R"doc()doc";

static const char *mkd_doc_sgl_EntryPointLayout = R"doc()doc";

static const char *mkd_doc_sgl_EntryPointLayoutParameterList = R"doc(EntryPointLayout lazy parameter list evaluation.)doc";

static const char *mkd_doc_sgl_EntryPointLayoutParameterList_EntryPointLayoutParameterList = R"doc()doc";

static const char *mkd_doc_sgl_EntryPointLayoutParameterList_evaluate = R"doc(Get a specific child.)doc";

static const char *mkd_doc_sgl_EntryPointLayoutParameterList_size = R"doc(Number of entries in list.)doc";

static const char *mkd_doc_sgl_EntryPointLayout_class_name = R"doc()doc";

static const char *mkd_doc_sgl_EntryPointLayout_compute_thread_group_size = R"doc()doc";

static const char *mkd_doc_sgl_EntryPointLayout_from_slang = R"doc()doc";

static const char *mkd_doc_sgl_EntryPointLayout_get_parameter_by_index = R"doc()doc";

static const char *mkd_doc_sgl_EntryPointLayout_name = R"doc()doc";

static const char *mkd_doc_sgl_EntryPointLayout_name_override = R"doc()doc";

static const char *mkd_doc_sgl_EntryPointLayout_parameter_count = R"doc()doc";

static const char *mkd_doc_sgl_EntryPointLayout_parameters = R"doc()doc";

static const char *mkd_doc_sgl_EntryPointLayout_stage = R"doc()doc";

static const char *mkd_doc_sgl_EntryPointLayout_to_string = R"doc()doc";

static const char *mkd_doc_sgl_EntryPointLayout_uses_any_sample_rate_input = R"doc()doc";

static const char *mkd_doc_sgl_ExceptionDiagnosticFlags = R"doc()doc";

static const char *mkd_doc_sgl_ExceptionDiagnosticFlags_break_debugger = R"doc(Break into debugger when throwing an exception.)doc";

static const char *mkd_doc_sgl_ExceptionDiagnosticFlags_log = R"doc(Log exception message.)doc";

static const char *mkd_doc_sgl_ExceptionDiagnosticFlags_none = R"doc()doc";

static const char *mkd_doc_sgl_ExecuteCallbackDesc = R"doc()doc";

static const char *mkd_doc_sgl_ExecuteCallbackDesc_callback = R"doc(Function to call when the callback command is recorded/executed.)doc";

static const char *mkd_doc_sgl_ExecuteCallbackDesc_release_user_object = R"doc()doc";

static const char *mkd_doc_sgl_ExecuteCallbackDesc_retain_user_object = R"doc()doc";

static const char *mkd_doc_sgl_ExecuteCallbackDesc_user_data = R"doc(Optional small user-data block copied into the command buffer.)doc";

static const char *mkd_doc_sgl_ExecuteCallbackDesc_user_data_size = R"doc()doc";

static const char *mkd_doc_sgl_ExecuteCallbackDesc_user_object =
R"doc(Optional object retained until the command buffer is reset or
destroyed.)doc";

static const char *mkd_doc_sgl_Feature = R"doc()doc";

static const char *mkd_doc_sgl_Feature_acceleration_structure = R"doc()doc";

static const char *mkd_doc_sgl_Feature_acceleration_structure_linear_swept_spheres = R"doc()doc";

static const char *mkd_doc_sgl_Feature_acceleration_structure_spheres = R"doc()doc";

static const char *mkd_doc_sgl_Feature_argument_buffer_tier2 = R"doc()doc";

static const char *mkd_doc_sgl_Feature_atomic_bfloat16 = R"doc()doc";

static const char *mkd_doc_sgl_Feature_atomic_float = R"doc()doc";

static const char *mkd_doc_sgl_Feature_atomic_half = R"doc()doc";

static const char *mkd_doc_sgl_Feature_atomic_int64 = R"doc()doc";

static const char *mkd_doc_sgl_Feature_barycentrics = R"doc()doc";

static const char *mkd_doc_sgl_Feature_bfloat16 = R"doc()doc";

static const char *mkd_doc_sgl_Feature_bindless = R"doc()doc";

static const char *mkd_doc_sgl_Feature_cluster_acceleration_structure = R"doc()doc";

static const char *mkd_doc_sgl_Feature_combined_texture_sampler = R"doc()doc";

static const char *mkd_doc_sgl_Feature_conservative_rasterization = R"doc()doc";

static const char *mkd_doc_sgl_Feature_conservative_rasterization1 = R"doc()doc";

static const char *mkd_doc_sgl_Feature_conservative_rasterization2 = R"doc()doc";

static const char *mkd_doc_sgl_Feature_conservative_rasterization3 = R"doc()doc";

static const char *mkd_doc_sgl_Feature_cooperative_matrix = R"doc()doc";

static const char *mkd_doc_sgl_Feature_cooperative_matrix2 = R"doc()doc";

static const char *mkd_doc_sgl_Feature_cooperative_matrix_block_loads = R"doc()doc";

static const char *mkd_doc_sgl_Feature_cooperative_matrix_conversions = R"doc()doc";

static const char *mkd_doc_sgl_Feature_cooperative_matrix_per_element_operations = R"doc()doc";

static const char *mkd_doc_sgl_Feature_cooperative_matrix_reductions = R"doc()doc";

static const char *mkd_doc_sgl_Feature_cooperative_matrix_tensor_addressing = R"doc()doc";

static const char *mkd_doc_sgl_Feature_cooperative_vector = R"doc()doc";

static const char *mkd_doc_sgl_Feature_count = R"doc()doc";

static const char *mkd_doc_sgl_Feature_custom_border_color = R"doc()doc";

static const char *mkd_doc_sgl_Feature_double = R"doc()doc";

static const char *mkd_doc_sgl_Feature_float8 = R"doc()doc";

static const char *mkd_doc_sgl_Feature_fragment_shading_rate = R"doc()doc";

static const char *mkd_doc_sgl_Feature_half = R"doc()doc";

static const char *mkd_doc_sgl_Feature_hardware_device = R"doc()doc";

static const char *mkd_doc_sgl_Feature_info = R"doc()doc";

static const char *mkd_doc_sgl_Feature_int16 = R"doc()doc";

static const char *mkd_doc_sgl_Feature_int64 = R"doc()doc";

static const char *mkd_doc_sgl_Feature_linear_algebra1 = R"doc()doc";

static const char *mkd_doc_sgl_Feature_mesh_shader = R"doc()doc";

static const char *mkd_doc_sgl_Feature_multi_view = R"doc()doc";

static const char *mkd_doc_sgl_Feature_opacity_micromap = R"doc()doc";

static const char *mkd_doc_sgl_Feature_parameter_block = R"doc()doc";

static const char *mkd_doc_sgl_Feature_pipeline_cache = R"doc()doc";

static const char *mkd_doc_sgl_Feature_pointer = R"doc()doc";

static const char *mkd_doc_sgl_Feature_programmable_sample_positions1 = R"doc()doc";

static const char *mkd_doc_sgl_Feature_programmable_sample_positions2 = R"doc()doc";

static const char *mkd_doc_sgl_Feature_rasterization = R"doc()doc";

static const char *mkd_doc_sgl_Feature_rasterizer_ordered_views = R"doc()doc";

static const char *mkd_doc_sgl_Feature_ray_query = R"doc()doc";

static const char *mkd_doc_sgl_Feature_ray_tracing = R"doc()doc";

static const char *mkd_doc_sgl_Feature_ray_tracing_motion_blur = R"doc()doc";

static const char *mkd_doc_sgl_Feature_ray_tracing_validation = R"doc()doc";

static const char *mkd_doc_sgl_Feature_realtime_clock = R"doc()doc";

static const char *mkd_doc_sgl_Feature_residency_set = R"doc()doc";

static const char *mkd_doc_sgl_Feature_resource_aliasing = R"doc()doc";

static const char *mkd_doc_sgl_Feature_resource_heaps = R"doc()doc";

static const char *mkd_doc_sgl_Feature_sampler_feedback = R"doc()doc";

static const char *mkd_doc_sgl_Feature_shader_abort = R"doc()doc";

static const char *mkd_doc_sgl_Feature_shader_execution_reordering = R"doc()doc";

static const char *mkd_doc_sgl_Feature_shader_resource_min_lod = R"doc()doc";

static const char *mkd_doc_sgl_Feature_sm_5_1 = R"doc()doc";

static const char *mkd_doc_sgl_Feature_sm_6_0 = R"doc()doc";

static const char *mkd_doc_sgl_Feature_sm_6_1 = R"doc()doc";

static const char *mkd_doc_sgl_Feature_sm_6_10 = R"doc()doc";

static const char *mkd_doc_sgl_Feature_sm_6_2 = R"doc()doc";

static const char *mkd_doc_sgl_Feature_sm_6_3 = R"doc()doc";

static const char *mkd_doc_sgl_Feature_sm_6_4 = R"doc()doc";

static const char *mkd_doc_sgl_Feature_sm_6_5 = R"doc()doc";

static const char *mkd_doc_sgl_Feature_sm_6_6 = R"doc()doc";

static const char *mkd_doc_sgl_Feature_sm_6_7 = R"doc()doc";

static const char *mkd_doc_sgl_Feature_sm_6_8 = R"doc()doc";

static const char *mkd_doc_sgl_Feature_sm_6_9 = R"doc()doc";

static const char *mkd_doc_sgl_Feature_software_device = R"doc()doc";

static const char *mkd_doc_sgl_Feature_subgroup_partitioned_ext = R"doc()doc";

static const char *mkd_doc_sgl_Feature_surface = R"doc()doc";

static const char *mkd_doc_sgl_Feature_texture_formats_tier2 = R"doc()doc";

static const char *mkd_doc_sgl_Feature_timestamp_calibration = R"doc()doc";

static const char *mkd_doc_sgl_Feature_timestamp_query = R"doc()doc";

static const char *mkd_doc_sgl_Feature_viewport_array_index = R"doc()doc";

static const char *mkd_doc_sgl_Feature_wave_ops = R"doc()doc";

static const char *mkd_doc_sgl_Fence = R"doc(Fence.)doc";

static const char *mkd_doc_sgl_FenceDesc = R"doc(Fence descriptor.)doc";

static const char *mkd_doc_sgl_FenceDesc_initial_value = R"doc(Initial fence value.)doc";

static const char *mkd_doc_sgl_FenceDesc_shared = R"doc(Create a shared fence.)doc";

static const char *mkd_doc_sgl_Fence_Fence =
R"doc(Constructor. Do not use directly, instead use
``Device::create_fence.``

)doc";

static const char *mkd_doc_sgl_Fence_class_name = R"doc()doc";

static const char *mkd_doc_sgl_Fence_current_value = R"doc(Returns the currently signaled value on the device.)doc";

static const char *mkd_doc_sgl_Fence_desc = R"doc()doc";

static const char *mkd_doc_sgl_Fence_m_desc = R"doc()doc";

static const char *mkd_doc_sgl_Fence_m_rhi_fence = R"doc()doc";

static const char *mkd_doc_sgl_Fence_m_signaled_value = R"doc()doc";

static const char *mkd_doc_sgl_Fence_native_handle = R"doc(Get the native fence handle.)doc";

static const char *mkd_doc_sgl_Fence_release_rhi_resources = R"doc()doc";

static const char *mkd_doc_sgl_Fence_rhi_fence = R"doc()doc";

static const char *mkd_doc_sgl_Fence_shared_handle =
R"doc(Get the shared fence handle.
Note: Fence must be created with the ``FenceDesc::shared`` flag.

)doc";

static const char *mkd_doc_sgl_Fence_signal =
R"doc(Signal the fence. This signals the fence from the host.

Args:
    value: The value to signal. If ``AUTO,`` the signaled value will
           be auto-incremented.

Returns:
    The signaled value.

)doc";

static const char *mkd_doc_sgl_Fence_signaled_value = R"doc(Returns the last signaled value on the device.)doc";

static const char *mkd_doc_sgl_Fence_to_string = R"doc()doc";

static const char *mkd_doc_sgl_Fence_update_signaled_value =
R"doc(Updates or increments the signaled value. This is used before
signaling a fence (from the host, on the device or from an external
source), to update the internal state. The passed value is stored, or
if ``AUTO,`` the last signaled value is auto-incremented by one. The
returned value is what the caller should signal to the fence.

Args:
    value: The value to signal. If ``AUTO,`` the signaled value will
           be auto-incremented.

Returns:
    The value to signal to the fence.

)doc";

static const char *mkd_doc_sgl_Fence_wait =
R"doc(Wait for the fence to be signaled on the host. Blocks the host until
the fence reaches or exceeds the specified value.

Args:
    value: The value to wait for. If ``AUTO,`` wait for the last
           signaled value.
    timeout_ns: The timeout in nanoseconds. If ``TIMEOUT_INFINITE,``
                the function will block indefinitely.

)doc";

static const char *mkd_doc_sgl_FileLoggerOutput = R"doc(Logger output that writes to a file.)doc";

static const char *mkd_doc_sgl_FileLoggerOutput_FileLoggerOutput = R"doc()doc";

static const char *mkd_doc_sgl_FileLoggerOutput_m_file = R"doc()doc";

static const char *mkd_doc_sgl_FileLoggerOutput_m_path = R"doc()doc";

static const char *mkd_doc_sgl_FileLoggerOutput_path = R"doc()doc";

static const char *mkd_doc_sgl_FileLoggerOutput_to_string = R"doc()doc";

static const char *mkd_doc_sgl_FileLoggerOutput_write = R"doc()doc";

static const char *mkd_doc_sgl_FileStream = R"doc()doc";

static const char *mkd_doc_sgl_FileStream_FileStream = R"doc()doc";

static const char *mkd_doc_sgl_FileStream_Mode = R"doc()doc";

static const char *mkd_doc_sgl_FileStream_Mode_info = R"doc()doc";

static const char *mkd_doc_sgl_FileStream_Mode_read = R"doc()doc";

static const char *mkd_doc_sgl_FileStream_Mode_read_write = R"doc()doc";

static const char *mkd_doc_sgl_FileStream_Mode_write = R"doc()doc";

static const char *mkd_doc_sgl_FileStream_class_name = R"doc()doc";

static const char *mkd_doc_sgl_FileStream_close = R"doc()doc";

static const char *mkd_doc_sgl_FileStream_flush = R"doc()doc";

static const char *mkd_doc_sgl_FileStream_is_open = R"doc()doc";

static const char *mkd_doc_sgl_FileStream_is_readable = R"doc()doc";

static const char *mkd_doc_sgl_FileStream_is_writable = R"doc()doc";

static const char *mkd_doc_sgl_FileStream_m_mode = R"doc()doc";

static const char *mkd_doc_sgl_FileStream_m_path = R"doc()doc";

static const char *mkd_doc_sgl_FileStream_m_stream = R"doc()doc";

static const char *mkd_doc_sgl_FileStream_mode = R"doc()doc";

static const char *mkd_doc_sgl_FileStream_path = R"doc()doc";

static const char *mkd_doc_sgl_FileStream_read = R"doc()doc";

static const char *mkd_doc_sgl_FileStream_seek = R"doc()doc";

static const char *mkd_doc_sgl_FileStream_size = R"doc()doc";

static const char *mkd_doc_sgl_FileStream_tell = R"doc()doc";

static const char *mkd_doc_sgl_FileStream_to_string = R"doc()doc";

static const char *mkd_doc_sgl_FileStream_truncate = R"doc()doc";

static const char *mkd_doc_sgl_FileStream_write = R"doc()doc";

static const char *mkd_doc_sgl_FileSystemWatchDesc = R"doc(Init options for FileSystemWatcher.)doc";

static const char *mkd_doc_sgl_FileSystemWatchDesc_directory = R"doc(Directory to monitor.)doc";

static const char *mkd_doc_sgl_FileSystemWatchEvent =
R"doc(Data reported on a given file system event to a file monitored by
FileSystemWatcher.)doc";

static const char *mkd_doc_sgl_FileSystemWatchEvent_absolute_path = R"doc(Absolute path of file in file system)doc";

static const char *mkd_doc_sgl_FileSystemWatchEvent_change = R"doc(Change type.)doc";

static const char *mkd_doc_sgl_FileSystemWatchEvent_path = R"doc(Path of file that has changed relative to watcher.)doc";

static const char *mkd_doc_sgl_FileSystemWatchEvent_time = R"doc(System time change was recorded.)doc";

static const char *mkd_doc_sgl_FileSystemWatcher =
R"doc(Monitors directories for changes and calls a callback when they're
detected. The watcher automatically queues up changes until disk has
been idle for a period. Relies on regular polling of update().)doc";

static const char *mkd_doc_sgl_FileSystemWatcherChange = R"doc(Types of file system event that can be reported.)doc";

static const char *mkd_doc_sgl_FileSystemWatcherChange_added = R"doc()doc";

static const char *mkd_doc_sgl_FileSystemWatcherChange_invalid = R"doc()doc";

static const char *mkd_doc_sgl_FileSystemWatcherChange_modified = R"doc()doc";

static const char *mkd_doc_sgl_FileSystemWatcherChange_removed = R"doc()doc";

static const char *mkd_doc_sgl_FileSystemWatcher_FileSystemWatcher = R"doc()doc";

static const char *mkd_doc_sgl_FileSystemWatcher_FileSystemWatcher_2 =
R"doc(FileSystemWatch move constructor is deleted to allow for map of unique
ptrs.

)doc";

static const char *mkd_doc_sgl_FileSystemWatcher_add_watch = R"doc(Add watch of a new directory.)doc";

static const char *mkd_doc_sgl_FileSystemWatcher_class_name = R"doc()doc";

static const char *mkd_doc_sgl_FileSystemWatcher_delay = R"doc(Delay period before queued events are output.)doc";

static const char *mkd_doc_sgl_FileSystemWatcher_m_last_event = R"doc(Time last event was recorded.)doc";

static const char *mkd_doc_sgl_FileSystemWatcher_m_next_id = R"doc(Next unique id to be assigned to a given watch.)doc";

static const char *mkd_doc_sgl_FileSystemWatcher_m_on_change = R"doc(Watch event callback.)doc";

static const char *mkd_doc_sgl_FileSystemWatcher_m_output_delay_ms = R"doc(Delay before outputting events in milliseconds.)doc";

static const char *mkd_doc_sgl_FileSystemWatcher_m_queued_events = R"doc(Events reported since last call to watch event callback.)doc";

static const char *mkd_doc_sgl_FileSystemWatcher_m_queued_events_mutex = R"doc(Mutex to protect the queued events.)doc";

static const char *mkd_doc_sgl_FileSystemWatcher_m_stop_thread = R"doc()doc";

static const char *mkd_doc_sgl_FileSystemWatcher_m_thread = R"doc(Thread to poll for file system changes.)doc";

static const char *mkd_doc_sgl_FileSystemWatcher_m_watches = R"doc(Map of id->watch.)doc";

static const char *mkd_doc_sgl_FileSystemWatcher_m_watches_mutex = R"doc(Mutex to protect the watch map.)doc";

static const char *mkd_doc_sgl_FileSystemWatcher_notify_change = R"doc(Internal function called when OS reports an event.)doc";

static const char *mkd_doc_sgl_FileSystemWatcher_on_change = R"doc(Get callback for file system events.)doc";

static const char *mkd_doc_sgl_FileSystemWatcher_remove_watch = R"doc(Remove existing watch.)doc";

static const char *mkd_doc_sgl_FileSystemWatcher_remove_watch_2 = R"doc(Remove existing watch.)doc";

static const char *mkd_doc_sgl_FileSystemWatcher_set_delay = R"doc(Set delay period before queued events are output.)doc";

static const char *mkd_doc_sgl_FileSystemWatcher_set_on_change = R"doc(Set callback for file system events.)doc";

static const char *mkd_doc_sgl_FileSystemWatcher_stop_watch = R"doc(Releases OS monitoring for a given watch.)doc";

static const char *mkd_doc_sgl_FileSystemWatcher_thread_func = R"doc()doc";

static const char *mkd_doc_sgl_FileSystemWatcher_update = R"doc(Update function to poll the watcher + report events.)doc";

static const char *mkd_doc_sgl_FileSystemWatcher_watch_count = R"doc(Get number of active watches)doc";

static const char *mkd_doc_sgl_FillMode = R"doc()doc";

static const char *mkd_doc_sgl_FillMode_info = R"doc()doc";

static const char *mkd_doc_sgl_FillMode_solid = R"doc()doc";

static const char *mkd_doc_sgl_FillMode_wireframe = R"doc()doc";

static const char *mkd_doc_sgl_FilterBoundaryCondition = R"doc(Filter boundary condition used for resampling images.)doc";

static const char *mkd_doc_sgl_FilterBoundaryCondition_clamp = R"doc(Clamp to the outermost sample position.)doc";

static const char *mkd_doc_sgl_FilterBoundaryCondition_info = R"doc()doc";

static const char *mkd_doc_sgl_FilterBoundaryCondition_mirror = R"doc(Assume that the input is mirrored along the boundary.)doc";

static const char *mkd_doc_sgl_FilterBoundaryCondition_one =
R"doc(Assume that the input function is equal to one outside of the defined
domain.)doc";

static const char *mkd_doc_sgl_FilterBoundaryCondition_repeat = R"doc(Assume that the input repeats in a periodic fashion.)doc";

static const char *mkd_doc_sgl_FilterBoundaryCondition_zero = R"doc(Assume that the input function is zero outside of the defined domain.)doc";

static const char *mkd_doc_sgl_Format = R"doc(Resource formats.)doc";

static const char *mkd_doc_sgl_FormatChannels = R"doc()doc";

static const char *mkd_doc_sgl_FormatChannels_a = R"doc()doc";

static const char *mkd_doc_sgl_FormatChannels_b = R"doc()doc";

static const char *mkd_doc_sgl_FormatChannels_g = R"doc()doc";

static const char *mkd_doc_sgl_FormatChannels_info = R"doc()doc";

static const char *mkd_doc_sgl_FormatChannels_none = R"doc()doc";

static const char *mkd_doc_sgl_FormatChannels_r = R"doc()doc";

static const char *mkd_doc_sgl_FormatChannels_rg = R"doc()doc";

static const char *mkd_doc_sgl_FormatChannels_rgb = R"doc()doc";

static const char *mkd_doc_sgl_FormatChannels_rgba = R"doc()doc";

static const char *mkd_doc_sgl_FormatInfo = R"doc(Resource format information.)doc";

static const char *mkd_doc_sgl_FormatInfo_block_height = R"doc(Block height for compressed formats (1 for uncompressed formats).)doc";

static const char *mkd_doc_sgl_FormatInfo_block_width = R"doc(Block width for compressed formats (1 for uncompressed formats).)doc";

static const char *mkd_doc_sgl_FormatInfo_bytes_per_block = R"doc(Number of bytes per block (compressed) or pixel (uncompressed).)doc";

static const char *mkd_doc_sgl_FormatInfo_channel_bit_count = R"doc(Number of bits per channel.)doc";

static const char *mkd_doc_sgl_FormatInfo_channel_count = R"doc(Number of channels.)doc";

static const char *mkd_doc_sgl_FormatInfo_dxgi_format = R"doc(DXGI format.)doc";

static const char *mkd_doc_sgl_FormatInfo_format = R"doc(Resource format.)doc";

static const char *mkd_doc_sgl_FormatInfo_get_channel_bits = R"doc(Get the number of bits for the specified channels.)doc";

static const char *mkd_doc_sgl_FormatInfo_get_channels = R"doc(Get the channels for the format (only for color formats).)doc";

static const char *mkd_doc_sgl_FormatInfo_has_equal_channel_bits = R"doc(Check if all channels have the same number of bits.)doc";

static const char *mkd_doc_sgl_FormatInfo_is_compressed = R"doc(True if format is compressed.)doc";

static const char *mkd_doc_sgl_FormatInfo_is_depth = R"doc(True if format has a depth component.)doc";

static const char *mkd_doc_sgl_FormatInfo_is_depth_stencil = R"doc(True if format has a depth or stencil component.)doc";

static const char *mkd_doc_sgl_FormatInfo_is_float_format = R"doc(True if format is floating point.)doc";

static const char *mkd_doc_sgl_FormatInfo_is_integer_format = R"doc(True if format is integer.)doc";

static const char *mkd_doc_sgl_FormatInfo_is_normalized_format = R"doc(True if format is normalized.)doc";

static const char *mkd_doc_sgl_FormatInfo_is_srgb_format = R"doc(True if format is sRGB.)doc";

static const char *mkd_doc_sgl_FormatInfo_is_stencil = R"doc(True if format has a stencil component.)doc";

static const char *mkd_doc_sgl_FormatInfo_name = R"doc(Format name.)doc";

static const char *mkd_doc_sgl_FormatInfo_slang_format = R"doc(Slang format.)doc";

static const char *mkd_doc_sgl_FormatInfo_to_string = R"doc()doc";

static const char *mkd_doc_sgl_FormatInfo_type = R"doc(Format type (typeless, float, unorm, unorm_srgb, snorm, uint, sint).)doc";

static const char *mkd_doc_sgl_FormatInfo_vk_format = R"doc(Vulkan format.)doc";

static const char *mkd_doc_sgl_FormatSupport = R"doc()doc";

static const char *mkd_doc_sgl_FormatSupport_blendable = R"doc()doc";

static const char *mkd_doc_sgl_FormatSupport_buffer = R"doc()doc";

static const char *mkd_doc_sgl_FormatSupport_copy_destination = R"doc()doc";

static const char *mkd_doc_sgl_FormatSupport_copy_source = R"doc()doc";

static const char *mkd_doc_sgl_FormatSupport_depth_stencil = R"doc()doc";

static const char *mkd_doc_sgl_FormatSupport_index_buffer = R"doc()doc";

static const char *mkd_doc_sgl_FormatSupport_info = R"doc()doc";

static const char *mkd_doc_sgl_FormatSupport_multisampling = R"doc()doc";

static const char *mkd_doc_sgl_FormatSupport_none = R"doc()doc";

static const char *mkd_doc_sgl_FormatSupport_render_target = R"doc()doc";

static const char *mkd_doc_sgl_FormatSupport_resolvable = R"doc()doc";

static const char *mkd_doc_sgl_FormatSupport_shader_atomic = R"doc()doc";

static const char *mkd_doc_sgl_FormatSupport_shader_load = R"doc()doc";

static const char *mkd_doc_sgl_FormatSupport_shader_sample = R"doc()doc";

static const char *mkd_doc_sgl_FormatSupport_shader_uav_load = R"doc()doc";

static const char *mkd_doc_sgl_FormatSupport_shader_uav_store = R"doc()doc";

static const char *mkd_doc_sgl_FormatSupport_texture = R"doc()doc";

static const char *mkd_doc_sgl_FormatSupport_vertex_buffer = R"doc()doc";

static const char *mkd_doc_sgl_FormatType = R"doc(Resource format types.)doc";

static const char *mkd_doc_sgl_FormatType_float = R"doc(Floating-point formats.)doc";

static const char *mkd_doc_sgl_FormatType_info = R"doc()doc";

static const char *mkd_doc_sgl_FormatType_sint = R"doc(Signed integer formats.)doc";

static const char *mkd_doc_sgl_FormatType_snorm = R"doc(Signed normalized formats.)doc";

static const char *mkd_doc_sgl_FormatType_uint = R"doc(Unsigned integer formats.)doc";

static const char *mkd_doc_sgl_FormatType_unknown = R"doc(Unknown format.)doc";

static const char *mkd_doc_sgl_FormatType_unorm = R"doc(Unsigned normalized formats.)doc";

static const char *mkd_doc_sgl_FormatType_unorm_srgb = R"doc(Unsigned normalized SRGB formats.)doc";

static const char *mkd_doc_sgl_Format_astc4x4_unorm = R"doc()doc";

static const char *mkd_doc_sgl_Format_astc4x4_unorm_srgb = R"doc()doc";

static const char *mkd_doc_sgl_Format_astc6x6_unorm = R"doc()doc";

static const char *mkd_doc_sgl_Format_astc6x6_unorm_srgb = R"doc()doc";

static const char *mkd_doc_sgl_Format_astc8x8_unorm = R"doc()doc";

static const char *mkd_doc_sgl_Format_astc8x8_unorm_srgb = R"doc()doc";

static const char *mkd_doc_sgl_Format_b5g6r5_unorm = R"doc()doc";

static const char *mkd_doc_sgl_Format_bc1_unorm = R"doc()doc";

static const char *mkd_doc_sgl_Format_bc1_unorm_srgb = R"doc()doc";

static const char *mkd_doc_sgl_Format_bc2_unorm = R"doc()doc";

static const char *mkd_doc_sgl_Format_bc2_unorm_srgb = R"doc()doc";

static const char *mkd_doc_sgl_Format_bc3_unorm = R"doc()doc";

static const char *mkd_doc_sgl_Format_bc3_unorm_srgb = R"doc()doc";

static const char *mkd_doc_sgl_Format_bc4_snorm = R"doc()doc";

static const char *mkd_doc_sgl_Format_bc4_unorm = R"doc()doc";

static const char *mkd_doc_sgl_Format_bc5_snorm = R"doc()doc";

static const char *mkd_doc_sgl_Format_bc5_unorm = R"doc()doc";

static const char *mkd_doc_sgl_Format_bc6h_sfloat = R"doc()doc";

static const char *mkd_doc_sgl_Format_bc6h_ufloat = R"doc()doc";

static const char *mkd_doc_sgl_Format_bc7_unorm = R"doc()doc";

static const char *mkd_doc_sgl_Format_bc7_unorm_srgb = R"doc()doc";

static const char *mkd_doc_sgl_Format_bgr5a1_unorm = R"doc()doc";

static const char *mkd_doc_sgl_Format_bgra4_unorm = R"doc()doc";

static const char *mkd_doc_sgl_Format_bgra8_unorm = R"doc()doc";

static const char *mkd_doc_sgl_Format_bgra8_unorm_srgb = R"doc()doc";

static const char *mkd_doc_sgl_Format_bgrx8_unorm = R"doc()doc";

static const char *mkd_doc_sgl_Format_bgrx8_unorm_srgb = R"doc()doc";

static const char *mkd_doc_sgl_Format_count = R"doc()doc";

static const char *mkd_doc_sgl_Format_d16_unorm = R"doc()doc";

static const char *mkd_doc_sgl_Format_d32_float = R"doc()doc";

static const char *mkd_doc_sgl_Format_d32_float_s8_uint = R"doc()doc";

static const char *mkd_doc_sgl_Format_info = R"doc()doc";

static const char *mkd_doc_sgl_Format_r11g11b10_float = R"doc()doc";

static const char *mkd_doc_sgl_Format_r16_float = R"doc()doc";

static const char *mkd_doc_sgl_Format_r16_sint = R"doc()doc";

static const char *mkd_doc_sgl_Format_r16_snorm = R"doc()doc";

static const char *mkd_doc_sgl_Format_r16_uint = R"doc()doc";

static const char *mkd_doc_sgl_Format_r16_unorm = R"doc()doc";

static const char *mkd_doc_sgl_Format_r32_float = R"doc()doc";

static const char *mkd_doc_sgl_Format_r32_sint = R"doc()doc";

static const char *mkd_doc_sgl_Format_r32_uint = R"doc()doc";

static const char *mkd_doc_sgl_Format_r64_sint = R"doc()doc";

static const char *mkd_doc_sgl_Format_r64_uint = R"doc()doc";

static const char *mkd_doc_sgl_Format_r8_sint = R"doc()doc";

static const char *mkd_doc_sgl_Format_r8_snorm = R"doc()doc";

static const char *mkd_doc_sgl_Format_r8_uint = R"doc()doc";

static const char *mkd_doc_sgl_Format_r8_unorm = R"doc()doc";

static const char *mkd_doc_sgl_Format_rg16_float = R"doc()doc";

static const char *mkd_doc_sgl_Format_rg16_sint = R"doc()doc";

static const char *mkd_doc_sgl_Format_rg16_snorm = R"doc()doc";

static const char *mkd_doc_sgl_Format_rg16_uint = R"doc()doc";

static const char *mkd_doc_sgl_Format_rg16_unorm = R"doc()doc";

static const char *mkd_doc_sgl_Format_rg32_float = R"doc()doc";

static const char *mkd_doc_sgl_Format_rg32_sint = R"doc()doc";

static const char *mkd_doc_sgl_Format_rg32_uint = R"doc()doc";

static const char *mkd_doc_sgl_Format_rg8_sint = R"doc()doc";

static const char *mkd_doc_sgl_Format_rg8_snorm = R"doc()doc";

static const char *mkd_doc_sgl_Format_rg8_uint = R"doc()doc";

static const char *mkd_doc_sgl_Format_rg8_unorm = R"doc()doc";

static const char *mkd_doc_sgl_Format_rgb10a2_uint = R"doc()doc";

static const char *mkd_doc_sgl_Format_rgb10a2_unorm = R"doc()doc";

static const char *mkd_doc_sgl_Format_rgb32_float = R"doc()doc";

static const char *mkd_doc_sgl_Format_rgb32_sint = R"doc()doc";

static const char *mkd_doc_sgl_Format_rgb32_uint = R"doc()doc";

static const char *mkd_doc_sgl_Format_rgb9e5_ufloat = R"doc()doc";

static const char *mkd_doc_sgl_Format_rgba16_float = R"doc()doc";

static const char *mkd_doc_sgl_Format_rgba16_sint = R"doc()doc";

static const char *mkd_doc_sgl_Format_rgba16_snorm = R"doc()doc";

static const char *mkd_doc_sgl_Format_rgba16_uint = R"doc()doc";

static const char *mkd_doc_sgl_Format_rgba16_unorm = R"doc()doc";

static const char *mkd_doc_sgl_Format_rgba32_float = R"doc()doc";

static const char *mkd_doc_sgl_Format_rgba32_sint = R"doc()doc";

static const char *mkd_doc_sgl_Format_rgba32_uint = R"doc()doc";

static const char *mkd_doc_sgl_Format_rgba8_sint = R"doc()doc";

static const char *mkd_doc_sgl_Format_rgba8_snorm = R"doc()doc";

static const char *mkd_doc_sgl_Format_rgba8_uint = R"doc()doc";

static const char *mkd_doc_sgl_Format_rgba8_unorm = R"doc()doc";

static const char *mkd_doc_sgl_Format_rgba8_unorm_srgb = R"doc()doc";

static const char *mkd_doc_sgl_Format_undefined = R"doc()doc";

static const char *mkd_doc_sgl_FrontFaceMode = R"doc()doc";

static const char *mkd_doc_sgl_FrontFaceMode_clockwise = R"doc()doc";

static const char *mkd_doc_sgl_FrontFaceMode_counter_clockwise = R"doc()doc";

static const char *mkd_doc_sgl_FrontFaceMode_info = R"doc()doc";

static const char *mkd_doc_sgl_FunctionReflection = R"doc()doc";

static const char *mkd_doc_sgl_FunctionReflectionOverloadList = R"doc(FunctionReflection lazy overload list evaluation.)doc";

static const char *mkd_doc_sgl_FunctionReflectionOverloadList_FunctionReflectionOverloadList = R"doc()doc";

static const char *mkd_doc_sgl_FunctionReflectionOverloadList_evaluate = R"doc(Get a specific child.)doc";

static const char *mkd_doc_sgl_FunctionReflectionOverloadList_size = R"doc(Number of entries in list.)doc";

static const char *mkd_doc_sgl_FunctionReflectionParameterList = R"doc(FunctionReflection lazy parameter list evaluation.)doc";

static const char *mkd_doc_sgl_FunctionReflectionParameterList_FunctionReflectionParameterList = R"doc()doc";

static const char *mkd_doc_sgl_FunctionReflectionParameterList_evaluate = R"doc(Get a specific child.)doc";

static const char *mkd_doc_sgl_FunctionReflectionParameterList_size = R"doc(Number of entries in list.)doc";

static const char *mkd_doc_sgl_FunctionReflection_class_name = R"doc()doc";

static const char *mkd_doc_sgl_FunctionReflection_find_user_attribute_by_name = R"doc()doc";

static const char *mkd_doc_sgl_FunctionReflection_get_overload_by_index = R"doc(Get a given overload of this function.)doc";

static const char *mkd_doc_sgl_FunctionReflection_get_parameter_by_index = R"doc(Get a single parameter.)doc";

static const char *mkd_doc_sgl_FunctionReflection_get_user_attribute_by_index = R"doc()doc";

static const char *mkd_doc_sgl_FunctionReflection_get_user_attribute_count = R"doc()doc";

static const char *mkd_doc_sgl_FunctionReflection_has_modifier = R"doc(Check if the function has a given modifier (e.g. 'differentiable').)doc";

static const char *mkd_doc_sgl_FunctionReflection_is_generic = R"doc(Check whether this function is declared inside a generic container.)doc";

static const char *mkd_doc_sgl_FunctionReflection_is_overloaded =
R"doc(Check whether this function object represents a group of overloaded
functions, accessible via the overloads list.

)doc";

static const char *mkd_doc_sgl_FunctionReflection_name = R"doc(Function name.)doc";

static const char *mkd_doc_sgl_FunctionReflection_overload_count = R"doc(Get number of available overloads of this function.)doc";

static const char *mkd_doc_sgl_FunctionReflection_overloads = R"doc(List of all overloads of this function.)doc";

static const char *mkd_doc_sgl_FunctionReflection_parameter_count = R"doc(Number of function parameters.)doc";

static const char *mkd_doc_sgl_FunctionReflection_parameters = R"doc(List of all function parameters.)doc";

static const char *mkd_doc_sgl_FunctionReflection_return_type = R"doc(Function return type.)doc";

static const char *mkd_doc_sgl_FunctionReflection_specialize_with_arg_types =
R"doc(Specialize a generic or interface based function with a set of
concrete argument types. Calling on a none-generic/interface function
will simply validate all argument types can be implicitly converted to
their respective parameter types. Where a function contains multiple
overloads, specialize will identify the correct overload based on the
arguments.

)doc";

static const char *mkd_doc_sgl_GamepadButton = R"doc(Gamepad buttons.)doc";

static const char *mkd_doc_sgl_GamepadButton_a = R"doc()doc";

static const char *mkd_doc_sgl_GamepadButton_b = R"doc()doc";

static const char *mkd_doc_sgl_GamepadButton_back = R"doc()doc";

static const char *mkd_doc_sgl_GamepadButton_down = R"doc()doc";

static const char *mkd_doc_sgl_GamepadButton_guide = R"doc()doc";

static const char *mkd_doc_sgl_GamepadButton_info = R"doc()doc";

static const char *mkd_doc_sgl_GamepadButton_left = R"doc()doc";

static const char *mkd_doc_sgl_GamepadButton_left_bumper = R"doc()doc";

static const char *mkd_doc_sgl_GamepadButton_left_thumb = R"doc()doc";

static const char *mkd_doc_sgl_GamepadButton_right = R"doc()doc";

static const char *mkd_doc_sgl_GamepadButton_right_bumper = R"doc()doc";

static const char *mkd_doc_sgl_GamepadButton_right_thumb = R"doc()doc";

static const char *mkd_doc_sgl_GamepadButton_start = R"doc()doc";

static const char *mkd_doc_sgl_GamepadButton_unknown = R"doc()doc";

static const char *mkd_doc_sgl_GamepadButton_up = R"doc()doc";

static const char *mkd_doc_sgl_GamepadButton_x = R"doc()doc";

static const char *mkd_doc_sgl_GamepadButton_y = R"doc()doc";

static const char *mkd_doc_sgl_GamepadEvent = R"doc(Gamepad event.)doc";

static const char *mkd_doc_sgl_GamepadEventType = R"doc(Gamepad event types.)doc";

static const char *mkd_doc_sgl_GamepadEventType_button_down = R"doc(Gamepad button was pressed.)doc";

static const char *mkd_doc_sgl_GamepadEventType_button_up = R"doc(Gamepad button was released.)doc";

static const char *mkd_doc_sgl_GamepadEventType_connect = R"doc(Gamepad was connected.)doc";

static const char *mkd_doc_sgl_GamepadEventType_disconnect = R"doc(Gamepad was disconnected.)doc";

static const char *mkd_doc_sgl_GamepadEventType_info = R"doc()doc";

static const char *mkd_doc_sgl_GamepadEvent_button = R"doc(The gamepad button that was pressed/released.)doc";

static const char *mkd_doc_sgl_GamepadEvent_is_button_down = R"doc(Returns true if this event is a gamepad button down event.)doc";

static const char *mkd_doc_sgl_GamepadEvent_is_button_up = R"doc(Returns true if this event is a gamepad button up event.)doc";

static const char *mkd_doc_sgl_GamepadEvent_is_connect = R"doc(Returns true if this event is a gamepad connect event.)doc";

static const char *mkd_doc_sgl_GamepadEvent_is_disconnect = R"doc(Returns true if this event is a gamepad disconnect event.)doc";

static const char *mkd_doc_sgl_GamepadEvent_to_string = R"doc()doc";

static const char *mkd_doc_sgl_GamepadEvent_type = R"doc(The event type.)doc";

static const char *mkd_doc_sgl_GamepadState = R"doc(Gamepad state.)doc";

static const char *mkd_doc_sgl_GamepadState_buttons = R"doc(Bitfield of gamepad buttons (see GamepadButton).)doc";

static const char *mkd_doc_sgl_GamepadState_is_button_down = R"doc(Returns true if the specified button is down.)doc";

static const char *mkd_doc_sgl_GamepadState_left_trigger = R"doc(Value of the left analog trigger.)doc";

static const char *mkd_doc_sgl_GamepadState_left_x = R"doc(X-axis of the left analog stick.)doc";

static const char *mkd_doc_sgl_GamepadState_left_y = R"doc(Y-axis of the left analog stick.)doc";

static const char *mkd_doc_sgl_GamepadState_right_trigger = R"doc(Value of the right analog trigger.)doc";

static const char *mkd_doc_sgl_GamepadState_right_x = R"doc(X-axis of the right analog stick.)doc";

static const char *mkd_doc_sgl_GamepadState_right_y = R"doc(Y-axis of the right analog stick.)doc";

static const char *mkd_doc_sgl_GamepadState_to_string = R"doc()doc";

static const char *mkd_doc_sgl_GaussianFilter = R"doc()doc";

static const char *mkd_doc_sgl_GaussianFilter_GaussianFilter = R"doc()doc";

static const char *mkd_doc_sgl_GaussianFilter_eval = R"doc()doc";

static const char *mkd_doc_sgl_GaussianFilter_m_alpha = R"doc()doc";

static const char *mkd_doc_sgl_GaussianFilter_m_bias = R"doc()doc";

static const char *mkd_doc_sgl_GaussianFilter_m_radius = R"doc()doc";

static const char *mkd_doc_sgl_GaussianFilter_m_stddev = R"doc()doc";

static const char *mkd_doc_sgl_GaussianFilter_radius = R"doc()doc";

static const char *mkd_doc_sgl_HeapReport = R"doc(Report information for a memory heap.)doc";

static const char *mkd_doc_sgl_HeapReport_label = R"doc(Name of the heap.)doc";

static const char *mkd_doc_sgl_HeapReport_num_allocations = R"doc(Number of allocations.)doc";

static const char *mkd_doc_sgl_HeapReport_num_pages = R"doc(Number of pages in the heap.)doc";

static const char *mkd_doc_sgl_HeapReport_to_string = R"doc()doc";

static const char *mkd_doc_sgl_HeapReport_total_allocated = R"doc(Total allocated memory in bytes.)doc";

static const char *mkd_doc_sgl_HeapReport_total_mem_usage = R"doc(Total memory usage in bytes.)doc";

static const char *mkd_doc_sgl_HitGroupDesc = R"doc()doc";

static const char *mkd_doc_sgl_HitGroupDesc_any_hit_entry_point = R"doc()doc";

static const char *mkd_doc_sgl_HitGroupDesc_closest_hit_entry_point = R"doc()doc";

static const char *mkd_doc_sgl_HitGroupDesc_hit_group_name = R"doc()doc";

static const char *mkd_doc_sgl_HitGroupDesc_intersection_entry_point = R"doc()doc";

static const char *mkd_doc_sgl_HotReload =
R"doc(Shader hot reload management, detects when relevant slang files have
been editor and triggers session recreates as necessary.)doc";

static const char *mkd_doc_sgl_HotReload_HotReload = R"doc()doc";

static const char *mkd_doc_sgl_HotReload_auto_detect_changes = R"doc()doc";

static const char *mkd_doc_sgl_HotReload_auto_detect_delay = R"doc()doc";

static const char *mkd_doc_sgl_HotReload_class_name = R"doc()doc";

static const char *mkd_doc_sgl_HotReload_clear_file_watches = R"doc(Exclusively for testing, erase all existing file watches)doc";

static const char *mkd_doc_sgl_HotReload_has_reloaded = R"doc()doc";

static const char *mkd_doc_sgl_HotReload_last_build_failed =
R"doc(Return true if last attempt to recreate sessions failed with
exception.

)doc";

static const char *mkd_doc_sgl_HotReload_m_all_slang_sessions = R"doc()doc";

static const char *mkd_doc_sgl_HotReload_m_auto_detect_changes = R"doc()doc";

static const char *mkd_doc_sgl_HotReload_m_device = R"doc()doc";

static const char *mkd_doc_sgl_HotReload_m_file_system_watcher = R"doc()doc";

static const char *mkd_doc_sgl_HotReload_m_has_reloaded = R"doc()doc";

static const char *mkd_doc_sgl_HotReload_m_last_build_failed = R"doc()doc";

static const char *mkd_doc_sgl_HotReload_m_watched_paths = R"doc()doc";

static const char *mkd_doc_sgl_HotReload_on_file_system_event = R"doc()doc";

static const char *mkd_doc_sgl_HotReload_on_session_modules_changed = R"doc()doc";

static const char *mkd_doc_sgl_HotReload_recreate_all_sessions =
R"doc(Force immediate recreation of all registered sessions and any
modules/programs they've loaded/linked.

)doc";

static const char *mkd_doc_sgl_HotReload_register_slang_session = R"doc()doc";

static const char *mkd_doc_sgl_HotReload_reset_reloaded = R"doc()doc";

static const char *mkd_doc_sgl_HotReload_set_auto_detect_changes = R"doc()doc";

static const char *mkd_doc_sgl_HotReload_set_auto_detect_delay = R"doc()doc";

static const char *mkd_doc_sgl_HotReload_unregister_slang_session = R"doc()doc";

static const char *mkd_doc_sgl_HotReload_update = R"doc(Updates internal file system monitor for change detection.)doc";

static const char *mkd_doc_sgl_HotReload_update_watched_paths_for_session = R"doc()doc";

static const char *mkd_doc_sgl_IndexFormat = R"doc()doc";

static const char *mkd_doc_sgl_IndexFormat_info = R"doc()doc";

static const char *mkd_doc_sgl_IndexFormat_uint16 = R"doc()doc";

static const char *mkd_doc_sgl_IndexFormat_uint32 = R"doc()doc";

static const char *mkd_doc_sgl_IndirectDispatchArguments = R"doc()doc";

static const char *mkd_doc_sgl_IndirectDispatchArguments_thread_group_count_x = R"doc()doc";

static const char *mkd_doc_sgl_IndirectDispatchArguments_thread_group_count_y = R"doc()doc";

static const char *mkd_doc_sgl_IndirectDispatchArguments_thread_group_count_z = R"doc()doc";

static const char *mkd_doc_sgl_IndirectDrawArguments = R"doc()doc";

static const char *mkd_doc_sgl_IndirectDrawArguments_instance_count = R"doc()doc";

static const char *mkd_doc_sgl_IndirectDrawArguments_start_instance_location = R"doc()doc";

static const char *mkd_doc_sgl_IndirectDrawArguments_start_vertex_location = R"doc()doc";

static const char *mkd_doc_sgl_IndirectDrawArguments_vertex_count_per_instance = R"doc()doc";

static const char *mkd_doc_sgl_IndirectDrawIndexedArguments = R"doc()doc";

static const char *mkd_doc_sgl_IndirectDrawIndexedArguments_base_vertex_location = R"doc()doc";

static const char *mkd_doc_sgl_IndirectDrawIndexedArguments_index_count_per_instance = R"doc()doc";

static const char *mkd_doc_sgl_IndirectDrawIndexedArguments_instance_count = R"doc()doc";

static const char *mkd_doc_sgl_IndirectDrawIndexedArguments_start_index_location = R"doc()doc";

static const char *mkd_doc_sgl_IndirectDrawIndexedArguments_start_instance_location = R"doc()doc";

static const char *mkd_doc_sgl_InputElementDesc = R"doc()doc";

static const char *mkd_doc_sgl_InputElementDesc_buffer_slot_index = R"doc(The index of the vertex stream to fetch this element's data from.)doc";

static const char *mkd_doc_sgl_InputElementDesc_format = R"doc(The format of the data being fetched for this element.)doc";

static const char *mkd_doc_sgl_InputElementDesc_offset =
R"doc(The offset in bytes of this element from the start of the
corresponding chunk of vertex stream data.)doc";

static const char *mkd_doc_sgl_InputElementDesc_semantic_index =
R"doc(The index of the corresponding parameter in shader code. Only needed
if multiple parameters share a semantic name.)doc";

static const char *mkd_doc_sgl_InputElementDesc_semantic_name = R"doc(The name of the corresponding parameter in shader code.)doc";

static const char *mkd_doc_sgl_InputLayout = R"doc()doc";

static const char *mkd_doc_sgl_InputLayoutDesc = R"doc()doc";

static const char *mkd_doc_sgl_InputLayoutDesc_input_elements = R"doc()doc";

static const char *mkd_doc_sgl_InputLayoutDesc_vertex_streams = R"doc()doc";

static const char *mkd_doc_sgl_InputLayout_InputLayout = R"doc()doc";

static const char *mkd_doc_sgl_InputLayout_class_name = R"doc()doc";

static const char *mkd_doc_sgl_InputLayout_desc = R"doc()doc";

static const char *mkd_doc_sgl_InputLayout_m_desc = R"doc()doc";

static const char *mkd_doc_sgl_InputLayout_m_rhi_input_layout = R"doc()doc";

static const char *mkd_doc_sgl_InputLayout_release_rhi_resources = R"doc()doc";

static const char *mkd_doc_sgl_InputLayout_rhi_input_layout = R"doc()doc";

static const char *mkd_doc_sgl_InputLayout_to_string = R"doc()doc";

static const char *mkd_doc_sgl_InputSlotClass = R"doc()doc";

static const char *mkd_doc_sgl_InputSlotClass_info = R"doc()doc";

static const char *mkd_doc_sgl_InputSlotClass_per_instance = R"doc()doc";

static const char *mkd_doc_sgl_InputSlotClass_per_vertex = R"doc()doc";

static const char *mkd_doc_sgl_Kernel = R"doc()doc";

static const char *mkd_doc_sgl_Kernel_Kernel = R"doc()doc";

static const char *mkd_doc_sgl_Kernel_class_name = R"doc()doc";

static const char *mkd_doc_sgl_Kernel_m_program = R"doc()doc";

static const char *mkd_doc_sgl_Kernel_program = R"doc()doc";

static const char *mkd_doc_sgl_Kernel_reflection = R"doc()doc";

static const char *mkd_doc_sgl_Kernel_release_rhi_resources = R"doc()doc";

static const char *mkd_doc_sgl_KeyCode = R"doc(Keyboard key codes.)doc";

static const char *mkd_doc_sgl_KeyCode_a = R"doc()doc";

static const char *mkd_doc_sgl_KeyCode_apostrophe = R"doc()doc";

static const char *mkd_doc_sgl_KeyCode_b = R"doc()doc";

static const char *mkd_doc_sgl_KeyCode_backslash = R"doc()doc";

static const char *mkd_doc_sgl_KeyCode_backspace = R"doc()doc";

static const char *mkd_doc_sgl_KeyCode_c = R"doc()doc";

static const char *mkd_doc_sgl_KeyCode_caps_lock = R"doc()doc";

static const char *mkd_doc_sgl_KeyCode_comma = R"doc()doc";

static const char *mkd_doc_sgl_KeyCode_d = R"doc()doc";

static const char *mkd_doc_sgl_KeyCode_delete = R"doc()doc";

static const char *mkd_doc_sgl_KeyCode_down = R"doc()doc";

static const char *mkd_doc_sgl_KeyCode_e = R"doc()doc";

static const char *mkd_doc_sgl_KeyCode_end = R"doc()doc";

static const char *mkd_doc_sgl_KeyCode_enter = R"doc()doc";

static const char *mkd_doc_sgl_KeyCode_equal = R"doc()doc";

static const char *mkd_doc_sgl_KeyCode_escape = R"doc()doc";

static const char *mkd_doc_sgl_KeyCode_f = R"doc()doc";

static const char *mkd_doc_sgl_KeyCode_f1 = R"doc()doc";

static const char *mkd_doc_sgl_KeyCode_f10 = R"doc()doc";

static const char *mkd_doc_sgl_KeyCode_f11 = R"doc()doc";

static const char *mkd_doc_sgl_KeyCode_f12 = R"doc()doc";

static const char *mkd_doc_sgl_KeyCode_f2 = R"doc()doc";

static const char *mkd_doc_sgl_KeyCode_f3 = R"doc()doc";

static const char *mkd_doc_sgl_KeyCode_f4 = R"doc()doc";

static const char *mkd_doc_sgl_KeyCode_f5 = R"doc()doc";

static const char *mkd_doc_sgl_KeyCode_f6 = R"doc()doc";

static const char *mkd_doc_sgl_KeyCode_f7 = R"doc()doc";

static const char *mkd_doc_sgl_KeyCode_f8 = R"doc()doc";

static const char *mkd_doc_sgl_KeyCode_f9 = R"doc()doc";

static const char *mkd_doc_sgl_KeyCode_g = R"doc()doc";

static const char *mkd_doc_sgl_KeyCode_grave_accent = R"doc()doc";

static const char *mkd_doc_sgl_KeyCode_h = R"doc()doc";

static const char *mkd_doc_sgl_KeyCode_home = R"doc()doc";

static const char *mkd_doc_sgl_KeyCode_i = R"doc()doc";

static const char *mkd_doc_sgl_KeyCode_info = R"doc()doc";

static const char *mkd_doc_sgl_KeyCode_insert = R"doc()doc";

static const char *mkd_doc_sgl_KeyCode_j = R"doc()doc";

static const char *mkd_doc_sgl_KeyCode_k = R"doc()doc";

static const char *mkd_doc_sgl_KeyCode_key0 = R"doc()doc";

static const char *mkd_doc_sgl_KeyCode_key1 = R"doc()doc";

static const char *mkd_doc_sgl_KeyCode_key2 = R"doc()doc";

static const char *mkd_doc_sgl_KeyCode_key3 = R"doc()doc";

static const char *mkd_doc_sgl_KeyCode_key4 = R"doc()doc";

static const char *mkd_doc_sgl_KeyCode_key5 = R"doc()doc";

static const char *mkd_doc_sgl_KeyCode_key6 = R"doc()doc";

static const char *mkd_doc_sgl_KeyCode_key7 = R"doc()doc";

static const char *mkd_doc_sgl_KeyCode_key8 = R"doc()doc";

static const char *mkd_doc_sgl_KeyCode_key9 = R"doc()doc";

static const char *mkd_doc_sgl_KeyCode_keypad0 = R"doc()doc";

static const char *mkd_doc_sgl_KeyCode_keypad1 = R"doc()doc";

static const char *mkd_doc_sgl_KeyCode_keypad2 = R"doc()doc";

static const char *mkd_doc_sgl_KeyCode_keypad3 = R"doc()doc";

static const char *mkd_doc_sgl_KeyCode_keypad4 = R"doc()doc";

static const char *mkd_doc_sgl_KeyCode_keypad5 = R"doc()doc";

static const char *mkd_doc_sgl_KeyCode_keypad6 = R"doc()doc";

static const char *mkd_doc_sgl_KeyCode_keypad7 = R"doc()doc";

static const char *mkd_doc_sgl_KeyCode_keypad8 = R"doc()doc";

static const char *mkd_doc_sgl_KeyCode_keypad9 = R"doc()doc";

static const char *mkd_doc_sgl_KeyCode_keypad_add = R"doc()doc";

static const char *mkd_doc_sgl_KeyCode_keypad_del = R"doc()doc";

static const char *mkd_doc_sgl_KeyCode_keypad_divide = R"doc()doc";

static const char *mkd_doc_sgl_KeyCode_keypad_enter = R"doc()doc";

static const char *mkd_doc_sgl_KeyCode_keypad_equal = R"doc()doc";

static const char *mkd_doc_sgl_KeyCode_keypad_multiply = R"doc()doc";

static const char *mkd_doc_sgl_KeyCode_keypad_subtract = R"doc()doc";

static const char *mkd_doc_sgl_KeyCode_l = R"doc()doc";

static const char *mkd_doc_sgl_KeyCode_left = R"doc()doc";

static const char *mkd_doc_sgl_KeyCode_left_alt = R"doc()doc";

static const char *mkd_doc_sgl_KeyCode_left_bracket = R"doc()doc";

static const char *mkd_doc_sgl_KeyCode_left_control = R"doc()doc";

static const char *mkd_doc_sgl_KeyCode_left_shift = R"doc()doc";

static const char *mkd_doc_sgl_KeyCode_left_super = R"doc()doc";

static const char *mkd_doc_sgl_KeyCode_m = R"doc()doc";

static const char *mkd_doc_sgl_KeyCode_menu = R"doc()doc";

static const char *mkd_doc_sgl_KeyCode_minus = R"doc()doc";

static const char *mkd_doc_sgl_KeyCode_n = R"doc()doc";

static const char *mkd_doc_sgl_KeyCode_num_lock = R"doc()doc";

static const char *mkd_doc_sgl_KeyCode_o = R"doc()doc";

static const char *mkd_doc_sgl_KeyCode_p = R"doc()doc";

static const char *mkd_doc_sgl_KeyCode_page_down = R"doc()doc";

static const char *mkd_doc_sgl_KeyCode_page_up = R"doc()doc";

static const char *mkd_doc_sgl_KeyCode_pause = R"doc()doc";

static const char *mkd_doc_sgl_KeyCode_period = R"doc()doc";

static const char *mkd_doc_sgl_KeyCode_print_screen = R"doc()doc";

static const char *mkd_doc_sgl_KeyCode_q = R"doc()doc";

static const char *mkd_doc_sgl_KeyCode_r = R"doc()doc";

static const char *mkd_doc_sgl_KeyCode_right = R"doc()doc";

static const char *mkd_doc_sgl_KeyCode_right_alt = R"doc()doc";

static const char *mkd_doc_sgl_KeyCode_right_bracket = R"doc()doc";

static const char *mkd_doc_sgl_KeyCode_right_control = R"doc()doc";

static const char *mkd_doc_sgl_KeyCode_right_shift = R"doc()doc";

static const char *mkd_doc_sgl_KeyCode_right_super = R"doc()doc";

static const char *mkd_doc_sgl_KeyCode_s = R"doc()doc";

static const char *mkd_doc_sgl_KeyCode_scroll_lock = R"doc()doc";

static const char *mkd_doc_sgl_KeyCode_semicolon = R"doc()doc";

static const char *mkd_doc_sgl_KeyCode_slash = R"doc()doc";

static const char *mkd_doc_sgl_KeyCode_space = R"doc()doc";

static const char *mkd_doc_sgl_KeyCode_t = R"doc()doc";

static const char *mkd_doc_sgl_KeyCode_tab = R"doc()doc";

static const char *mkd_doc_sgl_KeyCode_u = R"doc()doc";

static const char *mkd_doc_sgl_KeyCode_unknown = R"doc()doc";

static const char *mkd_doc_sgl_KeyCode_up = R"doc()doc";

static const char *mkd_doc_sgl_KeyCode_v = R"doc()doc";

static const char *mkd_doc_sgl_KeyCode_w = R"doc()doc";

static const char *mkd_doc_sgl_KeyCode_world_1 = R"doc()doc";

static const char *mkd_doc_sgl_KeyCode_world_2 = R"doc()doc";

static const char *mkd_doc_sgl_KeyCode_x = R"doc()doc";

static const char *mkd_doc_sgl_KeyCode_y = R"doc()doc";

static const char *mkd_doc_sgl_KeyCode_z = R"doc()doc";

static const char *mkd_doc_sgl_KeyModifier = R"doc(Keyboard modifiers.)doc";

static const char *mkd_doc_sgl_KeyModifierFlags = R"doc(Keyboard modifier flags.)doc";

static const char *mkd_doc_sgl_KeyModifierFlags_alt = R"doc()doc";

static const char *mkd_doc_sgl_KeyModifierFlags_ctrl = R"doc()doc";

static const char *mkd_doc_sgl_KeyModifierFlags_info = R"doc()doc";

static const char *mkd_doc_sgl_KeyModifierFlags_none = R"doc()doc";

static const char *mkd_doc_sgl_KeyModifierFlags_shift = R"doc()doc";

static const char *mkd_doc_sgl_KeyModifier_alt = R"doc()doc";

static const char *mkd_doc_sgl_KeyModifier_ctrl = R"doc()doc";

static const char *mkd_doc_sgl_KeyModifier_info = R"doc()doc";

static const char *mkd_doc_sgl_KeyModifier_shift = R"doc()doc";

static const char *mkd_doc_sgl_KeyboardEvent = R"doc(Keyboard event.)doc";

static const char *mkd_doc_sgl_KeyboardEventType = R"doc(Keyboard event types.)doc";

static const char *mkd_doc_sgl_KeyboardEventType_info = R"doc()doc";

static const char *mkd_doc_sgl_KeyboardEventType_input = R"doc(Character input.)doc";

static const char *mkd_doc_sgl_KeyboardEventType_key_press = R"doc(Key was pressed.)doc";

static const char *mkd_doc_sgl_KeyboardEventType_key_release = R"doc(Key was released.)doc";

static const char *mkd_doc_sgl_KeyboardEventType_key_repeat = R"doc(Key is repeatedly down.)doc";

static const char *mkd_doc_sgl_KeyboardEvent_codepoint = R"doc(UTF-32 codepoint for input events.)doc";

static const char *mkd_doc_sgl_KeyboardEvent_has_modifier = R"doc(Returns true if the specified modifier is set.)doc";

static const char *mkd_doc_sgl_KeyboardEvent_is_input = R"doc(Returns true if this event is an input event.)doc";

static const char *mkd_doc_sgl_KeyboardEvent_is_key_press = R"doc(Returns true if this event is a key press event.)doc";

static const char *mkd_doc_sgl_KeyboardEvent_is_key_release = R"doc(Returns true if this event is a key release event.)doc";

static const char *mkd_doc_sgl_KeyboardEvent_is_key_repeat = R"doc(Returns true if this event is a key repeat event.)doc";

static const char *mkd_doc_sgl_KeyboardEvent_key = R"doc(The key that was pressed/released/repeated.)doc";

static const char *mkd_doc_sgl_KeyboardEvent_mods = R"doc(Keyboard modifier flags.)doc";

static const char *mkd_doc_sgl_KeyboardEvent_to_string = R"doc()doc";

static const char *mkd_doc_sgl_KeyboardEvent_type = R"doc(The event type.)doc";

static const char *mkd_doc_sgl_LMDBCache =
R"doc(LMDB-based persistent cache.

This class provides a simple key-value cache that stores its data in
an LMDB database on disk.

It supports basic operations such as setting, getting, and deleting
entries.

Eviction uses an LRU policy and is triggered when the cache size
exceeds the eviction threshold.

Multiple processes may share a cache on a local filesystem. Remote
filesystems are unsupported.

Read transactions own their reader slots; no reader state is retained
in thread-local storage.)doc";

static const char *mkd_doc_sgl_LMDBCache_DB = R"doc()doc";

static const char *mkd_doc_sgl_LMDBCache_DB_dbi_data = R"doc()doc";

static const char *mkd_doc_sgl_LMDBCache_DB_dbi_meta = R"doc()doc";

static const char *mkd_doc_sgl_LMDBCache_DB_env = R"doc()doc";

static const char *mkd_doc_sgl_LMDBCache_LMDBCache =
R"doc(Constructor. Open the cache at the specified path. Instances sharing
an open environment in this process must use matching max_size and
nosync options. Different options may be used after the last instance
closes the environment. Throws on error.

Args:
    path: Path to the cache directory.
    options: Cache options.

)doc";

static const char *mkd_doc_sgl_LMDBCache_LMDBCache_2 = R"doc()doc";

static const char *mkd_doc_sgl_LMDBCache_LMDBCache_3 = R"doc()doc";

static const char *mkd_doc_sgl_LMDBCache_Options = R"doc()doc";

static const char *mkd_doc_sgl_LMDBCache_Options_eviction_target =
R"doc(Eviction target in percent (0-100). When eviction is triggered,
entries are evicted until the cache size is below this percentage of
the maximum size.)doc";

static const char *mkd_doc_sgl_LMDBCache_Options_eviction_threshold =
R"doc(Eviction threshold in percent (0-100). When the cache size exceeds
this percentage of the maximum size, eviction is triggered.)doc";

static const char *mkd_doc_sgl_LMDBCache_Options_max_size = R"doc(Maximum size of the cache on disk.)doc";

static const char *mkd_doc_sgl_LMDBCache_Options_nosync =
R"doc(Disable synchronous writes to improve performance at the cost of
potential data loss in case of a crash. This is equivalent to opening
the LMDB environment with the `MDB_NOSYNC` flag.)doc";

static const char *mkd_doc_sgl_LMDBCache_Stats = R"doc()doc";

static const char *mkd_doc_sgl_LMDBCache_Stats_entries = R"doc(Number of entries in the cache.)doc";

static const char *mkd_doc_sgl_LMDBCache_Stats_evictions = R"doc(Eviction count (number of entries evicted since opening).)doc";

static const char *mkd_doc_sgl_LMDBCache_Stats_size = R"doc(Total size of all entries in the cache.)doc";

static const char *mkd_doc_sgl_LMDBCache_Usage = R"doc()doc";

static const char *mkd_doc_sgl_LMDBCache_Usage_committed_size = R"doc(Committed size in bytes (current size on disk).)doc";

static const char *mkd_doc_sgl_LMDBCache_Usage_reserved_size = R"doc(Reserved size in bytes (maximum size on disk).)doc";

static const char *mkd_doc_sgl_LMDBCache_Usage_used_size = R"doc(Used size in bytes (storing active entries).)doc";

static const char *mkd_doc_sgl_LMDBCache_class_name = R"doc()doc";

static const char *mkd_doc_sgl_LMDBCache_close_db = R"doc()doc";

static const char *mkd_doc_sgl_LMDBCache_del =
R"doc(Delete a value from the cache. Throws on error.

Args:
    key_data: Pointer to the key data.
    key_size: Size of the key data.

Returns:
    True if the key was found and deleted, false if the key was not
    found.

)doc";

static const char *mkd_doc_sgl_LMDBCache_del_2 =
R"doc(Delete a value from the cache. Throws on error.

Args:
    key: Key.

Returns:
    True if the key was found and deleted, false if the key was not
    found.

)doc";

static const char *mkd_doc_sgl_LMDBCache_evict = R"doc()doc";

static const char *mkd_doc_sgl_LMDBCache_for_each =
R"doc(Iterate over all entries in the cache. The callback receives the key
and value as spans. Throws on error.

Args:
    callback: Function to call for each entry.

)doc";

static const char *mkd_doc_sgl_LMDBCache_for_each_impl = R"doc()doc";

static const char *mkd_doc_sgl_LMDBCache_get =
R"doc(Get a value from the cache. Throws on error.

Args:
    key_data: Pointer to the key data.
    key_size: Size of the key data.
    write_value_func: Function to write the value data.
    user_data: User data passed to the write_value_func.

Returns:
    True if the key was found, false otherwise.

)doc";

static const char *mkd_doc_sgl_LMDBCache_get_2 =
R"doc(Get a value from the cache. Throws on error.

Args:
    key: Key.
    value: Vector to store the value.

Returns:
    True if the key was found, false otherwise.

)doc";

static const char *mkd_doc_sgl_LMDBCache_get_impl = R"doc()doc";

static const char *mkd_doc_sgl_LMDBCache_get_readonly =
R"doc(Get a value from the cache without updating its last-access metadata.
Throws on error.

Args:
    key_data: Pointer to the key data.
    key_size: Size of the key data.
    write_value_func: Function to write the value data.
    user_data: User data passed to the write_value_func.

Returns:
    True if the key was found, false otherwise.

)doc";

static const char *mkd_doc_sgl_LMDBCache_get_readonly_2 =
R"doc(Get a value from the cache without updating its last-access metadata.
Throws on error.

Args:
    key: Key.
    value: Vector to store the value.

Returns:
    True if the key was found, false otherwise.

)doc";

static const char *mkd_doc_sgl_LMDBCache_m_db = R"doc()doc";

static const char *mkd_doc_sgl_LMDBCache_m_evict_mutex = R"doc()doc";

static const char *mkd_doc_sgl_LMDBCache_m_eviction_target_size = R"doc()doc";

static const char *mkd_doc_sgl_LMDBCache_m_eviction_threshold_size = R"doc()doc";

static const char *mkd_doc_sgl_LMDBCache_m_evictions = R"doc()doc";

static const char *mkd_doc_sgl_LMDBCache_m_max_key_size = R"doc()doc";

static const char *mkd_doc_sgl_LMDBCache_max_key_size = R"doc(Maximum key size supported by the database.)doc";

static const char *mkd_doc_sgl_LMDBCache_open_db = R"doc()doc";

static const char *mkd_doc_sgl_LMDBCache_operator_assign = R"doc()doc";

static const char *mkd_doc_sgl_LMDBCache_operator_assign_2 = R"doc()doc";

static const char *mkd_doc_sgl_LMDBCache_set =
R"doc(Set a value in the cache. Throws on error.

Args:
    key_data: Pointer to the key data.
    key_size: Size of the key data.
    value_data: Pointer to the value data.
    value_size: Size of the value data.

)doc";

static const char *mkd_doc_sgl_LMDBCache_set_2 =
R"doc(Set a value in the cache. Throws on error.

Args:
    key: Key.
    value: Value.

)doc";

static const char *mkd_doc_sgl_LMDBCache_stats = R"doc()doc";

static const char *mkd_doc_sgl_LMDBCache_touch =
R"doc(Update an entry's last-access metadata without reading its value.
Throws on error.

Args:
    key_data: Pointer to the key data.
    key_size: Size of the key data.

Returns:
    True if the key was found and touched, false otherwise.

)doc";

static const char *mkd_doc_sgl_LMDBCache_touch_2 =
R"doc(Update an entry's last-access metadata. Throws on error.

Args:
    key: Key.

Returns:
    True if the key was found and touched, false otherwise.

)doc";

static const char *mkd_doc_sgl_LMDBCache_usage = R"doc()doc";

static const char *mkd_doc_sgl_LMDBException = R"doc(Exception class for LMDB errors.)doc";

static const char *mkd_doc_sgl_LMDBException_LMDBException = R"doc()doc";

static const char *mkd_doc_sgl_LMDBException_error = R"doc()doc";

static const char *mkd_doc_sgl_LMDBException_m_error = R"doc()doc";

static const char *mkd_doc_sgl_LanczosFilter = R"doc()doc";

static const char *mkd_doc_sgl_LanczosFilter_LanczosFilter = R"doc()doc";

static const char *mkd_doc_sgl_LanczosFilter_eval = R"doc()doc";

static const char *mkd_doc_sgl_LanczosFilter_m_radius = R"doc()doc";

static const char *mkd_doc_sgl_LanczosFilter_radius = R"doc()doc";

static const char *mkd_doc_sgl_LinearSweptSpheresEndCapsMode = R"doc()doc";

static const char *mkd_doc_sgl_LinearSweptSpheresEndCapsMode_chained = R"doc()doc";

static const char *mkd_doc_sgl_LinearSweptSpheresEndCapsMode_info = R"doc()doc";

static const char *mkd_doc_sgl_LinearSweptSpheresEndCapsMode_none = R"doc()doc";

static const char *mkd_doc_sgl_LinearSweptSpheresIndexingMode = R"doc()doc";

static const char *mkd_doc_sgl_LinearSweptSpheresIndexingMode_info = R"doc()doc";

static const char *mkd_doc_sgl_LinearSweptSpheresIndexingMode_list = R"doc()doc";

static const char *mkd_doc_sgl_LinearSweptSpheresIndexingMode_successive = R"doc()doc";

static const char *mkd_doc_sgl_LoadOp = R"doc()doc";

static const char *mkd_doc_sgl_LoadOp_clear = R"doc()doc";

static const char *mkd_doc_sgl_LoadOp_dont_care = R"doc()doc";

static const char *mkd_doc_sgl_LoadOp_info = R"doc()doc";

static const char *mkd_doc_sgl_LoadOp_load = R"doc()doc";

static const char *mkd_doc_sgl_LogFrequency = R"doc(Log frequency.)doc";

static const char *mkd_doc_sgl_LogFrequency_always = R"doc(Log the message every time.)doc";

static const char *mkd_doc_sgl_LogFrequency_once = R"doc(Log the message only once.)doc";

static const char *mkd_doc_sgl_LogLevel = R"doc(Log level.)doc";

static const char *mkd_doc_sgl_LogLevel_debug = R"doc()doc";

static const char *mkd_doc_sgl_LogLevel_error = R"doc()doc";

static const char *mkd_doc_sgl_LogLevel_fatal = R"doc()doc";

static const char *mkd_doc_sgl_LogLevel_info = R"doc()doc";

static const char *mkd_doc_sgl_LogLevel_none = R"doc()doc";

static const char *mkd_doc_sgl_LogLevel_warn = R"doc()doc";

static const char *mkd_doc_sgl_Logger =
R"doc(Diagnostic logger. Emission is noexcept: output exceptions are
suppressed, while formatting and other internal exceptions invoke
std::terminate with the active exception available to a handler.
Configuration operations may throw. Exceptions while evaluating
arguments before a logging call are the caller's responsibility.)doc";

static const char *mkd_doc_sgl_LoggerOutput =
R"doc(Abstract base class for logger outputs.

Implementations must be thread-safe. A LoggerOutput can be shared by
multiple loggers, and write() may be called concurrently from multiple
threads. Outputs may throw; Logger suppresses each output's exception
and continues with the remaining outputs. Direct calls to write() are
not covered by Logger's nonthrowing guarantee.)doc";

static const char *mkd_doc_sgl_LoggerOutput_class_name = R"doc()doc";

static const char *mkd_doc_sgl_LoggerOutput_write =
R"doc(Write a log message.

Args:
    level: The log level.
    module: The module name.
    msg: The message.

)doc";

static const char *mkd_doc_sgl_Logger_Logger =
R"doc(Constructor.

Args:
    level: The log level to use (messages with level >= this will be
           logged).
    name: The name of the logger.
    use_default_outputs: Whether to use the default outputs (console +
                         debug console on windows).

)doc";

static const char *mkd_doc_sgl_Logger_add_console_output =
R"doc(Add a console logger output.

Args:
    colored: Whether to use colored output.

Returns:
    The created logger output.

)doc";

static const char *mkd_doc_sgl_Logger_add_debug_console_output =
R"doc(Add a debug console logger output (Windows only).

Returns:
    The created logger output.

)doc";

static const char *mkd_doc_sgl_Logger_add_file_output =
R"doc(Add a file logger output.

Args:
    path: The path to the log file.

Returns:
    The created logger output.

)doc";

static const char *mkd_doc_sgl_Logger_add_output =
R"doc(Add a logger output.

Args:
    output: The logger output to add.

)doc";

static const char *mkd_doc_sgl_Logger_class_name = R"doc()doc";

static const char *mkd_doc_sgl_Logger_create = R"doc()doc";

static const char *mkd_doc_sgl_Logger_debug = R"doc()doc";

static const char *mkd_doc_sgl_Logger_debug_2 = R"doc()doc";

static const char *mkd_doc_sgl_Logger_debug_once = R"doc()doc";

static const char *mkd_doc_sgl_Logger_debug_once_2 = R"doc()doc";

static const char *mkd_doc_sgl_Logger_error = R"doc()doc";

static const char *mkd_doc_sgl_Logger_error_2 = R"doc()doc";

static const char *mkd_doc_sgl_Logger_error_once = R"doc()doc";

static const char *mkd_doc_sgl_Logger_error_once_2 = R"doc()doc";

static const char *mkd_doc_sgl_Logger_fatal = R"doc()doc";

static const char *mkd_doc_sgl_Logger_fatal_2 = R"doc()doc";

static const char *mkd_doc_sgl_Logger_fatal_once = R"doc()doc";

static const char *mkd_doc_sgl_Logger_fatal_once_2 = R"doc()doc";

static const char *mkd_doc_sgl_Logger_get =
R"doc(Returns the lazily initialized global logger instance. Initialization
failure or a call after static_shutdown() begins invokes
std::terminate. The active exception can be inspected by an
application-installed termination handler. Concurrent first use is
supported; shutdown must be synchronized with all logger users.

)doc";

static const char *mkd_doc_sgl_Logger_info = R"doc()doc";

static const char *mkd_doc_sgl_Logger_info_2 = R"doc()doc";

static const char *mkd_doc_sgl_Logger_info_once = R"doc()doc";

static const char *mkd_doc_sgl_Logger_info_once_2 = R"doc()doc";

static const char *mkd_doc_sgl_Logger_is_duplicate = R"doc(Checks if the given message has already been logged.)doc";

static const char *mkd_doc_sgl_Logger_level = R"doc(The log level.)doc";

static const char *mkd_doc_sgl_Logger_log =
R"doc(Log a message without propagating exceptions. Output exceptions are
suppressed so the remaining outputs are still attempted. Other
internal exceptions invoke std::terminate. Output failures are not
logged recursively. Once messages are recorded before delivery and are
not retried if an output fails.

Args:
    level: The log level.
    msg: The message.
    frequency: The log frequency.

)doc";

static const char *mkd_doc_sgl_Logger_m_level = R"doc()doc";

static const char *mkd_doc_sgl_Logger_m_messages = R"doc()doc";

static const char *mkd_doc_sgl_Logger_m_mutex = R"doc()doc";

static const char *mkd_doc_sgl_Logger_m_name = R"doc()doc";

static const char *mkd_doc_sgl_Logger_m_outputs = R"doc()doc";

static const char *mkd_doc_sgl_Logger_mutate_outputs =
R"doc(Applies a copy-on-write mutation without copying or destroying output
references while locked. The mutator returns true if the copied set
changed and may be called again after a publication race.

)doc";

static const char *mkd_doc_sgl_Logger_name = R"doc(The name of the logger.)doc";

static const char *mkd_doc_sgl_Logger_output_snapshot = R"doc(Returns the current immutable output set.)doc";

static const char *mkd_doc_sgl_Logger_publish_outputs =
R"doc(Publishes an immutable output set and retires the previous set after
unlocking.

)doc";

static const char *mkd_doc_sgl_Logger_remove_all_outputs = R"doc(Remove all logger outputs.)doc";

static const char *mkd_doc_sgl_Logger_remove_output =
R"doc(Remove a logger output.

Args:
    output: The logger output to remove.

)doc";

static const char *mkd_doc_sgl_Logger_set_level = R"doc()doc";

static const char *mkd_doc_sgl_Logger_set_name = R"doc()doc";

static const char *mkd_doc_sgl_Logger_should_log = R"doc(Returns true if a message at the given level should be logged.)doc";

static const char *mkd_doc_sgl_Logger_static_init = R"doc()doc";

static const char *mkd_doc_sgl_Logger_static_shutdown = R"doc()doc";

static const char *mkd_doc_sgl_Logger_use_same_outputs =
R"doc(Use the same outputs as the given logger.

Args:
    other: Logger to copy outputs from.

)doc";

static const char *mkd_doc_sgl_Logger_warn = R"doc()doc";

static const char *mkd_doc_sgl_Logger_warn_2 = R"doc()doc";

static const char *mkd_doc_sgl_Logger_warn_once = R"doc()doc";

static const char *mkd_doc_sgl_Logger_warn_once_2 = R"doc()doc";

static const char *mkd_doc_sgl_LogicOp = R"doc()doc";

static const char *mkd_doc_sgl_LogicOp_info = R"doc()doc";

static const char *mkd_doc_sgl_LogicOp_no_op = R"doc()doc";

static const char *mkd_doc_sgl_MemoryMappedFile = R"doc(Utility class for reading memory-mapped files.)doc";

static const char *mkd_doc_sgl_MemoryMappedFileStream = R"doc()doc";

static const char *mkd_doc_sgl_MemoryMappedFileStream_MemoryMappedFileStream = R"doc()doc";

static const char *mkd_doc_sgl_MemoryMappedFileStream_class_name = R"doc()doc";

static const char *mkd_doc_sgl_MemoryMappedFileStream_m_file = R"doc()doc";

static const char *mkd_doc_sgl_MemoryMappedFileStream_m_path = R"doc()doc";

static const char *mkd_doc_sgl_MemoryMappedFileStream_path = R"doc()doc";

static const char *mkd_doc_sgl_MemoryMappedFileStream_to_string = R"doc()doc";

static const char *mkd_doc_sgl_MemoryMappedFile_AccessHint = R"doc()doc";

static const char *mkd_doc_sgl_MemoryMappedFile_AccessHint_normal = R"doc(Good overall performance.)doc";

static const char *mkd_doc_sgl_MemoryMappedFile_AccessHint_random = R"doc(Good for random access.)doc";

static const char *mkd_doc_sgl_MemoryMappedFile_AccessHint_sequential = R"doc(Read file once with few seeks.)doc";

static const char *mkd_doc_sgl_MemoryMappedFile_MemoryMappedFile = R"doc(Default constructor. Use open() for opening a file.)doc";

static const char *mkd_doc_sgl_MemoryMappedFile_MemoryMappedFile_2 =
R"doc(Constructor opening a file. Use is_open() to check if successful.

Args:
    path: Path to open.
    mapped_size: Number of bytes to map into memory (automatically
                 clamped to the file size).
    access_hint: Hint on how memory is accessed.

)doc";

static const char *mkd_doc_sgl_MemoryMappedFile_MemoryMappedFile_3 = R"doc()doc";

static const char *mkd_doc_sgl_MemoryMappedFile_MemoryMappedFile_4 = R"doc()doc";

static const char *mkd_doc_sgl_MemoryMappedFile_close = R"doc(Close the file.)doc";

static const char *mkd_doc_sgl_MemoryMappedFile_data = R"doc(Get the mapped data.)doc";

static const char *mkd_doc_sgl_MemoryMappedFile_is_open = R"doc(True, if file successfully opened.)doc";

static const char *mkd_doc_sgl_MemoryMappedFile_m_access_hint = R"doc()doc";

static const char *mkd_doc_sgl_MemoryMappedFile_m_file = R"doc()doc";

static const char *mkd_doc_sgl_MemoryMappedFile_m_mapped_data = R"doc()doc";

static const char *mkd_doc_sgl_MemoryMappedFile_m_mapped_file = R"doc()doc";

static const char *mkd_doc_sgl_MemoryMappedFile_m_mapped_size = R"doc()doc";

static const char *mkd_doc_sgl_MemoryMappedFile_m_path = R"doc()doc";

static const char *mkd_doc_sgl_MemoryMappedFile_m_size = R"doc()doc";

static const char *mkd_doc_sgl_MemoryMappedFile_mapped_size = R"doc(Get the mapped memory size in bytes.)doc";

static const char *mkd_doc_sgl_MemoryMappedFile_open =
R"doc(Open a file.

Args:
    path: Path to open.
    mapped_size: Number of bytes to map into memory (automatically
                 clamped to the file size).
    access_hint: Hint on how memory is accessed.

Returns:
    True if file was successfully opened.

)doc";

static const char *mkd_doc_sgl_MemoryMappedFile_operator_assign = R"doc()doc";

static const char *mkd_doc_sgl_MemoryMappedFile_operator_assign_2 = R"doc()doc";

static const char *mkd_doc_sgl_MemoryMappedFile_page_size = R"doc(Get the OS page size (for remap).)doc";

static const char *mkd_doc_sgl_MemoryMappedFile_remap =
R"doc(Replace mapping by a new one of the same file.

Args:
    offset: Offset from start of the file in bytes (must be multiple
            of page size).
    mapped_size: Size of mapping in bytes.

Returns:
    True if successful.

)doc";

static const char *mkd_doc_sgl_MemoryMappedFile_size = R"doc(Get the file size in bytes.)doc";

static const char *mkd_doc_sgl_MemoryStream = R"doc()doc";

static const char *mkd_doc_sgl_MemoryStream_MemoryStream = R"doc(Create a read/write memory stream with the given initial capacity.)doc";

static const char *mkd_doc_sgl_MemoryStream_MemoryStream_2 = R"doc(Create a read-only memory stream from an existing buffer.)doc";

static const char *mkd_doc_sgl_MemoryStream_MemoryStream_3 = R"doc(Create a read/write memory stream from an existing buffer.)doc";

static const char *mkd_doc_sgl_MemoryStream_capacity = R"doc(Return the current capacity of the underlying buffer.)doc";

static const char *mkd_doc_sgl_MemoryStream_class_name = R"doc()doc";

static const char *mkd_doc_sgl_MemoryStream_close = R"doc()doc";

static const char *mkd_doc_sgl_MemoryStream_data = R"doc(Return the underlying raw buffer.)doc";

static const char *mkd_doc_sgl_MemoryStream_flush = R"doc()doc";

static const char *mkd_doc_sgl_MemoryStream_is_open = R"doc()doc";

static const char *mkd_doc_sgl_MemoryStream_is_readable = R"doc()doc";

static const char *mkd_doc_sgl_MemoryStream_is_writable = R"doc()doc";

static const char *mkd_doc_sgl_MemoryStream_m_capacity = R"doc(Current capacity of the underlying buffer.)doc";

static const char *mkd_doc_sgl_MemoryStream_m_data = R"doc(Pointer to the underlying buffer.)doc";

static const char *mkd_doc_sgl_MemoryStream_m_is_open = R"doc(True if the stream is open.)doc";

static const char *mkd_doc_sgl_MemoryStream_m_is_writable = R"doc(True if the stream is writable.)doc";

static const char *mkd_doc_sgl_MemoryStream_m_owns_data = R"doc(True if the stream owns the underlying buffer.)doc";

static const char *mkd_doc_sgl_MemoryStream_m_pos = R"doc(Current position in the stream.)doc";

static const char *mkd_doc_sgl_MemoryStream_m_size = R"doc(Current size of the stream.)doc";

static const char *mkd_doc_sgl_MemoryStream_owns_data = R"doc(Return true if stream owns the underlying buffer.)doc";

static const char *mkd_doc_sgl_MemoryStream_read = R"doc()doc";

static const char *mkd_doc_sgl_MemoryStream_resize = R"doc()doc";

static const char *mkd_doc_sgl_MemoryStream_seek = R"doc()doc";

static const char *mkd_doc_sgl_MemoryStream_size = R"doc()doc";

static const char *mkd_doc_sgl_MemoryStream_tell = R"doc()doc";

static const char *mkd_doc_sgl_MemoryStream_truncate = R"doc()doc";

static const char *mkd_doc_sgl_MemoryStream_write = R"doc()doc";

static const char *mkd_doc_sgl_MemoryType = R"doc()doc";

static const char *mkd_doc_sgl_MemoryType_device_local = R"doc()doc";

static const char *mkd_doc_sgl_MemoryType_info = R"doc()doc";

static const char *mkd_doc_sgl_MemoryType_read_back = R"doc()doc";

static const char *mkd_doc_sgl_MemoryType_upload = R"doc()doc";

static const char *mkd_doc_sgl_Micromap = R"doc()doc";

static const char *mkd_doc_sgl_MicromapBuildDesc = R"doc()doc";

static const char *mkd_doc_sgl_MicromapBuildDescConverter = R"doc()doc";

static const char *mkd_doc_sgl_MicromapBuildDescConverter_MicromapBuildDescConverter = R"doc()doc";

static const char *mkd_doc_sgl_MicromapBuildDescConverter_rhi_desc = R"doc()doc";

static const char *mkd_doc_sgl_MicromapBuildDescConverter_rhi_histogram = R"doc()doc";

static const char *mkd_doc_sgl_MicromapBuildDesc_data_buffer = R"doc()doc";

static const char *mkd_doc_sgl_MicromapBuildDesc_descriptor_buffer = R"doc()doc";

static const char *mkd_doc_sgl_MicromapBuildDesc_descriptor_stride = R"doc()doc";

static const char *mkd_doc_sgl_MicromapBuildDesc_flags = R"doc()doc";

static const char *mkd_doc_sgl_MicromapBuildDesc_histogram = R"doc()doc";

static const char *mkd_doc_sgl_MicromapBuildDesc_type = R"doc()doc";

static const char *mkd_doc_sgl_MicromapBuildFlags = R"doc()doc";

static const char *mkd_doc_sgl_MicromapBuildFlags_allow_compaction = R"doc()doc";

static const char *mkd_doc_sgl_MicromapBuildFlags_info = R"doc()doc";

static const char *mkd_doc_sgl_MicromapBuildFlags_none = R"doc()doc";

static const char *mkd_doc_sgl_MicromapBuildFlags_prefer_fast_build = R"doc()doc";

static const char *mkd_doc_sgl_MicromapBuildFlags_prefer_fast_trace = R"doc()doc";

static const char *mkd_doc_sgl_MicromapDesc = R"doc()doc";

static const char *mkd_doc_sgl_MicromapDesc_flags = R"doc()doc";

static const char *mkd_doc_sgl_MicromapDesc_label = R"doc()doc";

static const char *mkd_doc_sgl_MicromapDesc_size = R"doc()doc";

static const char *mkd_doc_sgl_MicromapDesc_type = R"doc()doc";

static const char *mkd_doc_sgl_MicromapIndexFormat = R"doc()doc";

static const char *mkd_doc_sgl_MicromapIndexFormat_info = R"doc()doc";

static const char *mkd_doc_sgl_MicromapIndexFormat_none = R"doc()doc";

static const char *mkd_doc_sgl_MicromapIndexFormat_uint16 = R"doc()doc";

static const char *mkd_doc_sgl_MicromapIndexFormat_uint32 = R"doc()doc";

static const char *mkd_doc_sgl_MicromapIndexingMode = R"doc()doc";

static const char *mkd_doc_sgl_MicromapIndexingMode_indexed = R"doc()doc";

static const char *mkd_doc_sgl_MicromapIndexingMode_info = R"doc()doc";

static const char *mkd_doc_sgl_MicromapIndexingMode_linear = R"doc()doc";

static const char *mkd_doc_sgl_MicromapSizes = R"doc()doc";

static const char *mkd_doc_sgl_MicromapSizes_micromap_size = R"doc()doc";

static const char *mkd_doc_sgl_MicromapSizes_scratch_size = R"doc()doc";

static const char *mkd_doc_sgl_MicromapType = R"doc()doc";

static const char *mkd_doc_sgl_MicromapType_info = R"doc()doc";

static const char *mkd_doc_sgl_MicromapType_opacity = R"doc()doc";

static const char *mkd_doc_sgl_MicromapUsageCount = R"doc()doc";

static const char *mkd_doc_sgl_MicromapUsageCount_count = R"doc()doc";

static const char *mkd_doc_sgl_MicromapUsageCount_format = R"doc()doc";

static const char *mkd_doc_sgl_MicromapUsageCount_subdivision_level = R"doc()doc";

static const char *mkd_doc_sgl_Micromap_Micromap = R"doc()doc";

static const char *mkd_doc_sgl_Micromap_class_name = R"doc()doc";

static const char *mkd_doc_sgl_Micromap_desc = R"doc()doc";

static const char *mkd_doc_sgl_Micromap_device_address = R"doc()doc";

static const char *mkd_doc_sgl_Micromap_m_desc = R"doc()doc";

static const char *mkd_doc_sgl_Micromap_m_rhi_micromap = R"doc()doc";

static const char *mkd_doc_sgl_Micromap_release_rhi_resources = R"doc()doc";

static const char *mkd_doc_sgl_Micromap_rhi_micromap = R"doc()doc";

static const char *mkd_doc_sgl_Micromap_rhi_resource = R"doc()doc";

static const char *mkd_doc_sgl_Micromap_to_string = R"doc()doc";

static const char *mkd_doc_sgl_MitchellFilter = R"doc()doc";

static const char *mkd_doc_sgl_MitchellFilter_MitchellFilter = R"doc()doc";

static const char *mkd_doc_sgl_MitchellFilter_b = R"doc()doc";

static const char *mkd_doc_sgl_MitchellFilter_c = R"doc()doc";

static const char *mkd_doc_sgl_MitchellFilter_eval = R"doc()doc";

static const char *mkd_doc_sgl_MitchellFilter_m_b = R"doc()doc";

static const char *mkd_doc_sgl_MitchellFilter_m_c = R"doc()doc";

static const char *mkd_doc_sgl_MitchellFilter_radius = R"doc()doc";

static const char *mkd_doc_sgl_ModifierID = R"doc()doc";

static const char *mkd_doc_sgl_ModifierID_const = R"doc()doc";

static const char *mkd_doc_sgl_ModifierID_differentiable = R"doc()doc";

static const char *mkd_doc_sgl_ModifierID_export = R"doc()doc";

static const char *mkd_doc_sgl_ModifierID_extern = R"doc()doc";

static const char *mkd_doc_sgl_ModifierID_in = R"doc()doc";

static const char *mkd_doc_sgl_ModifierID_info = R"doc()doc";

static const char *mkd_doc_sgl_ModifierID_inout = R"doc()doc";

static const char *mkd_doc_sgl_ModifierID_mutating = R"doc()doc";

static const char *mkd_doc_sgl_ModifierID_nodiff = R"doc()doc";

static const char *mkd_doc_sgl_ModifierID_out = R"doc()doc";

static const char *mkd_doc_sgl_ModifierID_shared = R"doc()doc";

static const char *mkd_doc_sgl_ModifierID_static = R"doc()doc";

static const char *mkd_doc_sgl_MouseButton = R"doc(Mouse buttons.)doc";

static const char *mkd_doc_sgl_MouseButton_info = R"doc()doc";

static const char *mkd_doc_sgl_MouseButton_left = R"doc()doc";

static const char *mkd_doc_sgl_MouseButton_middle = R"doc()doc";

static const char *mkd_doc_sgl_MouseButton_right = R"doc()doc";

static const char *mkd_doc_sgl_MouseButton_unknown = R"doc()doc";

static const char *mkd_doc_sgl_MouseEvent = R"doc(Mouse event.)doc";

static const char *mkd_doc_sgl_MouseEventType = R"doc(Mouse event types.)doc";

static const char *mkd_doc_sgl_MouseEventType_button_down = R"doc(Mouse button was pressed.)doc";

static const char *mkd_doc_sgl_MouseEventType_button_up = R"doc(Mouse button was released.)doc";

static const char *mkd_doc_sgl_MouseEventType_info = R"doc()doc";

static const char *mkd_doc_sgl_MouseEventType_move = R"doc(Mouse cursor position changed.)doc";

static const char *mkd_doc_sgl_MouseEventType_scroll = R"doc(Mouse wheel was scrolled.)doc";

static const char *mkd_doc_sgl_MouseEvent_button = R"doc(The mouse button that was pressed/released.)doc";

static const char *mkd_doc_sgl_MouseEvent_has_modifier = R"doc(Returns true if the specified modifier is set.)doc";

static const char *mkd_doc_sgl_MouseEvent_is_button_down = R"doc(Returns true if this event is a mouse button down event.)doc";

static const char *mkd_doc_sgl_MouseEvent_is_button_up = R"doc(Returns true if this event is a mouse button up event.)doc";

static const char *mkd_doc_sgl_MouseEvent_is_move = R"doc(Returns true if this event is a mouse move event.)doc";

static const char *mkd_doc_sgl_MouseEvent_is_scroll = R"doc(Returns true if this event is a mouse scroll event.)doc";

static const char *mkd_doc_sgl_MouseEvent_mods = R"doc(Keyboard modifier flags.)doc";

static const char *mkd_doc_sgl_MouseEvent_pos = R"doc(The mouse position.)doc";

static const char *mkd_doc_sgl_MouseEvent_scroll = R"doc(The scroll offset.)doc";

static const char *mkd_doc_sgl_MouseEvent_to_string = R"doc()doc";

static const char *mkd_doc_sgl_MouseEvent_type = R"doc(The event type.)doc";

static const char *mkd_doc_sgl_MultisampleDesc = R"doc()doc";

static const char *mkd_doc_sgl_MultisampleDesc_alpha_to_coverage_enable = R"doc()doc";

static const char *mkd_doc_sgl_MultisampleDesc_alpha_to_one_enable = R"doc()doc";

static const char *mkd_doc_sgl_MultisampleDesc_sample_count = R"doc()doc";

static const char *mkd_doc_sgl_MultisampleDesc_sample_mask = R"doc()doc";

static const char *mkd_doc_sgl_NativeHandle =
R"doc(Represents a native graphics API handle (e.g. D3D12/Vulkan/Metal/CUDA
etc). Native handles are expected to fit into 64 bits. Type
information and conversion from/to native handles is done using type
traits from native_handle_traits.h which needs to be included when
creating and accessing NativeHandle. This separation is done so we
don't expose the heavy backend API headers everywhere.)doc";

static const char *mkd_doc_sgl_NativeHandleTrait = R"doc()doc";

static const char *mkd_doc_sgl_NativeHandleTrait_2 = R"doc()doc";

static const char *mkd_doc_sgl_NativeHandleTrait_3 = R"doc()doc";

static const char *mkd_doc_sgl_NativeHandleTrait_4 = R"doc()doc";

static const char *mkd_doc_sgl_NativeHandleTrait_5 = R"doc()doc";

static const char *mkd_doc_sgl_NativeHandleTrait_6 = R"doc()doc";

static const char *mkd_doc_sgl_NativeHandleTrait_7 = R"doc()doc";

static const char *mkd_doc_sgl_NativeHandleTrait_8 = R"doc()doc";

static const char *mkd_doc_sgl_NativeHandleTrait_9 = R"doc()doc";

static const char *mkd_doc_sgl_NativeHandleTrait_10 = R"doc()doc";

static const char *mkd_doc_sgl_NativeHandleTrait_11 = R"doc()doc";

static const char *mkd_doc_sgl_NativeHandleTrait_12 = R"doc()doc";

static const char *mkd_doc_sgl_NativeHandleTrait_13 = R"doc()doc";

static const char *mkd_doc_sgl_NativeHandleTrait_14 = R"doc()doc";

static const char *mkd_doc_sgl_NativeHandleTrait_15 = R"doc()doc";

static const char *mkd_doc_sgl_NativeHandleTrait_16 = R"doc()doc";

static const char *mkd_doc_sgl_NativeHandleTrait_17 = R"doc()doc";

static const char *mkd_doc_sgl_NativeHandleTrait_18 = R"doc()doc";

static const char *mkd_doc_sgl_NativeHandleTrait_19 = R"doc()doc";

static const char *mkd_doc_sgl_NativeHandleTrait_20 = R"doc()doc";

static const char *mkd_doc_sgl_NativeHandleTrait_21 = R"doc()doc";

static const char *mkd_doc_sgl_NativeHandleTrait_22 = R"doc()doc";

static const char *mkd_doc_sgl_NativeHandleTrait_23 = R"doc()doc";

static const char *mkd_doc_sgl_NativeHandleTrait_pack = R"doc()doc";

static const char *mkd_doc_sgl_NativeHandleTrait_pack_2 = R"doc()doc";

static const char *mkd_doc_sgl_NativeHandleTrait_pack_3 = R"doc()doc";

static const char *mkd_doc_sgl_NativeHandleTrait_pack_4 = R"doc()doc";

static const char *mkd_doc_sgl_NativeHandleTrait_pack_5 = R"doc()doc";

static const char *mkd_doc_sgl_NativeHandleTrait_pack_6 = R"doc()doc";

static const char *mkd_doc_sgl_NativeHandleTrait_pack_7 = R"doc()doc";

static const char *mkd_doc_sgl_NativeHandleTrait_pack_8 = R"doc()doc";

static const char *mkd_doc_sgl_NativeHandleTrait_pack_9 = R"doc()doc";

static const char *mkd_doc_sgl_NativeHandleTrait_pack_10 = R"doc()doc";

static const char *mkd_doc_sgl_NativeHandleTrait_pack_11 = R"doc()doc";

static const char *mkd_doc_sgl_NativeHandleTrait_pack_12 = R"doc()doc";

static const char *mkd_doc_sgl_NativeHandleTrait_pack_13 = R"doc()doc";

static const char *mkd_doc_sgl_NativeHandleTrait_pack_14 = R"doc()doc";

static const char *mkd_doc_sgl_NativeHandleTrait_pack_15 = R"doc()doc";

static const char *mkd_doc_sgl_NativeHandleTrait_pack_16 = R"doc()doc";

static const char *mkd_doc_sgl_NativeHandleTrait_pack_17 = R"doc()doc";

static const char *mkd_doc_sgl_NativeHandleTrait_pack_18 = R"doc()doc";

static const char *mkd_doc_sgl_NativeHandleTrait_pack_19 = R"doc()doc";

static const char *mkd_doc_sgl_NativeHandleTrait_pack_20 = R"doc()doc";

static const char *mkd_doc_sgl_NativeHandleTrait_pack_21 = R"doc()doc";

static const char *mkd_doc_sgl_NativeHandleTrait_pack_22 = R"doc()doc";

static const char *mkd_doc_sgl_NativeHandleTrait_unpack = R"doc()doc";

static const char *mkd_doc_sgl_NativeHandleTrait_unpack_2 = R"doc()doc";

static const char *mkd_doc_sgl_NativeHandleTrait_unpack_3 = R"doc()doc";

static const char *mkd_doc_sgl_NativeHandleTrait_unpack_4 = R"doc()doc";

static const char *mkd_doc_sgl_NativeHandleTrait_unpack_5 = R"doc()doc";

static const char *mkd_doc_sgl_NativeHandleTrait_unpack_6 = R"doc()doc";

static const char *mkd_doc_sgl_NativeHandleTrait_unpack_7 = R"doc()doc";

static const char *mkd_doc_sgl_NativeHandleTrait_unpack_8 = R"doc()doc";

static const char *mkd_doc_sgl_NativeHandleTrait_unpack_9 = R"doc()doc";

static const char *mkd_doc_sgl_NativeHandleTrait_unpack_10 = R"doc()doc";

static const char *mkd_doc_sgl_NativeHandleTrait_unpack_11 = R"doc()doc";

static const char *mkd_doc_sgl_NativeHandleTrait_unpack_12 = R"doc()doc";

static const char *mkd_doc_sgl_NativeHandleTrait_unpack_13 = R"doc()doc";

static const char *mkd_doc_sgl_NativeHandleTrait_unpack_14 = R"doc()doc";

static const char *mkd_doc_sgl_NativeHandleTrait_unpack_15 = R"doc()doc";

static const char *mkd_doc_sgl_NativeHandleTrait_unpack_16 = R"doc()doc";

static const char *mkd_doc_sgl_NativeHandleTrait_unpack_17 = R"doc()doc";

static const char *mkd_doc_sgl_NativeHandleTrait_unpack_18 = R"doc()doc";

static const char *mkd_doc_sgl_NativeHandleTrait_unpack_19 = R"doc()doc";

static const char *mkd_doc_sgl_NativeHandleTrait_unpack_20 = R"doc()doc";

static const char *mkd_doc_sgl_NativeHandleTrait_unpack_21 = R"doc()doc";

static const char *mkd_doc_sgl_NativeHandleTrait_unpack_22 = R"doc()doc";

static const char *mkd_doc_sgl_NativeHandleType = R"doc()doc";

static const char *mkd_doc_sgl_NativeHandleType_CUcontext = R"doc()doc";

static const char *mkd_doc_sgl_NativeHandleType_CUdevice = R"doc()doc";

static const char *mkd_doc_sgl_NativeHandleType_CUdeviceptr = R"doc()doc";

static const char *mkd_doc_sgl_NativeHandleType_CUstream = R"doc()doc";

static const char *mkd_doc_sgl_NativeHandleType_CUtexObject = R"doc()doc";

static const char *mkd_doc_sgl_NativeHandleType_D3D12CommandQueue = R"doc()doc";

static const char *mkd_doc_sgl_NativeHandleType_D3D12CpuDescriptorHandle = R"doc()doc";

static const char *mkd_doc_sgl_NativeHandleType_D3D12Device = R"doc()doc";

static const char *mkd_doc_sgl_NativeHandleType_D3D12DeviceAddress = R"doc()doc";

static const char *mkd_doc_sgl_NativeHandleType_D3D12Fence = R"doc()doc";

static const char *mkd_doc_sgl_NativeHandleType_D3D12GraphicsCommandList = R"doc()doc";

static const char *mkd_doc_sgl_NativeHandleType_D3D12PipelineState = R"doc()doc";

static const char *mkd_doc_sgl_NativeHandleType_D3D12Resource = R"doc()doc";

static const char *mkd_doc_sgl_NativeHandleType_D3D12StateObject = R"doc()doc";

static const char *mkd_doc_sgl_NativeHandleType_MTLAccelerationStructure = R"doc()doc";

static const char *mkd_doc_sgl_NativeHandleType_MTLBuffer = R"doc()doc";

static const char *mkd_doc_sgl_NativeHandleType_MTLCommandBuffer = R"doc()doc";

static const char *mkd_doc_sgl_NativeHandleType_MTLCommandQueue = R"doc()doc";

static const char *mkd_doc_sgl_NativeHandleType_MTLComputePipelineState = R"doc()doc";

static const char *mkd_doc_sgl_NativeHandleType_MTLDevice = R"doc()doc";

static const char *mkd_doc_sgl_NativeHandleType_MTLRenderPipelineState = R"doc()doc";

static const char *mkd_doc_sgl_NativeHandleType_MTLSamplerState = R"doc()doc";

static const char *mkd_doc_sgl_NativeHandleType_MTLSharedEvent = R"doc()doc";

static const char *mkd_doc_sgl_NativeHandleType_MTLTexture = R"doc()doc";

static const char *mkd_doc_sgl_NativeHandleType_OptixDeviceContext = R"doc()doc";

static const char *mkd_doc_sgl_NativeHandleType_OptixTraversableHandle = R"doc()doc";

static const char *mkd_doc_sgl_NativeHandleType_VkAccelerationStructureKHR = R"doc()doc";

static const char *mkd_doc_sgl_NativeHandleType_VkBuffer = R"doc()doc";

static const char *mkd_doc_sgl_NativeHandleType_VkCommandBuffer = R"doc()doc";

static const char *mkd_doc_sgl_NativeHandleType_VkDevice = R"doc()doc";

static const char *mkd_doc_sgl_NativeHandleType_VkImage = R"doc()doc";

static const char *mkd_doc_sgl_NativeHandleType_VkImageView = R"doc()doc";

static const char *mkd_doc_sgl_NativeHandleType_VkInstance = R"doc()doc";

static const char *mkd_doc_sgl_NativeHandleType_VkMicromapEXT = R"doc()doc";

static const char *mkd_doc_sgl_NativeHandleType_VkPhysicalDevice = R"doc()doc";

static const char *mkd_doc_sgl_NativeHandleType_VkPipeline = R"doc()doc";

static const char *mkd_doc_sgl_NativeHandleType_VkQueue = R"doc()doc";

static const char *mkd_doc_sgl_NativeHandleType_VkSampler = R"doc()doc";

static const char *mkd_doc_sgl_NativeHandleType_VkSemaphore = R"doc()doc";

static const char *mkd_doc_sgl_NativeHandleType_WGPUBuffer = R"doc()doc";

static const char *mkd_doc_sgl_NativeHandleType_WGPUCommandBuffer = R"doc()doc";

static const char *mkd_doc_sgl_NativeHandleType_WGPUCommandEncoder = R"doc()doc";

static const char *mkd_doc_sgl_NativeHandleType_WGPUComputePipeline = R"doc()doc";

static const char *mkd_doc_sgl_NativeHandleType_WGPUDevice = R"doc()doc";

static const char *mkd_doc_sgl_NativeHandleType_WGPUQueue = R"doc()doc";

static const char *mkd_doc_sgl_NativeHandleType_WGPURenderPipeline = R"doc()doc";

static const char *mkd_doc_sgl_NativeHandleType_WGPUSampler = R"doc()doc";

static const char *mkd_doc_sgl_NativeHandleType_WGPUTexture = R"doc()doc";

static const char *mkd_doc_sgl_NativeHandleType_WGPUTextureView = R"doc()doc";

static const char *mkd_doc_sgl_NativeHandleType_file_descriptor = R"doc()doc";

static const char *mkd_doc_sgl_NativeHandleType_info = R"doc()doc";

static const char *mkd_doc_sgl_NativeHandleType_undefined = R"doc()doc";

static const char *mkd_doc_sgl_NativeHandleType_win32 = R"doc()doc";

static const char *mkd_doc_sgl_NativeHandle_NativeHandle = R"doc()doc";

static const char *mkd_doc_sgl_NativeHandle_NativeHandle_2 = R"doc()doc";

static const char *mkd_doc_sgl_NativeHandle_NativeHandle_3 = R"doc()doc";

static const char *mkd_doc_sgl_NativeHandle_NativeHandle_4 = R"doc()doc";

static const char *mkd_doc_sgl_NativeHandle_as = R"doc()doc";

static const char *mkd_doc_sgl_NativeHandle_is_valid = R"doc()doc";

static const char *mkd_doc_sgl_NativeHandle_m_type = R"doc()doc";

static const char *mkd_doc_sgl_NativeHandle_m_value = R"doc()doc";

static const char *mkd_doc_sgl_NativeHandle_operator_bool = R"doc()doc";

static const char *mkd_doc_sgl_NativeHandle_operator_eq = R"doc()doc";

static const char *mkd_doc_sgl_NativeHandle_operator_ne = R"doc()doc";

static const char *mkd_doc_sgl_NativeHandle_to_rhi = R"doc()doc";

static const char *mkd_doc_sgl_NativeHandle_to_string = R"doc()doc";

static const char *mkd_doc_sgl_NativeHandle_type = R"doc()doc";

static const char *mkd_doc_sgl_NativeHandle_value = R"doc()doc";

static const char *mkd_doc_sgl_Object =
R"doc(Object base class with intrusive reference counting

The Object class provides a convenient foundation of a class hierarchy
that will ease lifetime and ownership-related issues whenever Python
bindings are involved.

Internally, its constructor sets the `m_state` field to `1`, which
indicates that the instance is owned by C++. Bits 2..63 of this field
are used to store the actual reference count value. The `inc_ref()`
and `dec_ref()` functions can be used to increment or decrement this
reference count. When `dec_ref()` removes the last reference, the
instance will be deallocated using a `delete` expression handled using
a polymorphic destructor.

When a subclass of `Object` is constructed to Python or returned from
C++ to Python, nanobind will invoke `Object::set_self_py()`, which
hands ownership over to Python/nanobind. Any remaining references will
be moved from the `m_state` field to the Python reference count. In
this mode, `inc_ref()` and `dec_ref()` wrap Python reference counting
primitives (`Py_INCREF()` / `Py_DECREF()`) which must be made
available by calling the function `object_init_py` once during module
initialization. Note that the `m_state` field is also used to store a
pointer to the `PyObject *`. Python instance pointers are always
aligned (i.e. bit 1 is zero), which disambiguates between the two
possible configurations.

Within C++, the RAII helper class `ref` (defined below) can be used to
keep instances alive. This removes the need to call the `inc_ref()` /
`dec_ref()` functions explicitly.

```
{
   ref<MyClass> inst = new MyClass();
   inst->my_function();
   ...
} // end of scope, 'inst' automatically deleted if no longer referenced
```



A separate optional file ``object_py.h`` provides a nanobind type
caster to bind functions taking/returning values of type `ref<T>`.)doc";

static const char *mkd_doc_sgl_Object_Object = R"doc(Default constructor.)doc";

static const char *mkd_doc_sgl_Object_Object_2 =
R"doc(Copy constructor.
Note: We don't copy the reference counter, so that the new object
starts with a reference count of 0.

)doc";

static const char *mkd_doc_sgl_Object_Object_3 = R"doc(Make the object non-movable.)doc";

static const char *mkd_doc_sgl_Object_class_name =
R"doc(Return the name of the class.
Note: This reports the actual class name if ``SGL_OBJECT()`` is used.

)doc";

static const char *mkd_doc_sgl_Object_dec_ref = R"doc(Decrease the object's reference count and potentially deallocate it.)doc";

static const char *mkd_doc_sgl_Object_inc_ref = R"doc(Increase the object's reference count.)doc";

static const char *mkd_doc_sgl_Object_m_state = R"doc()doc";

static const char *mkd_doc_sgl_Object_operator_assign =
R"doc(Copy assignment.
Note: We don't copy the reference counter, but leave the reference
counts of the two objects unchanged. This results in the same
semantics that we would get if we used `std::shared_ptr` where the
reference counter is stored in a separate place from the object.

)doc";

static const char *mkd_doc_sgl_Object_operator_assign_2 = R"doc()doc";

static const char *mkd_doc_sgl_Object_ref_count = R"doc(Return current reference count.)doc";

static const char *mkd_doc_sgl_Object_self_py = R"doc(Return the Python object associated with this instance (or NULL))doc";

static const char *mkd_doc_sgl_Object_set_self_py = R"doc(Set the Python object associated with this instance)doc";

static const char *mkd_doc_sgl_Object_to_string =
R"doc(Return a string representation of this object. This is used for
debugging purposes.

)doc";

static const char *mkd_doc_sgl_OpacityMicromapFormat = R"doc()doc";

static const char *mkd_doc_sgl_OpacityMicromapFormat_four_state = R"doc()doc";

static const char *mkd_doc_sgl_OpacityMicromapFormat_info = R"doc()doc";

static const char *mkd_doc_sgl_OpacityMicromapFormat_two_state = R"doc()doc";

static const char *mkd_doc_sgl_OpacityMicromapSpecialIndex = R"doc()doc";

static const char *mkd_doc_sgl_OpacityMicromapSpecialIndex_fully_opaque = R"doc()doc";

static const char *mkd_doc_sgl_OpacityMicromapSpecialIndex_fully_transparent = R"doc()doc";

static const char *mkd_doc_sgl_OpacityMicromapSpecialIndex_fully_unknown_opaque = R"doc()doc";

static const char *mkd_doc_sgl_OpacityMicromapSpecialIndex_fully_unknown_transparent = R"doc()doc";

static const char *mkd_doc_sgl_OpacityMicromapSpecialIndex_info = R"doc()doc";

static const char *mkd_doc_sgl_OwnedSubresourceData = R"doc()doc";

static const char *mkd_doc_sgl_OwnedSubresourceData_owned_data = R"doc()doc";

static const char *mkd_doc_sgl_PassEncoder = R"doc()doc";

static const char *mkd_doc_sgl_PassEncoder_class_name = R"doc()doc";

static const char *mkd_doc_sgl_PassEncoder_end = R"doc()doc";

static const char *mkd_doc_sgl_PassEncoder_insert_debug_marker =
R"doc(Insert a debug marker.

Args:
    name: Name of the marker.
    color: Color of the marker.

)doc";

static const char *mkd_doc_sgl_PassEncoder_m_command_encoder = R"doc()doc";

static const char *mkd_doc_sgl_PassEncoder_m_rhi_pass_encoder = R"doc()doc";

static const char *mkd_doc_sgl_PassEncoder_pop_debug_group = R"doc(Pop a debug group.)doc";

static const char *mkd_doc_sgl_PassEncoder_push_debug_group = R"doc(Push a debug group.)doc";

static const char *mkd_doc_sgl_PassEncoder_write_timestamp =
R"doc(Write a timestamp.

Args:
    query_pool: Query pool.
    index: Index of the query.

)doc";

static const char *mkd_doc_sgl_PersistentCache =
R"doc(Wrapper around `LMDBCache` that implements the `rhi::IPersistentCache`
interface.)doc";

static const char *mkd_doc_sgl_PersistentCacheStats = R"doc()doc";

static const char *mkd_doc_sgl_PersistentCacheStats_entry_count = R"doc()doc";

static const char *mkd_doc_sgl_PersistentCacheStats_hit_count = R"doc()doc";

static const char *mkd_doc_sgl_PersistentCacheStats_miss_count = R"doc()doc";

static const char *mkd_doc_sgl_PersistentCache_PersistentCache = R"doc()doc";

static const char *mkd_doc_sgl_PersistentCache_addRef = R"doc()doc";

static const char *mkd_doc_sgl_PersistentCache_class_name = R"doc()doc";

static const char *mkd_doc_sgl_PersistentCache_flush = R"doc()doc";

static const char *mkd_doc_sgl_PersistentCache_m_cache = R"doc()doc";

static const char *mkd_doc_sgl_PersistentCache_m_cache_writer = R"doc()doc";

static const char *mkd_doc_sgl_PersistentCache_m_hit_count = R"doc()doc";

static const char *mkd_doc_sgl_PersistentCache_m_miss_count = R"doc()doc";

static const char *mkd_doc_sgl_PersistentCache_m_path = R"doc()doc";

static const char *mkd_doc_sgl_PersistentCache_queryCache = R"doc()doc";

static const char *mkd_doc_sgl_PersistentCache_queryInterface = R"doc()doc";

static const char *mkd_doc_sgl_PersistentCache_release = R"doc()doc";

static const char *mkd_doc_sgl_PersistentCache_stats = R"doc()doc";

static const char *mkd_doc_sgl_PersistentCache_writeCache = R"doc()doc";

static const char *mkd_doc_sgl_Pipeline = R"doc(Pipeline base class.)doc";

static const char *mkd_doc_sgl_PipelineCompilationMode = R"doc()doc";

static const char *mkd_doc_sgl_PipelineCompilationMode_info = R"doc()doc";

static const char *mkd_doc_sgl_PipelineCompilationMode_parallel = R"doc()doc";

static const char *mkd_doc_sgl_PipelineCompilationMode_serial = R"doc()doc";

static const char *mkd_doc_sgl_PipelineCompilationPolicy = R"doc()doc";

static const char *mkd_doc_sgl_PipelineCompilationPolicy_default = R"doc()doc";

static const char *mkd_doc_sgl_PipelineCompilationPolicy_deferred = R"doc()doc";

static const char *mkd_doc_sgl_PipelineCompilationPolicy_immediate = R"doc()doc";

static const char *mkd_doc_sgl_PipelineCompilationPolicy_info = R"doc()doc";

static const char *mkd_doc_sgl_Pipeline_Pipeline = R"doc()doc";

static const char *mkd_doc_sgl_Pipeline_class_name = R"doc()doc";

static const char *mkd_doc_sgl_Pipeline_m_program =
R"doc(Pipelines store program (and thus maintain the ref count) in their
descriptor - this is just so we can register/unregister the with
program. However due to order of destruction this still needs to hold
a strong reference.)doc";

static const char *mkd_doc_sgl_Pipeline_notify_program_reloaded = R"doc()doc";

static const char *mkd_doc_sgl_Pipeline_recreate = R"doc()doc";

static const char *mkd_doc_sgl_PluginManager =
R"doc(Plugin manager for loading plugin libraries and creating plugin
instances.

The plugin system is based around the following principles:
- Plugins are compiled into shared libraries known as _plugin
  libraries_. - A _plugin library_ registers one or more _plugin
  classes_ when being loaded. - A _plugin class_ needs to inherit from
  a known _plugin base class_, implementing it's interface. - A
  _plugin base class_ defines a `PluginInfo` struct, describing meta
  information about each _plugin class_ as well as a `PluginCreate`
  typedef used for instantiating plugin classes.

A _plugin base class_ can be any class that is exported from the main
sgl library. It needs to define a `PluginInfo` struct as well as a
`PluginCreate` typedef. The SGL_PLUGIN_BASE_CLASS macro extends the
class with the required members for the plugin system. For example:

```
class SGL_API PluginBase
{
public:
    struct PluginInfo { const char* desc };
    using PluginCreate = (PluginBase *)(*)();
    SGL_PLUGIN_BASE_CLASS(PluginBase);

    virtual void do_struff() = 0;
};
```




To implement a _plugin class_ type, we simply inherit from the base
class. The SGL_PLUGIN_CLASS macro extends the class with the required
members for the plugin system. The class also needs to implement a
static create function, matching the `PluginCreate` type of the base
class. For example:

```
class PluginA : public PluginBase
{
public:
    SGL_PLUGIN_CLASS(PluginA, "PluginA", PluginInfo({"plugin description string"}));

    static PluginBase* create() { return new PluginA(); }

    void do_struff() override { ... }
};
```




The _plugin library_ must export a `register_plugin` function for
registering all the plugin class types when called.

```
extern "C" SGL_API_EXPORT void register_plugin(sgl::PluginRegistry& registry)
{
    registry.register_class<PluginBase, PluginA>();
}
```




At runtime, the plugin manager can load plugin libraries using
`load_plugin_by_name` and `load_plugin`. New plugin instances can be
created using `create_class`, for example:

```
PluginBase* p = PluginManager::instance().create_class<PluginBase>("PluginA");
```




The `get_infos` function returns a list of plugin infos for all loaded
plugin types of a given plugin base class.)doc";

static const char *mkd_doc_sgl_PluginManager_ClassDesc = R"doc()doc";

static const char *mkd_doc_sgl_PluginManager_ClassDescBase = R"doc()doc";

static const char *mkd_doc_sgl_PluginManager_ClassDescBase_ClassDescBase = R"doc()doc";

static const char *mkd_doc_sgl_PluginManager_ClassDescBase_library = R"doc()doc";

static const char *mkd_doc_sgl_PluginManager_ClassDescBase_type = R"doc()doc";

static const char *mkd_doc_sgl_PluginManager_ClassDesc_ClassDesc = R"doc()doc";

static const char *mkd_doc_sgl_PluginManager_ClassDesc_create = R"doc()doc";

static const char *mkd_doc_sgl_PluginManager_ClassDesc_info = R"doc()doc";

static const char *mkd_doc_sgl_PluginManager_create_class =
R"doc(Create an instance of a plugin class.

Args:
    type: The plugin type name.
    args: Additional arguments passed on construction.

Template Args:
    BaseT: The plugin base class.
    Args: The argument type pack used for construction.

Returns:
    Returns a new instance of the requested plugin type or nullptr if
    not registered.

)doc";

static const char *mkd_doc_sgl_PluginManager_find_class_desc = R"doc()doc";

static const char *mkd_doc_sgl_PluginManager_get_infos =
R"doc(Get infos for all registered plugin types for a given plugin base
class.

Template Args:
    BaseT: The plugin base class.

Returns:
    A list of infos.

)doc";

static const char *mkd_doc_sgl_PluginManager_has_class =
R"doc(Check if a given type of a plugin is available.

Args:
    type: The plugin type name.

Template Args:
    BaseT: The plugin base class.

Returns:
    True if plugin type is available.

)doc";

static const char *mkd_doc_sgl_PluginManager_instance = R"doc(Singleton accessor.)doc";

static const char *mkd_doc_sgl_PluginManager_load_plugin =
R"doc(Load a plugin library.

Args:
    path: File path of the plugin library.

Returns:
    True if successful.

)doc";

static const char *mkd_doc_sgl_PluginManager_load_plugin_by_name =
R"doc(Load a plugin library by name.

This will automatically determine the plugin path and file extension.

Args:
    plugin_dir: Path to plugin directory.
    name: Name of the plugin library.

Returns:
    True if successful.

)doc";

static const char *mkd_doc_sgl_PluginManager_load_plugins_by_name =
R"doc(Load a list of plugin libraries.

Args:
    plugin_dir: Path to plugin directory.
    names: Names of the plugin libraries.

)doc";

static const char *mkd_doc_sgl_PluginManager_m_class_descs = R"doc()doc";

static const char *mkd_doc_sgl_PluginManager_m_class_descs_mutex = R"doc()doc";

static const char *mkd_doc_sgl_PluginManager_m_libraries = R"doc()doc";

static const char *mkd_doc_sgl_PluginManager_m_libraries_mutex = R"doc()doc";

static const char *mkd_doc_sgl_PluginManager_register_class = R"doc()doc";

static const char *mkd_doc_sgl_PluginManager_release_all_plugins = R"doc(Release all loaded plugin libraries.)doc";

static const char *mkd_doc_sgl_PluginManager_release_plugin =
R"doc(Release a previously loaded plugin library.

Args:
    path: File path of the plugin library.

Returns:
    True if successful.

)doc";

static const char *mkd_doc_sgl_PluginRegistry = R"doc(Helper class passed to plugin libraries to register plugin classes.)doc";

static const char *mkd_doc_sgl_PluginRegistry_PluginRegistry = R"doc()doc";

static const char *mkd_doc_sgl_PluginRegistry_PluginRegistry_2 = R"doc()doc";

static const char *mkd_doc_sgl_PluginRegistry_m_library = R"doc()doc";

static const char *mkd_doc_sgl_PluginRegistry_m_plugin_manager = R"doc()doc";

static const char *mkd_doc_sgl_PluginRegistry_operator_assign = R"doc()doc";

static const char *mkd_doc_sgl_PluginRegistry_register_class =
R"doc(Register a plugin class.

Throws if a class with the same type name (and same base class) has
already been registered.

Args:
    type: The plugin type name.
    info: The plugin info (type of BaseT::PluginInfo).
    create: The plugin create function (type of BaseT::PluginCreate).

Template Args:
    BaseT: The plugin base class.

)doc";

static const char *mkd_doc_sgl_PluginRegistry_register_class_2 =
R"doc(Register a plugin class.

This helper assumes that the plugin class has a `create` function
matching the BaseT::PluginCreate type.

Template Args:
    BaseT: The plugin base class.
    T: The plugin class.

)doc";

static const char *mkd_doc_sgl_PrimitiveTopology = R"doc()doc";

static const char *mkd_doc_sgl_PrimitiveTopology_info = R"doc()doc";

static const char *mkd_doc_sgl_PrimitiveTopology_line_list = R"doc()doc";

static const char *mkd_doc_sgl_PrimitiveTopology_line_strip = R"doc()doc";

static const char *mkd_doc_sgl_PrimitiveTopology_patch_list = R"doc()doc";

static const char *mkd_doc_sgl_PrimitiveTopology_point_list = R"doc()doc";

static const char *mkd_doc_sgl_PrimitiveTopology_triangle_list = R"doc()doc";

static const char *mkd_doc_sgl_PrimitiveTopology_triangle_strip = R"doc()doc";

static const char *mkd_doc_sgl_Profiler =
R"doc(Bounded CPU/GPU instrumentation profiler with immutable trace and
frame-statistics snapshots.)doc";

static const char *mkd_doc_sgl_ProfilerCallStatistics =
R"doc(Mergeable duration summary that does not retain individual call
samples.)doc";

static const char *mkd_doc_sgl_ProfilerCallStatistics_count = R"doc(Number of calls.)doc";

static const char *mkd_doc_sgl_ProfilerCallStatistics_maximum_ms = R"doc(Maximum call duration in milliseconds.)doc";

static const char *mkd_doc_sgl_ProfilerCallStatistics_mean_ms = R"doc(Arithmetic mean call duration in milliseconds.)doc";

static const char *mkd_doc_sgl_ProfilerCallStatistics_minimum_ms = R"doc(Minimum call duration in milliseconds.)doc";

static const char *mkd_doc_sgl_ProfilerCallStatistics_standard_deviation_ms = R"doc(Population standard deviation in milliseconds.)doc";

static const char *mkd_doc_sgl_ProfilerCallStatistics_total_ms = R"doc(Sum of call durations in milliseconds.)doc";

static const char *mkd_doc_sgl_ProfilerCaptureDesc = R"doc(Configuration for a bounded profiler capture.)doc";

static const char *mkd_doc_sgl_ProfilerCaptureDesc_max_memory_bytes = R"doc(Maximum capture-owned zone and frame storage in bytes.)doc";

static const char *mkd_doc_sgl_ProfilerCaptureStopReason = R"doc(Reason why a bounded profiler capture stopped recording.)doc";

static const char *mkd_doc_sgl_ProfilerCaptureStopReason_info = R"doc()doc";

static const char *mkd_doc_sgl_ProfilerCaptureStopReason_memory_limit = R"doc(The capture reached ProfilerCaptureDesc::max_memory_bytes.)doc";

static const char *mkd_doc_sgl_ProfilerCaptureStopReason_user = R"doc(The capture was stopped explicitly by the user.)doc";

static const char *mkd_doc_sgl_ProfilerDesc = R"doc(Configuration used to construct a Profiler.)doc";

static const char *mkd_doc_sgl_ProfilerDesc_enable_auto_zones = R"doc(Enable automatic zones around SlangPy functional dispatch recording.)doc";

static const char *mkd_doc_sgl_ProfilerDesc_enable_debug_groups = R"doc(Mirror command-encoder profiling zones into backend debug groups.)doc";

static const char *mkd_doc_sgl_ProfilerDesc_frame_stats_window_size =
R"doc(Maximum completed and ended GPU-pending frames retained in the global
frame stream.)doc";

static const char *mkd_doc_sgl_ProfilerDesc_gpu_query_pool_size =
R"doc(Number of timestamp queries shared by GPU zones. Each GPU zone uses
two queries; the count must be positive and even.)doc";

static const char *mkd_doc_sgl_ProfilerDesc_live_event_capacity = R"doc(Maximum number of CPU and GPU zones retained in live trace snapshots.)doc";

static const char *mkd_doc_sgl_ProfilerDesc_live_frame_count = R"doc(Maximum number of completed frames retained in live trace snapshots.)doc";

static const char *mkd_doc_sgl_ProfilerDesc_thread_event_capacity =
R"doc(Maximum number of unread CPU events in each producer thread's queue.
Must be a positive power of two.)doc";

static const char *mkd_doc_sgl_ProfilerDiagnostics = R"doc(Diagnostic counters shared by immutable profiler snapshots.)doc";

static const char *mkd_doc_sgl_ProfilerDiagnostics_gpu_query_exhaustion_count =
R"doc(Number of GPU zones recorded without GPU timing because no timestamp-
query pair was available.)doc";

static const char *mkd_doc_sgl_ProfilerDiagnostics_hierarchy_loss_count =
R"doc(Number of statistics nodes promoted to roots because their parent
event was unavailable.)doc";

static const char *mkd_doc_sgl_ProfilerDiagnostics_pending_gpu_zone_count =
R"doc(Number of allocated GPU zones still awaiting submission or timestamp
resolution.)doc";

static const char *mkd_doc_sgl_ProfilerDiagnostics_producer_drop_count =
R"doc(Number of producer events dropped because a per-thread event queue or
zone stack was full.)doc";

static const char *mkd_doc_sgl_ProfilerDiagnostics_thread_event_queue_high_water_mark =
R"doc(Maximum number of unread events observed in any per-thread producer
queue.)doc";

static const char *mkd_doc_sgl_ProfilerDurationStatistics = R"doc(Distribution of duration samples in milliseconds.)doc";

static const char *mkd_doc_sgl_ProfilerDurationStatistics_count = R"doc(Number of samples.)doc";

static const char *mkd_doc_sgl_ProfilerDurationStatistics_maximum_ms = R"doc(Maximum sample duration in milliseconds.)doc";

static const char *mkd_doc_sgl_ProfilerDurationStatistics_mean_ms = R"doc(Arithmetic mean duration in milliseconds.)doc";

static const char *mkd_doc_sgl_ProfilerDurationStatistics_minimum_ms = R"doc(Minimum sample duration in milliseconds.)doc";

static const char *mkd_doc_sgl_ProfilerDurationStatistics_p50_ms = R"doc(Linearly interpolated 50th percentile in milliseconds.)doc";

static const char *mkd_doc_sgl_ProfilerDurationStatistics_p90_ms = R"doc(Linearly interpolated 90th percentile in milliseconds.)doc";

static const char *mkd_doc_sgl_ProfilerDurationStatistics_p95_ms = R"doc(Linearly interpolated 95th percentile in milliseconds.)doc";

static const char *mkd_doc_sgl_ProfilerDurationStatistics_p99_ms = R"doc(Linearly interpolated 99th percentile in milliseconds.)doc";

static const char *mkd_doc_sgl_ProfilerDurationStatistics_standard_deviation_ms = R"doc(Population standard deviation in milliseconds.)doc";

static const char *mkd_doc_sgl_ProfilerDurationStatistics_total_ms = R"doc(Sum of sample durations in milliseconds.)doc";

static const char *mkd_doc_sgl_ProfilerFrame = R"doc(Completed frame boundary stored in a profiler trace.)doc";

static const char *mkd_doc_sgl_ProfilerFrameGpuStatus = R"doc(Availability of one entry's GPU duration in one retained frame.)doc";

static const char *mkd_doc_sgl_ProfilerFrameGpuStatus_absent = R"doc(The entry had no occurrences; its zero duration is valid.)doc";

static const char *mkd_doc_sgl_ProfilerFrameGpuStatus_complete = R"doc(All requested GPU timings resolved successfully.)doc";

static const char *mkd_doc_sgl_ProfilerFrameGpuStatus_incomplete = R"doc(At least one requested GPU timing could not be resolved.)doc";

static const char *mkd_doc_sgl_ProfilerFrameGpuStatus_info = R"doc()doc";

static const char *mkd_doc_sgl_ProfilerFrameGpuStatus_unavailable = R"doc(The entry occurred but did not request GPU timing.)doc";

static const char *mkd_doc_sgl_ProfilerFrameStats =
R"doc(Immutable snapshot of rolling statistics for the profiler's global
frame stream.

Sample matrices are row-major with shape (sample_count(),
entry_count()). All columns are ordered oldest to newest.)doc";

static const char *mkd_doc_sgl_ProfilerFrameStatsEntry =
R"doc(Frame-aligned statistics for one hierarchical CPU zone path.

CPU time per frame is the sum of inclusive occurrences at this path.
Parent and child entries are therefore not additive. GPU time is the
sum of directly measured occurrences and can exceed elapsed frame time
when work overlaps.)doc";

static const char *mkd_doc_sgl_ProfilerFrameStatsEntry_cpu_time_per_call = R"doc(Mergeable statistics over individual CPU occurrences.)doc";

static const char *mkd_doc_sgl_ProfilerFrameStatsEntry_cpu_time_per_frame = R"doc(Distribution of summed CPU duration per retained frame.)doc";

static const char *mkd_doc_sgl_ProfilerFrameStatsEntry_gpu_time_per_call = R"doc(Mergeable statistics over individual resolved GPU occurrences.)doc";

static const char *mkd_doc_sgl_ProfilerFrameStatsEntry_gpu_time_per_frame =
R"doc(Distribution of summed GPU duration for frames with complete GPU
measurements.)doc";

static const char *mkd_doc_sgl_ProfilerFrameStatsEntry_name = R"doc(User-facing profiling-site name.)doc";

static const char *mkd_doc_sgl_ProfilerFrameStatsEntry_parent_index =
R"doc(Index of the parent entry in the same frame statistics list, or -1 for
a root.)doc";

static const char *mkd_doc_sgl_ProfilerFrameStatsEntry_site_id = R"doc(Profiling site represented by this hierarchical path.)doc";

static const char *mkd_doc_sgl_ProfilerFrameStatsSampleView = R"doc(Non-owning view of one retained completed frame.)doc";

static const char *mkd_doc_sgl_ProfilerFrameStatsSampleView_call_count = R"doc(Number of occurrences for each entry.)doc";

static const char *mkd_doc_sgl_ProfilerFrameStatsSampleView_cpu_time_ms = R"doc(Summed inclusive CPU duration in milliseconds for each entry.)doc";

static const char *mkd_doc_sgl_ProfilerFrameStatsSampleView_frame_index = R"doc(Monotonically increasing profiler-wide frame index.)doc";

static const char *mkd_doc_sgl_ProfilerFrameStatsSampleView_frame_time_ms = R"doc(Completed frame duration in milliseconds.)doc";

static const char *mkd_doc_sgl_ProfilerFrameStatsSampleView_gpu_status = R"doc(GPU timing availability for each entry.)doc";

static const char *mkd_doc_sgl_ProfilerFrameStatsSampleView_gpu_time_ms = R"doc(Summed directly measured GPU duration in milliseconds for each entry.)doc";

static const char *mkd_doc_sgl_ProfilerFrameStats_class_name = R"doc()doc";

static const char *mkd_doc_sgl_ProfilerFrameStats_diagnostics = R"doc(Diagnostic counters captured with this snapshot.)doc";

static const char *mkd_doc_sgl_ProfilerFrameStats_entries =
R"doc(Hierarchical CPU-zone paths in deterministic parent-before-child
preorder.

)doc";

static const char *mkd_doc_sgl_ProfilerFrameStats_entry_count = R"doc(Number of hierarchical entries.)doc";

static const char *mkd_doc_sgl_ProfilerFrameStats_frame_time = R"doc(Distribution of completed frame durations.)doc";

static const char *mkd_doc_sgl_ProfilerFrameStats_latest_frame_ms = R"doc(Duration of the most recently completed frame in milliseconds.)doc";

static const char *mkd_doc_sgl_ProfilerFrameStats_m_diagnostics = R"doc()doc";

static const char *mkd_doc_sgl_ProfilerFrameStats_m_entries = R"doc()doc";

static const char *mkd_doc_sgl_ProfilerFrameStats_m_frame_time = R"doc()doc";

static const char *mkd_doc_sgl_ProfilerFrameStats_m_pending_frame_count = R"doc()doc";

static const char *mkd_doc_sgl_ProfilerFrameStats_m_sample_call_count = R"doc()doc";

static const char *mkd_doc_sgl_ProfilerFrameStats_m_sample_cpu_time_ms = R"doc()doc";

static const char *mkd_doc_sgl_ProfilerFrameStats_m_sample_frame_index = R"doc()doc";

static const char *mkd_doc_sgl_ProfilerFrameStats_m_sample_frame_time_ms = R"doc()doc";

static const char *mkd_doc_sgl_ProfilerFrameStats_m_sample_gpu_status = R"doc()doc";

static const char *mkd_doc_sgl_ProfilerFrameStats_m_sample_gpu_time_ms = R"doc()doc";

static const char *mkd_doc_sgl_ProfilerFrameStats_pending_frame_count = R"doc(Total ended frames still waiting for GPU measurements.)doc";

static const char *mkd_doc_sgl_ProfilerFrameStats_sample = R"doc(Return a non-owning entry-aligned view of one retained sample.)doc";

static const char *mkd_doc_sgl_ProfilerFrameStats_sample_call_count =
R"doc(Row-major occurrence-count matrix with shape (sample_count(),
entry_count()).

)doc";

static const char *mkd_doc_sgl_ProfilerFrameStats_sample_count = R"doc(Number of retained completed frames.)doc";

static const char *mkd_doc_sgl_ProfilerFrameStats_sample_cpu_time_ms =
R"doc(Row-major CPU-duration matrix with shape (sample_count(),
entry_count()).

)doc";

static const char *mkd_doc_sgl_ProfilerFrameStats_sample_frame_index = R"doc(Profiler-wide frame index for each retained sample.)doc";

static const char *mkd_doc_sgl_ProfilerFrameStats_sample_frame_time_ms = R"doc(Completed frame duration in milliseconds for each retained sample.)doc";

static const char *mkd_doc_sgl_ProfilerFrameStats_sample_gpu_status =
R"doc(Row-major GPU-status matrix with shape (sample_count(),
entry_count()).

)doc";

static const char *mkd_doc_sgl_ProfilerFrameStats_sample_gpu_time_ms =
R"doc(Row-major GPU-duration matrix with shape (sample_count(),
entry_count()).

)doc";

static const char *mkd_doc_sgl_ProfilerFrameStats_to_string =
R"doc(Return a terminal-oriented representation of the hierarchy, timings,
and diagnostic counters.

)doc";

static const char *mkd_doc_sgl_ProfilerFrameToken = R"doc()doc";

static const char *mkd_doc_sgl_ProfilerFrameToken_frame_index = R"doc()doc";

static const char *mkd_doc_sgl_ProfilerFrameToken_profiler = R"doc()doc";

static const char *mkd_doc_sgl_ProfilerFrameToken_start_ns = R"doc()doc";

static const char *mkd_doc_sgl_ProfilerFrame_duration_ns = R"doc(Frame duration in nanoseconds.)doc";

static const char *mkd_doc_sgl_ProfilerFrame_index = R"doc(Monotonically increasing profiler-wide frame index.)doc";

static const char *mkd_doc_sgl_ProfilerFrame_site_id = R"doc(Profiling site that names this frame.)doc";

static const char *mkd_doc_sgl_ProfilerFrame_start_ns = R"doc(Frame start time in profiler-clock nanoseconds.)doc";

static const char *mkd_doc_sgl_ProfilerFrame_timeline_id = R"doc(CPU timeline on which the frame was recorded.)doc";

static const char *mkd_doc_sgl_ProfilerScope = R"doc()doc";

static const char *mkd_doc_sgl_ProfilerScope_ProfilerScope = R"doc()doc";

static const char *mkd_doc_sgl_ProfilerScope_ProfilerScope_2 = R"doc()doc";

static const char *mkd_doc_sgl_ProfilerScope_m_profiler = R"doc()doc";

static const char *mkd_doc_sgl_ProfilerScope_operator_assign = R"doc()doc";

static const char *mkd_doc_sgl_ProfilerSite =
R"doc(Profiling-site metadata backed by process-lifetime interned strings.
String views remain valid for the lifetime of the process.)doc";

static const char *mkd_doc_sgl_ProfilerSite_file = R"doc(Source filename supplied when the site was registered.)doc";

static const char *mkd_doc_sgl_ProfilerSite_function = R"doc(Compact qualified function name.)doc";

static const char *mkd_doc_sgl_ProfilerSite_id = R"doc(One-based site identifier referenced by zones and frames.)doc";

static const char *mkd_doc_sgl_ProfilerSite_line = R"doc(One-based source line number, or zero when unavailable.)doc";

static const char *mkd_doc_sgl_ProfilerSite_name = R"doc(User-facing zone or frame name.)doc";

static const char *mkd_doc_sgl_ProfilerTimeline = R"doc(Metadata for one CPU thread or GPU queue timeline.)doc";

static const char *mkd_doc_sgl_ProfilerTimelineType = R"doc(Type of execution timeline stored in a profiler trace.)doc";

static const char *mkd_doc_sgl_ProfilerTimelineType_cpu = R"doc(CPU thread timeline.)doc";

static const char *mkd_doc_sgl_ProfilerTimelineType_gpu = R"doc(GPU device queue timeline.)doc";

static const char *mkd_doc_sgl_ProfilerTimelineType_info = R"doc()doc";

static const char *mkd_doc_sgl_ProfilerTimeline_device_id = R"doc(Device identity for GPU timelines, otherwise zero.)doc";

static const char *mkd_doc_sgl_ProfilerTimeline_name = R"doc(Human-readable timeline name.)doc";

static const char *mkd_doc_sgl_ProfilerTimeline_queue = R"doc(Command queue type for GPU timelines.)doc";

static const char *mkd_doc_sgl_ProfilerTimeline_thread_id = R"doc(Platform thread identifier for CPU timelines, otherwise zero.)doc";

static const char *mkd_doc_sgl_ProfilerTimeline_type = R"doc(Execution domain represented by the timeline.)doc";

static const char *mkd_doc_sgl_ProfilerTrace =
R"doc(Immutable profiler trace containing metadata, frame boundaries, and
chunked CPU/GPU zones.)doc";

static const char *mkd_doc_sgl_ProfilerTrace_class_name = R"doc()doc";

static const char *mkd_doc_sgl_ProfilerTrace_diagnostics = R"doc(Diagnostic counters captured with this snapshot.)doc";

static const char *mkd_doc_sgl_ProfilerTrace_frames = R"doc(Completed frame boundaries retained by this trace.)doc";

static const char *mkd_doc_sgl_ProfilerTrace_m_diagnostics = R"doc()doc";

static const char *mkd_doc_sgl_ProfilerTrace_m_frames = R"doc()doc";

static const char *mkd_doc_sgl_ProfilerTrace_m_memory_bytes = R"doc()doc";

static const char *mkd_doc_sgl_ProfilerTrace_m_sites = R"doc()doc";

static const char *mkd_doc_sgl_ProfilerTrace_m_start_ns = R"doc()doc";

static const char *mkd_doc_sgl_ProfilerTrace_m_stop_ns = R"doc()doc";

static const char *mkd_doc_sgl_ProfilerTrace_m_stop_reason = R"doc()doc";

static const char *mkd_doc_sgl_ProfilerTrace_m_timelines = R"doc()doc";

static const char *mkd_doc_sgl_ProfilerTrace_m_truncated = R"doc()doc";

static const char *mkd_doc_sgl_ProfilerTrace_m_zone_chunks = R"doc()doc";

static const char *mkd_doc_sgl_ProfilerTrace_memory_bytes = R"doc(Capture-owned zone and frame storage in bytes.)doc";

static const char *mkd_doc_sgl_ProfilerTrace_query_zones =
R"doc(Select zones using exact-name, timeline, frame, and timestamp filters.
Frame and timestamp ranges are half-open. Zones overlap the requested
timestamp range rather than requiring their complete duration to be
contained in it. Zones outside frames are excluded whenever a frame
bound is set.

)doc";

static const char *mkd_doc_sgl_ProfilerTrace_sites = R"doc(Process-global profiling sites visible when the snapshot was built.)doc";

static const char *mkd_doc_sgl_ProfilerTrace_start_ns = R"doc(Capture or live-history start time in profiler-clock nanoseconds.)doc";

static const char *mkd_doc_sgl_ProfilerTrace_stop_ns = R"doc(Capture or live-history stop time in profiler-clock nanoseconds.)doc";

static const char *mkd_doc_sgl_ProfilerTrace_stop_reason = R"doc(Reason why capture recording stopped.)doc";

static const char *mkd_doc_sgl_ProfilerTrace_timelines = R"doc(CPU and GPU timelines referenced by this trace.)doc";

static const char *mkd_doc_sgl_ProfilerTrace_truncated = R"doc(Whether a bounded capture stopped at its memory limit.)doc";

static const char *mkd_doc_sgl_ProfilerTrace_write_to_json = R"doc(Stream this trace as Chrome trace-event JSON suitable for Perfetto.)doc";

static const char *mkd_doc_sgl_ProfilerTrace_zone_chunks = R"doc(Immutable structure-of-arrays zone chunks.)doc";

static const char *mkd_doc_sgl_ProfilerTrace_zone_count = R"doc(Total number of zones across all chunks.)doc";

static const char *mkd_doc_sgl_ProfilerZoneChunk =
R"doc(Immutable structure-of-arrays storage for at most 4096 zones.

Bounded chunks let trace queries and exports process large captures
without flattening all zones into one allocation. The Python bindings
expose each column as a zero-copy, read-only NumPy array whose
lifetime is tied to the chunk.)doc";

static const char *mkd_doc_sgl_ProfilerZoneChunk_class_name = R"doc()doc";

static const char *mkd_doc_sgl_ProfilerZoneChunk_correlation_id = R"doc(CPU/GPU correlation identifiers.)doc";

static const char *mkd_doc_sgl_ProfilerZoneChunk_duration_ns = R"doc(Zone durations in nanoseconds.)doc";

static const char *mkd_doc_sgl_ProfilerZoneChunk_frame_index = R"doc(Profiler-wide frame indices, or UINT32_MAX for zones outside a frame.)doc";

static const char *mkd_doc_sgl_ProfilerZoneChunk_m_correlation_id = R"doc()doc";

static const char *mkd_doc_sgl_ProfilerZoneChunk_m_duration_ns = R"doc()doc";

static const char *mkd_doc_sgl_ProfilerZoneChunk_m_frame_index = R"doc()doc";

static const char *mkd_doc_sgl_ProfilerZoneChunk_m_parent_index = R"doc()doc";

static const char *mkd_doc_sgl_ProfilerZoneChunk_m_site_id = R"doc()doc";

static const char *mkd_doc_sgl_ProfilerZoneChunk_m_start_ns = R"doc()doc";

static const char *mkd_doc_sgl_ProfilerZoneChunk_m_timeline_id = R"doc()doc";

static const char *mkd_doc_sgl_ProfilerZoneChunk_parent_index = R"doc(Global zone indices of parents on the same timeline, or -1 for roots.)doc";

static const char *mkd_doc_sgl_ProfilerZoneChunk_site_id = R"doc(One-based identifiers into ProfilerTrace::sites().)doc";

static const char *mkd_doc_sgl_ProfilerZoneChunk_size = R"doc(Number of zones in this chunk.)doc";

static const char *mkd_doc_sgl_ProfilerZoneChunk_start_ns = R"doc(Zone start times in profiler-clock nanoseconds.)doc";

static const char *mkd_doc_sgl_ProfilerZoneChunk_timeline_id = R"doc(Indices into ProfilerTrace::timelines().)doc";

static const char *mkd_doc_sgl_ProfilerZoneSelection = R"doc(Immutable set of global zone indices selected from one ProfilerTrace.)doc";

static const char *mkd_doc_sgl_ProfilerZoneSelection_class_name = R"doc()doc";

static const char *mkd_doc_sgl_ProfilerZoneSelection_count = R"doc(Number of selected zones.)doc";

static const char *mkd_doc_sgl_ProfilerZoneSelection_indices = R"doc(Sorted global zone indices into the source trace.)doc";

static const char *mkd_doc_sgl_ProfilerZoneSelection_m_indices = R"doc()doc";

static const char *mkd_doc_sgl_ProfilerZoneSelection_m_trace = R"doc()doc";

static const char *mkd_doc_sgl_ProfilerZoneSelection_statistics = R"doc(Calculate duration statistics for the selected zones.)doc";

static const char *mkd_doc_sgl_ProfilerZoneToken = R"doc()doc";

static const char *mkd_doc_sgl_ProfilerZoneToken_command_encoder = R"doc()doc";

static const char *mkd_doc_sgl_ProfilerZoneToken_correlation_id = R"doc()doc";

static const char *mkd_doc_sgl_ProfilerZoneToken_debug_group_active = R"doc()doc";

static const char *mkd_doc_sgl_ProfilerZoneToken_frame_index = R"doc()doc";

static const char *mkd_doc_sgl_ProfilerZoneToken_gpu_begin_query = R"doc()doc";

static const char *mkd_doc_sgl_ProfilerZoneToken_gpu_state = R"doc()doc";

static const char *mkd_doc_sgl_ProfilerZoneToken_parent_correlation_id = R"doc()doc";

static const char *mkd_doc_sgl_ProfilerZoneToken_profiler = R"doc()doc";

static const char *mkd_doc_sgl_ProfilerZoneToken_site_id = R"doc()doc";

static const char *mkd_doc_sgl_ProfilerZoneToken_stack_index = R"doc()doc";

static const char *mkd_doc_sgl_ProfilerZoneToken_start_ns = R"doc()doc";

static const char *mkd_doc_sgl_ProfilerZoneToken_thread_data = R"doc()doc";

static const char *mkd_doc_sgl_Profiler_Profiler =
R"doc(Create a profiler. If the current thread has no current profiler, this
profiler becomes its default. The destructor removes that default
entry when it remains the stack's sole entry. A default profiler must
be destroyed on its constructing thread after temporary profiler
scopes on that thread have ended. Destruction must not race device
submission, command-buffer discard, or device close operations
associated with GPU zones.

)doc";

static const char *mkd_doc_sgl_Profiler_begin_frame =
R"doc(Begin the profiler's global frame, or return an invalid token if a
frame is already open or closing.

)doc";

static const char *mkd_doc_sgl_Profiler_begin_zone =
R"doc(Begin a CPU zone and optionally reserve GPU timestamp queries on a
command encoder.

)doc";

static const char *mkd_doc_sgl_Profiler_capture_active =
R"doc(Whether a bounded capture is currently recording. A capture stopped by
its memory limit is ready but inactive.

)doc";

static const char *mkd_doc_sgl_Profiler_class_name = R"doc()doc";

static const char *mkd_doc_sgl_Profiler_clear_frame_stats =
R"doc(Clear completed and pending frame statistics after flushing current
producer events.

)doc";

static const char *mkd_doc_sgl_Profiler_desc =
R"doc(Constructor configuration. Python exposes this as a copy because
changing it does not reconfigure the profiler.

)doc";

static const char *mkd_doc_sgl_Profiler_discard_capture = R"doc(Discard the active or completed capture without producing a trace.)doc";

static const char *mkd_doc_sgl_Profiler_enable_auto_zones = R"doc(Whether SlangPy functional dispatches create automatic zones.)doc";

static const char *mkd_doc_sgl_Profiler_enable_debug_groups =
R"doc(Whether command-encoder profiling zones also emit backend debug
groups.

)doc";

static const char *mkd_doc_sgl_Profiler_enabled = R"doc(Whether manual and automatic profiling zones are recorded.)doc";

static const char *mkd_doc_sgl_Profiler_end_frame =
R"doc(Close a frame previously returned by begin_frame(). The collector
seals it after all attached zones publish.

)doc";

static const char *mkd_doc_sgl_Profiler_end_zone = R"doc(End a zone previously returned by begin_zone().)doc";

static const char *mkd_doc_sgl_Profiler_flush =
R"doc(Block until a collector pass started for this request consumes inputs
whose publication happens-before the request and publishes both
snapshot products. Concurrent publications may be included or
deferred. Active zones, unsealed frames, and unresolved GPU queries
are not published inputs and are not awaited.

)doc";

static const char *mkd_doc_sgl_Profiler_frame_stats_snapshot =
R"doc(Return the most recently published immutable frame statistics and
request periodic statistics publication.

)doc";

static const char *mkd_doc_sgl_Profiler_live_snapshot =
R"doc(Return the most recently published immutable live trace and request
periodic live-trace publication.

)doc";

static const char *mkd_doc_sgl_Profiler_m_desc = R"doc()doc";

static const char *mkd_doc_sgl_Profiler_m_enable_auto_zones = R"doc()doc";

static const char *mkd_doc_sgl_Profiler_m_enable_debug_groups = R"doc()doc";

static const char *mkd_doc_sgl_Profiler_m_enabled = R"doc()doc";

static const char *mkd_doc_sgl_Profiler_m_impl = R"doc()doc";

static const char *mkd_doc_sgl_Profiler_register_site =
R"doc(Register a profiling site in the process-global site registry.
Metadata is interned and remains valid for the lifetime of the
process.

)doc";

static const char *mkd_doc_sgl_Profiler_release_retired_snapshots =
R"doc(Release profiler-owned references to snapshots previously handed to
Python. Python bindings call this while holding the GIL before
acquiring a new snapshot.

)doc";

static const char *mkd_doc_sgl_Profiler_set_enable_auto_zones = R"doc(Enable or disable automatic SlangPy functional dispatch zones.)doc";

static const char *mkd_doc_sgl_Profiler_set_enable_debug_groups = R"doc(Enable or disable backend debug groups for command-encoder zones.)doc";

static const char *mkd_doc_sgl_Profiler_set_enabled = R"doc(Enable or disable all zone and frame recording.)doc";

static const char *mkd_doc_sgl_Profiler_start_capture =
R"doc(Start a bounded capture after flushing events completed before this
call.

)doc";

static const char *mkd_doc_sgl_Profiler_stop_capture =
R"doc(Stop and return the current or memory-limited capture.

This performs one tick and flushes completed CPU producer events. It
does not deliberately wait for submitted GPU work or unresolved
timestamp queries, but a backend timestamp-calibration refresh
performed by tick() may synchronize queued GPU work. Call
Device::wait(), then tick(), before stopping when complete GPU data is
required.

)doc";

static const char *mkd_doc_sgl_Profiler_tick =
R"doc(Poll submitted GPU timestamp queries and queue resolved measurements
for the collector.

The poll does not deliberately wait for profiled submissions or
unresolved queries. On CUDA, refreshing timestamp calibration
synchronizes queued GPU work.

)doc";

static const char *mkd_doc_sgl_Profiler_to_string = R"doc()doc";

static const char *mkd_doc_sgl_ProgramLayout = R"doc()doc";

static const char *mkd_doc_sgl_ProgramLayoutEntryPointList = R"doc(ProgramLayout lazy entry point list evaluation.)doc";

static const char *mkd_doc_sgl_ProgramLayoutEntryPointList_ProgramLayoutEntryPointList = R"doc()doc";

static const char *mkd_doc_sgl_ProgramLayoutEntryPointList_evaluate = R"doc(Get a specific child.)doc";

static const char *mkd_doc_sgl_ProgramLayoutEntryPointList_size = R"doc(Number of entries in list.)doc";

static const char *mkd_doc_sgl_ProgramLayoutParameterList = R"doc(ProgramLayout lazy parameter list evaluation.)doc";

static const char *mkd_doc_sgl_ProgramLayoutParameterList_ProgramLayoutParameterList = R"doc()doc";

static const char *mkd_doc_sgl_ProgramLayoutParameterList_evaluate = R"doc(Get a specific child.)doc";

static const char *mkd_doc_sgl_ProgramLayoutParameterList_size = R"doc(Number of entries in list.)doc";

static const char *mkd_doc_sgl_ProgramLayout_HashedString = R"doc()doc";

static const char *mkd_doc_sgl_ProgramLayout_HashedString_hash = R"doc()doc";

static const char *mkd_doc_sgl_ProgramLayout_HashedString_string = R"doc()doc";

static const char *mkd_doc_sgl_ProgramLayout_class_name = R"doc()doc";

static const char *mkd_doc_sgl_ProgramLayout_entry_point_count = R"doc()doc";

static const char *mkd_doc_sgl_ProgramLayout_entry_points = R"doc()doc";

static const char *mkd_doc_sgl_ProgramLayout_find_entry_point_by_name = R"doc()doc";

static const char *mkd_doc_sgl_ProgramLayout_find_entry_point_by_name_2 = R"doc()doc";

static const char *mkd_doc_sgl_ProgramLayout_find_function_by_name =
R"doc(Find a given function by name. Handles generic specilization if
generic variable values are provided.

)doc";

static const char *mkd_doc_sgl_ProgramLayout_find_function_by_name_in_type =
R"doc(Find a given function in a type by name. Handles generic specilization
if generic variable values are provided.

)doc";

static const char *mkd_doc_sgl_ProgramLayout_find_type_by_name =
R"doc(Find a given type by name. Handles generic specilization if generic
variable values are provided.

)doc";

static const char *mkd_doc_sgl_ProgramLayout_from_slang = R"doc()doc";

static const char *mkd_doc_sgl_ProgramLayout_get_entry_point_by_index = R"doc()doc";

static const char *mkd_doc_sgl_ProgramLayout_get_entry_point_by_name = R"doc()doc";

static const char *mkd_doc_sgl_ProgramLayout_get_entry_point_by_name_2 = R"doc()doc";

static const char *mkd_doc_sgl_ProgramLayout_get_hashed_string = R"doc()doc";

static const char *mkd_doc_sgl_ProgramLayout_get_parameter_by_index = R"doc()doc";

static const char *mkd_doc_sgl_ProgramLayout_get_type_layout = R"doc(Get corresponding type layout from a given type.)doc";

static const char *mkd_doc_sgl_ProgramLayout_globals_type_layout = R"doc()doc";

static const char *mkd_doc_sgl_ProgramLayout_globals_variable_layout = R"doc()doc";

static const char *mkd_doc_sgl_ProgramLayout_hashed_string_count = R"doc()doc";

static const char *mkd_doc_sgl_ProgramLayout_hashed_strings = R"doc()doc";

static const char *mkd_doc_sgl_ProgramLayout_hashed_strings_map = R"doc()doc";

static const char *mkd_doc_sgl_ProgramLayout_is_sub_type =
R"doc(Test whether a type is a sub type of another type. Handles both struct
inheritance and interface implementation.

)doc";

static const char *mkd_doc_sgl_ProgramLayout_parameter_count = R"doc()doc";

static const char *mkd_doc_sgl_ProgramLayout_parameters = R"doc()doc";

static const char *mkd_doc_sgl_ProgramLayout_to_string = R"doc()doc";

static const char *mkd_doc_sgl_ProgramLayout_type_parameter_count = R"doc()doc";

static const char *mkd_doc_sgl_QueryPool = R"doc()doc";

static const char *mkd_doc_sgl_QueryPoolDesc = R"doc()doc";

static const char *mkd_doc_sgl_QueryPoolDesc_count = R"doc(Number of queries in the pool.)doc";

static const char *mkd_doc_sgl_QueryPoolDesc_type = R"doc(Query type.)doc";

static const char *mkd_doc_sgl_QueryPool_QueryPool = R"doc()doc";

static const char *mkd_doc_sgl_QueryPool_class_name = R"doc()doc";

static const char *mkd_doc_sgl_QueryPool_desc = R"doc()doc";

static const char *mkd_doc_sgl_QueryPool_get_result = R"doc()doc";

static const char *mkd_doc_sgl_QueryPool_get_result_state = R"doc()doc";

static const char *mkd_doc_sgl_QueryPool_get_result_state_2 = R"doc()doc";

static const char *mkd_doc_sgl_QueryPool_get_results = R"doc()doc";

static const char *mkd_doc_sgl_QueryPool_get_results_2 = R"doc()doc";

static const char *mkd_doc_sgl_QueryPool_get_timestamp_result = R"doc()doc";

static const char *mkd_doc_sgl_QueryPool_get_timestamp_results = R"doc()doc";

static const char *mkd_doc_sgl_QueryPool_get_timestamp_results_2 = R"doc()doc";

static const char *mkd_doc_sgl_QueryPool_m_desc = R"doc()doc";

static const char *mkd_doc_sgl_QueryPool_m_rhi_query_pool = R"doc()doc";

static const char *mkd_doc_sgl_QueryPool_release_rhi_resources = R"doc()doc";

static const char *mkd_doc_sgl_QueryPool_reset = R"doc()doc";

static const char *mkd_doc_sgl_QueryPool_reset_2 = R"doc()doc";

static const char *mkd_doc_sgl_QueryPool_rhi_query_pool = R"doc()doc";

static const char *mkd_doc_sgl_QueryPool_to_string = R"doc()doc";

static const char *mkd_doc_sgl_QueryResultState = R"doc()doc";

static const char *mkd_doc_sgl_QueryResultState_info = R"doc()doc";

static const char *mkd_doc_sgl_QueryResultState_pending = R"doc()doc";

static const char *mkd_doc_sgl_QueryResultState_reset = R"doc()doc";

static const char *mkd_doc_sgl_QueryResultState_resolved = R"doc()doc";

static const char *mkd_doc_sgl_QueryType = R"doc()doc";

static const char *mkd_doc_sgl_QueryType_acceleration_structure_compacted_size = R"doc()doc";

static const char *mkd_doc_sgl_QueryType_acceleration_structure_current_size = R"doc()doc";

static const char *mkd_doc_sgl_QueryType_info = R"doc()doc";

static const char *mkd_doc_sgl_QueryType_timestamp = R"doc()doc";

static const char *mkd_doc_sgl_RasterizerDesc = R"doc()doc";

static const char *mkd_doc_sgl_RasterizerDesc_antialiased_line_enable = R"doc()doc";

static const char *mkd_doc_sgl_RasterizerDesc_cull_mode = R"doc()doc";

static const char *mkd_doc_sgl_RasterizerDesc_depth_bias = R"doc()doc";

static const char *mkd_doc_sgl_RasterizerDesc_depth_bias_clamp = R"doc()doc";

static const char *mkd_doc_sgl_RasterizerDesc_depth_clip_enable = R"doc()doc";

static const char *mkd_doc_sgl_RasterizerDesc_enable_conservative_rasterization = R"doc()doc";

static const char *mkd_doc_sgl_RasterizerDesc_fill_mode = R"doc()doc";

static const char *mkd_doc_sgl_RasterizerDesc_forced_sample_count = R"doc()doc";

static const char *mkd_doc_sgl_RasterizerDesc_front_face = R"doc()doc";

static const char *mkd_doc_sgl_RasterizerDesc_multisample_enable = R"doc()doc";

static const char *mkd_doc_sgl_RasterizerDesc_scissor_enable = R"doc()doc";

static const char *mkd_doc_sgl_RasterizerDesc_slope_scaled_depth_bias = R"doc()doc";

static const char *mkd_doc_sgl_RayTracingKernel = R"doc()doc";

static const char *mkd_doc_sgl_RayTracingKernel_RayTracingKernel = R"doc()doc";

static const char *mkd_doc_sgl_RayTracingKernel_class_name = R"doc()doc";

static const char *mkd_doc_sgl_RayTracingKernel_dispatch = R"doc()doc";

static const char *mkd_doc_sgl_RayTracingKernel_m_pipeline = R"doc()doc";

static const char *mkd_doc_sgl_RayTracingKernel_pipeline = R"doc()doc";

static const char *mkd_doc_sgl_RayTracingPassEncoder = R"doc()doc";

static const char *mkd_doc_sgl_RayTracingPassEncoder_bind_pipeline = R"doc()doc";

static const char *mkd_doc_sgl_RayTracingPassEncoder_bind_pipeline_2 = R"doc()doc";

static const char *mkd_doc_sgl_RayTracingPassEncoder_class_name = R"doc()doc";

static const char *mkd_doc_sgl_RayTracingPassEncoder_dispatch_rays = R"doc()doc";

static const char *mkd_doc_sgl_RayTracingPassEncoder_end = R"doc()doc";

static const char *mkd_doc_sgl_RayTracingPassEncoder_m_rhi_ray_tracing_pass_encoder = R"doc()doc";

static const char *mkd_doc_sgl_RayTracingPipeline = R"doc(Ray tracing pipeline.)doc";

static const char *mkd_doc_sgl_RayTracingPipelineDesc = R"doc()doc";

static const char *mkd_doc_sgl_RayTracingPipelineDesc_compilation_policy = R"doc()doc";

static const char *mkd_doc_sgl_RayTracingPipelineDesc_flags = R"doc()doc";

static const char *mkd_doc_sgl_RayTracingPipelineDesc_hit_groups = R"doc()doc";

static const char *mkd_doc_sgl_RayTracingPipelineDesc_label = R"doc()doc";

static const char *mkd_doc_sgl_RayTracingPipelineDesc_max_attribute_size = R"doc()doc";

static const char *mkd_doc_sgl_RayTracingPipelineDesc_max_ray_payload_size = R"doc()doc";

static const char *mkd_doc_sgl_RayTracingPipelineDesc_max_recursion = R"doc()doc";

static const char *mkd_doc_sgl_RayTracingPipelineDesc_program = R"doc()doc";

static const char *mkd_doc_sgl_RayTracingPipelineFlags = R"doc()doc";

static const char *mkd_doc_sgl_RayTracingPipelineFlags_enable_clusters = R"doc()doc";

static const char *mkd_doc_sgl_RayTracingPipelineFlags_enable_linear_swept_spheres = R"doc()doc";

static const char *mkd_doc_sgl_RayTracingPipelineFlags_enable_opacity_micromaps = R"doc()doc";

static const char *mkd_doc_sgl_RayTracingPipelineFlags_enable_spheres = R"doc()doc";

static const char *mkd_doc_sgl_RayTracingPipelineFlags_info = R"doc()doc";

static const char *mkd_doc_sgl_RayTracingPipelineFlags_none = R"doc()doc";

static const char *mkd_doc_sgl_RayTracingPipelineFlags_skip_procedurals = R"doc()doc";

static const char *mkd_doc_sgl_RayTracingPipelineFlags_skip_triangles = R"doc()doc";

static const char *mkd_doc_sgl_RayTracingPipeline_RayTracingPipeline = R"doc()doc";

static const char *mkd_doc_sgl_RayTracingPipeline_desc = R"doc()doc";

static const char *mkd_doc_sgl_RayTracingPipeline_m_desc = R"doc()doc";

static const char *mkd_doc_sgl_RayTracingPipeline_m_rhi_pipeline = R"doc()doc";

static const char *mkd_doc_sgl_RayTracingPipeline_native_handle = R"doc(Get the native pipeline handle.)doc";

static const char *mkd_doc_sgl_RayTracingPipeline_recreate = R"doc()doc";

static const char *mkd_doc_sgl_RayTracingPipeline_release_rhi_resources = R"doc()doc";

static const char *mkd_doc_sgl_RayTracingPipeline_rhi_pipeline = R"doc()doc";

static const char *mkd_doc_sgl_RayTracingPipeline_to_string = R"doc()doc";

static const char *mkd_doc_sgl_ReflectionCursor = R"doc()doc";

static const char *mkd_doc_sgl_ReflectionCursor_ReflectionCursor = R"doc()doc";

static const char *mkd_doc_sgl_ReflectionCursor_ReflectionCursor_2 = R"doc()doc";

static const char *mkd_doc_sgl_ReflectionCursor_ReflectionCursor_3 = R"doc()doc";

static const char *mkd_doc_sgl_ReflectionCursor_ReflectionCursor_4 = R"doc()doc";

static const char *mkd_doc_sgl_ReflectionCursor_find_element = R"doc()doc";

static const char *mkd_doc_sgl_ReflectionCursor_find_field = R"doc()doc";

static const char *mkd_doc_sgl_ReflectionCursor_has_element = R"doc()doc";

static const char *mkd_doc_sgl_ReflectionCursor_has_field = R"doc()doc";

static const char *mkd_doc_sgl_ReflectionCursor_is_valid = R"doc()doc";

static const char *mkd_doc_sgl_ReflectionCursor_m_entry_point_layout = R"doc()doc";

static const char *mkd_doc_sgl_ReflectionCursor_m_shader_program = R"doc()doc";

static const char *mkd_doc_sgl_ReflectionCursor_m_type_layout = R"doc()doc";

static const char *mkd_doc_sgl_ReflectionCursor_m_valid = R"doc()doc";

static const char *mkd_doc_sgl_ReflectionCursor_operator_array = R"doc()doc";

static const char *mkd_doc_sgl_ReflectionCursor_operator_array_2 = R"doc()doc";

static const char *mkd_doc_sgl_ReflectionCursor_operator_ref = R"doc()doc";

static const char *mkd_doc_sgl_ReflectionCursor_to_string = R"doc()doc";

static const char *mkd_doc_sgl_ReflectionCursor_type = R"doc()doc";

static const char *mkd_doc_sgl_ReflectionCursor_type_layout = R"doc()doc";

static const char *mkd_doc_sgl_RenderPassColorAttachment = R"doc()doc";

static const char *mkd_doc_sgl_RenderPassColorAttachment_clear_value = R"doc()doc";

static const char *mkd_doc_sgl_RenderPassColorAttachment_load_op = R"doc()doc";

static const char *mkd_doc_sgl_RenderPassColorAttachment_resolve_target = R"doc()doc";

static const char *mkd_doc_sgl_RenderPassColorAttachment_store_op = R"doc()doc";

static const char *mkd_doc_sgl_RenderPassColorAttachment_view = R"doc()doc";

static const char *mkd_doc_sgl_RenderPassDepthStencilAttachment = R"doc()doc";

static const char *mkd_doc_sgl_RenderPassDepthStencilAttachment_depth_clear_value = R"doc()doc";

static const char *mkd_doc_sgl_RenderPassDepthStencilAttachment_depth_load_op = R"doc()doc";

static const char *mkd_doc_sgl_RenderPassDepthStencilAttachment_depth_read_only = R"doc()doc";

static const char *mkd_doc_sgl_RenderPassDepthStencilAttachment_depth_store_op = R"doc()doc";

static const char *mkd_doc_sgl_RenderPassDepthStencilAttachment_stencil_clear_value = R"doc()doc";

static const char *mkd_doc_sgl_RenderPassDepthStencilAttachment_stencil_load_op = R"doc()doc";

static const char *mkd_doc_sgl_RenderPassDepthStencilAttachment_stencil_read_only = R"doc()doc";

static const char *mkd_doc_sgl_RenderPassDepthStencilAttachment_stencil_store_op = R"doc()doc";

static const char *mkd_doc_sgl_RenderPassDepthStencilAttachment_view = R"doc()doc";

static const char *mkd_doc_sgl_RenderPassDesc = R"doc()doc";

static const char *mkd_doc_sgl_RenderPassDesc_color_attachments = R"doc()doc";

static const char *mkd_doc_sgl_RenderPassDesc_depth_stencil_attachment = R"doc()doc";

static const char *mkd_doc_sgl_RenderPassEncoder = R"doc()doc";

static const char *mkd_doc_sgl_RenderPassEncoder_bind_pipeline = R"doc()doc";

static const char *mkd_doc_sgl_RenderPassEncoder_bind_pipeline_2 = R"doc()doc";

static const char *mkd_doc_sgl_RenderPassEncoder_class_name = R"doc()doc";

static const char *mkd_doc_sgl_RenderPassEncoder_draw = R"doc()doc";

static const char *mkd_doc_sgl_RenderPassEncoder_draw_indexed = R"doc()doc";

static const char *mkd_doc_sgl_RenderPassEncoder_draw_indexed_indirect = R"doc()doc";

static const char *mkd_doc_sgl_RenderPassEncoder_draw_indirect = R"doc()doc";

static const char *mkd_doc_sgl_RenderPassEncoder_draw_mesh_tasks = R"doc()doc";

static const char *mkd_doc_sgl_RenderPassEncoder_end = R"doc()doc";

static const char *mkd_doc_sgl_RenderPassEncoder_m_rhi_render_pass_encoder = R"doc()doc";

static const char *mkd_doc_sgl_RenderPassEncoder_set_render_state = R"doc()doc";

static const char *mkd_doc_sgl_RenderPipeline = R"doc(Render pipeline.)doc";

static const char *mkd_doc_sgl_RenderPipelineDesc = R"doc()doc";

static const char *mkd_doc_sgl_RenderPipelineDesc_compilation_policy = R"doc()doc";

static const char *mkd_doc_sgl_RenderPipelineDesc_depth_stencil = R"doc()doc";

static const char *mkd_doc_sgl_RenderPipelineDesc_input_layout = R"doc()doc";

static const char *mkd_doc_sgl_RenderPipelineDesc_label = R"doc()doc";

static const char *mkd_doc_sgl_RenderPipelineDesc_multisample = R"doc()doc";

static const char *mkd_doc_sgl_RenderPipelineDesc_primitive_topology = R"doc()doc";

static const char *mkd_doc_sgl_RenderPipelineDesc_program = R"doc()doc";

static const char *mkd_doc_sgl_RenderPipelineDesc_rasterizer = R"doc()doc";

static const char *mkd_doc_sgl_RenderPipelineDesc_targets = R"doc()doc";

static const char *mkd_doc_sgl_RenderPipeline_RenderPipeline = R"doc()doc";

static const char *mkd_doc_sgl_RenderPipeline_desc = R"doc()doc";

static const char *mkd_doc_sgl_RenderPipeline_m_desc = R"doc()doc";

static const char *mkd_doc_sgl_RenderPipeline_m_rhi_pipeline = R"doc()doc";

static const char *mkd_doc_sgl_RenderPipeline_m_stored_input_layout = R"doc()doc";

static const char *mkd_doc_sgl_RenderPipeline_native_handle = R"doc(Get the native pipeline handle.)doc";

static const char *mkd_doc_sgl_RenderPipeline_recreate = R"doc()doc";

static const char *mkd_doc_sgl_RenderPipeline_release_rhi_resources = R"doc()doc";

static const char *mkd_doc_sgl_RenderPipeline_rhi_pipeline = R"doc()doc";

static const char *mkd_doc_sgl_RenderPipeline_to_string = R"doc()doc";

static const char *mkd_doc_sgl_RenderState = R"doc()doc";

static const char *mkd_doc_sgl_RenderState_index_buffer = R"doc()doc";

static const char *mkd_doc_sgl_RenderState_index_format = R"doc()doc";

static const char *mkd_doc_sgl_RenderState_scissor_rects = R"doc()doc";

static const char *mkd_doc_sgl_RenderState_stencil_ref = R"doc()doc";

static const char *mkd_doc_sgl_RenderState_vertex_buffers = R"doc()doc";

static const char *mkd_doc_sgl_RenderState_viewports = R"doc()doc";

static const char *mkd_doc_sgl_RenderTargetWriteMask = R"doc()doc";

static const char *mkd_doc_sgl_RenderTargetWriteMask_all = R"doc()doc";

static const char *mkd_doc_sgl_RenderTargetWriteMask_alpha = R"doc()doc";

static const char *mkd_doc_sgl_RenderTargetWriteMask_blue = R"doc()doc";

static const char *mkd_doc_sgl_RenderTargetWriteMask_green = R"doc()doc";

static const char *mkd_doc_sgl_RenderTargetWriteMask_info = R"doc()doc";

static const char *mkd_doc_sgl_RenderTargetWriteMask_none = R"doc()doc";

static const char *mkd_doc_sgl_RenderTargetWriteMask_red = R"doc()doc";

static const char *mkd_doc_sgl_Resampler =
R"doc(Utility class for efficiently resampling discrete datasets to
different resolutions.

Template Args:
    Scalar: The underlying floating point data type.)doc";

static const char *mkd_doc_sgl_Resampler_Resampler =
R"doc(Create a new Resampler object that transforms between the specified
resolutions.

This constructor precomputes all information needed to efficiently
perform the desired resampling operation. For that reason, it is most
efficient if it can be used repeatedly (e.g. to resample the equal-
sized rows of a bitmap)

Args:
    source_res: Source resolution
    target_res: Target resolution

)doc";

static const char *mkd_doc_sgl_Resampler_boundary_condition =
R"doc(Boundary condition used when looking up samples outside of the defined
input domain.

)doc";

static const char *mkd_doc_sgl_Resampler_clamp = R"doc(Range to which resampled values will be clamped.)doc";

static const char *mkd_doc_sgl_Resampler_lookup = R"doc()doc";

static const char *mkd_doc_sgl_Resampler_m_bc = R"doc()doc";

static const char *mkd_doc_sgl_Resampler_m_clamp = R"doc()doc";

static const char *mkd_doc_sgl_Resampler_m_fast_end = R"doc()doc";

static const char *mkd_doc_sgl_Resampler_m_fast_start = R"doc()doc";

static const char *mkd_doc_sgl_Resampler_m_source_res = R"doc()doc";

static const char *mkd_doc_sgl_Resampler_m_start = R"doc()doc";

static const char *mkd_doc_sgl_Resampler_m_taps = R"doc()doc";

static const char *mkd_doc_sgl_Resampler_m_target_res = R"doc()doc";

static const char *mkd_doc_sgl_Resampler_m_weights = R"doc()doc";

static const char *mkd_doc_sgl_Resampler_resample =
R"doc(Resample a multi-channel array and clamp the results to a specified
valid range

Args:
    source: Source array of samples
    target: Target array of samples
    source_stride: Stride of samples in the source array. A value of
                   '1' implies that they are densely packed.
    target_stride: Stride of samples in the target array. A value of
                   '1' implies that they are densely packed.
    channels: Number of channels to be resampled

)doc";

static const char *mkd_doc_sgl_Resampler_resample_internal = R"doc()doc";

static const char *mkd_doc_sgl_Resampler_set_boundary_condition =
R"doc(Set the boundary condition used when looking up samples outside of the
defined input domain.

)doc";

static const char *mkd_doc_sgl_Resampler_set_clamp = R"doc(Set the range to which resampled values will be clamped.)doc";

static const char *mkd_doc_sgl_Resampler_source_resolution = R"doc(Return the reconstruction filter's source resolution)doc";

static const char *mkd_doc_sgl_Resampler_taps = R"doc(Return the number of taps used by the reconstruction filter)doc";

static const char *mkd_doc_sgl_Resampler_target_resolution = R"doc(Return the reconstruction filter's target resolution)doc";

static const char *mkd_doc_sgl_Resampler_to_string = R"doc()doc";

static const char *mkd_doc_sgl_ResolvedCompilerTarget = R"doc()doc";

static const char *mkd_doc_sgl_ResolvedCompilerTarget_capabilities = R"doc()doc";

static const char *mkd_doc_sgl_ResolvedCompilerTarget_downstream_args = R"doc()doc";

static const char *mkd_doc_sgl_ResolvedCompilerTarget_profile = R"doc()doc";

static const char *mkd_doc_sgl_Resolver = R"doc()doc";

static const char *mkd_doc_sgl_Resolver_resolve = R"doc()doc";

static const char *mkd_doc_sgl_Resource = R"doc()doc";

static const char *mkd_doc_sgl_ResourceState = R"doc()doc";

static const char *mkd_doc_sgl_ResourceState_acceleration_structure_build_output = R"doc()doc";

static const char *mkd_doc_sgl_ResourceState_acceleration_structure_read = R"doc()doc";

static const char *mkd_doc_sgl_ResourceState_acceleration_structure_write = R"doc()doc";

static const char *mkd_doc_sgl_ResourceState_constant_buffer = R"doc()doc";

static const char *mkd_doc_sgl_ResourceState_copy_destination = R"doc()doc";

static const char *mkd_doc_sgl_ResourceState_copy_source = R"doc()doc";

static const char *mkd_doc_sgl_ResourceState_depth_read = R"doc()doc";

static const char *mkd_doc_sgl_ResourceState_depth_write = R"doc()doc";

static const char *mkd_doc_sgl_ResourceState_general = R"doc()doc";

static const char *mkd_doc_sgl_ResourceState_index_buffer = R"doc()doc";

static const char *mkd_doc_sgl_ResourceState_indirect_argument = R"doc()doc";

static const char *mkd_doc_sgl_ResourceState_info = R"doc()doc";

static const char *mkd_doc_sgl_ResourceState_micromap_build_input = R"doc()doc";

static const char *mkd_doc_sgl_ResourceState_micromap_read = R"doc()doc";

static const char *mkd_doc_sgl_ResourceState_micromap_write = R"doc()doc";

static const char *mkd_doc_sgl_ResourceState_present = R"doc()doc";

static const char *mkd_doc_sgl_ResourceState_render_target = R"doc()doc";

static const char *mkd_doc_sgl_ResourceState_resolve_destination = R"doc()doc";

static const char *mkd_doc_sgl_ResourceState_resolve_source = R"doc()doc";

static const char *mkd_doc_sgl_ResourceState_shader_resource = R"doc()doc";

static const char *mkd_doc_sgl_ResourceState_stream_output = R"doc()doc";

static const char *mkd_doc_sgl_ResourceState_undefined = R"doc()doc";

static const char *mkd_doc_sgl_ResourceState_unordered_access = R"doc()doc";

static const char *mkd_doc_sgl_ResourceState_vertex_buffer = R"doc()doc";

static const char *mkd_doc_sgl_Resource_Resource = R"doc()doc";

static const char *mkd_doc_sgl_Resource_Resource_2 = R"doc()doc";

static const char *mkd_doc_sgl_Resource_class_name = R"doc()doc";

static const char *mkd_doc_sgl_Resource_native_handle = R"doc(Get the native resource handle.)doc";

static const char *mkd_doc_sgl_Resource_rhi_resource = R"doc()doc";

static const char *mkd_doc_sgl_SHA1 = R"doc(Helper to compute SHA-1 hash.)doc";

static const char *mkd_doc_sgl_SHA1_SHA1 = R"doc()doc";

static const char *mkd_doc_sgl_SHA1_SHA1_2 = R"doc()doc";

static const char *mkd_doc_sgl_SHA1_SHA1_3 = R"doc()doc";

static const char *mkd_doc_sgl_SHA1_SHA1_4 = R"doc()doc";

static const char *mkd_doc_sgl_SHA1_SHA1_5 = R"doc()doc";

static const char *mkd_doc_sgl_SHA1_digest = R"doc(Return the message digest.)doc";

static const char *mkd_doc_sgl_SHA1_finalize = R"doc()doc";

static const char *mkd_doc_sgl_SHA1_hex_digest = R"doc(Return the message digest as a hex string.)doc";

static const char *mkd_doc_sgl_SHA1_m_bits = R"doc()doc";

static const char *mkd_doc_sgl_SHA1_m_buf = R"doc()doc";

static const char *mkd_doc_sgl_SHA1_m_index = R"doc()doc";

static const char *mkd_doc_sgl_SHA1_m_process_block = R"doc()doc";

static const char *mkd_doc_sgl_SHA1_m_state = R"doc()doc";

static const char *mkd_doc_sgl_SHA1_operator_assign = R"doc()doc";

static const char *mkd_doc_sgl_SHA1_operator_assign_2 = R"doc()doc";

static const char *mkd_doc_sgl_SHA1_process_block = R"doc()doc";

static const char *mkd_doc_sgl_SHA1_update =
R"doc(Update hash by adding one byte.

Args:
    byte: Byte to hash.

)doc";

static const char *mkd_doc_sgl_SHA1_update_2 =
R"doc(Update hash by adding the given data.

Args:
    data: Data to hash.
    len: Length of data in bytes.

)doc";

static const char *mkd_doc_sgl_SHA1_update_3 =
R"doc(Update hash by adding the given string.

Args:
    str: String to hash.

)doc";

static const char *mkd_doc_sgl_SHA1_update_4 =
R"doc(Update hash by adding the given basic value.

Args:
    value: to hash.

)doc";

static const char *mkd_doc_sgl_SRGBMode =
R"doc(Interpretation of stored image color values; does not re-encode texels
or modify source metadata.)doc";

static const char *mkd_doc_sgl_SRGBMode_automatic = R"doc(Follow bitmap gamma metadata or preserve the DDS-authored format.)doc";

static const char *mkd_doc_sgl_SRGBMode_info = R"doc()doc";

static const char *mkd_doc_sgl_SRGBMode_linear =
R"doc(Select the linear format when supported, regardless of source
metadata.)doc";

static const char *mkd_doc_sgl_SRGBMode_srgb =
R"doc(Select sRGB sampling when supported, regardless of source metadata.
Alpha remains linear.)doc";

static const char *mkd_doc_sgl_Sampler = R"doc()doc";

static const char *mkd_doc_sgl_SamplerDesc = R"doc()doc";

static const char *mkd_doc_sgl_SamplerDesc_address_u = R"doc()doc";

static const char *mkd_doc_sgl_SamplerDesc_address_v = R"doc()doc";

static const char *mkd_doc_sgl_SamplerDesc_address_w = R"doc()doc";

static const char *mkd_doc_sgl_SamplerDesc_border_color = R"doc()doc";

static const char *mkd_doc_sgl_SamplerDesc_comparison_func = R"doc()doc";

static const char *mkd_doc_sgl_SamplerDesc_label = R"doc()doc";

static const char *mkd_doc_sgl_SamplerDesc_mag_filter = R"doc()doc";

static const char *mkd_doc_sgl_SamplerDesc_max_anisotropy = R"doc()doc";

static const char *mkd_doc_sgl_SamplerDesc_max_lod = R"doc()doc";

static const char *mkd_doc_sgl_SamplerDesc_min_filter = R"doc()doc";

static const char *mkd_doc_sgl_SamplerDesc_min_lod = R"doc()doc";

static const char *mkd_doc_sgl_SamplerDesc_mip_filter = R"doc()doc";

static const char *mkd_doc_sgl_SamplerDesc_mip_lod_bias = R"doc()doc";

static const char *mkd_doc_sgl_SamplerDesc_reduction_op = R"doc()doc";

static const char *mkd_doc_sgl_Sampler_Sampler = R"doc()doc";

static const char *mkd_doc_sgl_Sampler_class_name = R"doc()doc";

static const char *mkd_doc_sgl_Sampler_desc = R"doc()doc";

static const char *mkd_doc_sgl_Sampler_descriptor_handle = R"doc()doc";

static const char *mkd_doc_sgl_Sampler_m_desc = R"doc()doc";

static const char *mkd_doc_sgl_Sampler_m_rhi_sampler = R"doc()doc";

static const char *mkd_doc_sgl_Sampler_native_handle = R"doc(Get the native sampler handle.)doc";

static const char *mkd_doc_sgl_Sampler_release_rhi_resources = R"doc()doc";

static const char *mkd_doc_sgl_Sampler_rhi_sampler = R"doc()doc";

static const char *mkd_doc_sgl_Sampler_to_string = R"doc()doc";

static const char *mkd_doc_sgl_Sampler_write_to_cursor = R"doc(Bind a nullable sampler value to a shader cursor.)doc";

static const char *mkd_doc_sgl_ScissorRect = R"doc()doc";

static const char *mkd_doc_sgl_ScissorRect_from_size = R"doc()doc";

static const char *mkd_doc_sgl_ScissorRect_max_x = R"doc()doc";

static const char *mkd_doc_sgl_ScissorRect_max_y = R"doc()doc";

static const char *mkd_doc_sgl_ScissorRect_min_x = R"doc()doc";

static const char *mkd_doc_sgl_ScissorRect_min_y = R"doc()doc";

static const char *mkd_doc_sgl_ScissorRect_to_string = R"doc()doc";

static const char *mkd_doc_sgl_SearchPathsResolver = R"doc()doc";

static const char *mkd_doc_sgl_SearchPathsResolver_SearchPathsResolver = R"doc()doc";

static const char *mkd_doc_sgl_SearchPathsResolver_m_search_paths = R"doc()doc";

static const char *mkd_doc_sgl_SearchPathsResolver_resolve = R"doc()doc";

static const char *mkd_doc_sgl_ShaderCacheStats = R"doc()doc";

static const char *mkd_doc_sgl_ShaderCacheStats_entry_count = R"doc(Number of entries in the cache.)doc";

static const char *mkd_doc_sgl_ShaderCacheStats_hit_count = R"doc(Number of hits in the cache.)doc";

static const char *mkd_doc_sgl_ShaderCacheStats_miss_count = R"doc(Number of misses in the cache.)doc";

static const char *mkd_doc_sgl_ShaderCursor =
R"doc(Cursor used for parsing and setting shader object fields. This class
does *NOT* use the SGL reflection wrappers for accessing due to the
performance implications of allocating/freeing them repeatedly. This
is far faster, however does introduce a risk of mem access problems if
the shader cursor is kept alive longer than the shader object it was
created from.)doc";

static const char *mkd_doc_sgl_ShaderCursor_ShaderCursor = R"doc()doc";

static const char *mkd_doc_sgl_ShaderCursor_ShaderCursor_2 = R"doc()doc";

static const char *mkd_doc_sgl_ShaderCursor_ShaderCursor_3 = R"doc()doc";

static const char *mkd_doc_sgl_ShaderCursor_ShaderCursor_4 = R"doc()doc";

static const char *mkd_doc_sgl_ShaderCursor_dereference = R"doc()doc";

static const char *mkd_doc_sgl_ShaderCursor_find_element = R"doc()doc";

static const char *mkd_doc_sgl_ShaderCursor_find_entry_point = R"doc()doc";

static const char *mkd_doc_sgl_ShaderCursor_find_field = R"doc()doc";

static const char *mkd_doc_sgl_ShaderCursor_find_field_index = R"doc()doc";

static const char *mkd_doc_sgl_ShaderCursor_get_device_type = R"doc()doc";

static const char *mkd_doc_sgl_ShaderCursor_get_field_by_index = R"doc()doc";

static const char *mkd_doc_sgl_ShaderCursor_get_offset = R"doc()doc";

static const char *mkd_doc_sgl_ShaderCursor_has_element = R"doc()doc";

static const char *mkd_doc_sgl_ShaderCursor_has_field = R"doc()doc";

static const char *mkd_doc_sgl_ShaderCursor_increment_offset = R"doc()doc";

static const char *mkd_doc_sgl_ShaderCursor_is_reference = R"doc()doc";

static const char *mkd_doc_sgl_ShaderCursor_is_valid = R"doc()doc";

static const char *mkd_doc_sgl_ShaderCursor_m_offset = R"doc()doc";

static const char *mkd_doc_sgl_ShaderCursor_m_shader_object = R"doc()doc";

static const char *mkd_doc_sgl_ShaderCursor_m_type_layout = R"doc()doc";

static const char *mkd_doc_sgl_ShaderCursor_offset = R"doc()doc";

static const char *mkd_doc_sgl_ShaderCursor_operator_array = R"doc()doc";

static const char *mkd_doc_sgl_ShaderCursor_operator_array_2 = R"doc()doc";

static const char *mkd_doc_sgl_ShaderCursor_operator_assign = R"doc()doc";

static const char *mkd_doc_sgl_ShaderCursor_reinterpret = R"doc(Reinterpret the current cursor using a different type layout.)doc";

static const char *mkd_doc_sgl_ShaderCursor_reserve_data =
R"doc(Reserves a block of memory within the shader object's internal data
buffer at the specified offset.
WARNING: This function bypasses the immutability of a ShaderObject. To
         use safely, ensure that the address
returned is immediately populated, not retained. Prefer using set_data
unless absolutely necessary.

)doc";

static const char *mkd_doc_sgl_ShaderCursor_set =
R"doc(Let values that know how to write to ShaderCursor populate this cursor
directly.

)doc";

static const char *mkd_doc_sgl_ShaderCursor_set_2 = R"doc(Let ref-counted values forward to their type's cursor writer.)doc";

static const char *mkd_doc_sgl_ShaderCursor_set_3 =
R"doc(Fall back to the built-in ShaderCursor setter specializations for non
cursor-writer values.

)doc";

static const char *mkd_doc_sgl_ShaderCursor_set_acceleration_structure = R"doc()doc";

static const char *mkd_doc_sgl_ShaderCursor_set_array_unsafe = R"doc()doc";

static const char *mkd_doc_sgl_ShaderCursor_set_buffer = R"doc()doc";

static const char *mkd_doc_sgl_ShaderCursor_set_buffer_view = R"doc()doc";

static const char *mkd_doc_sgl_ShaderCursor_set_cuda_tensor_view = R"doc()doc";

static const char *mkd_doc_sgl_ShaderCursor_set_data = R"doc()doc";

static const char *mkd_doc_sgl_ShaderCursor_set_data_2 = R"doc(CursorWriteWrappers, CursorReadWrappers)doc";

static const char *mkd_doc_sgl_ShaderCursor_set_descriptor_handle = R"doc()doc";

static const char *mkd_doc_sgl_ShaderCursor_set_object = R"doc()doc";

static const char *mkd_doc_sgl_ShaderCursor_set_pointer = R"doc()doc";

static const char *mkd_doc_sgl_ShaderCursor_set_sampler = R"doc()doc";

static const char *mkd_doc_sgl_ShaderCursor_set_texture = R"doc()doc";

static const char *mkd_doc_sgl_ShaderCursor_set_texture_view = R"doc()doc";

static const char *mkd_doc_sgl_ShaderCursor_shader_object = R"doc()doc";

static const char *mkd_doc_sgl_ShaderCursor_slang_type_layout = R"doc()doc";

static const char *mkd_doc_sgl_ShaderCursor_to_string = R"doc()doc";

static const char *mkd_doc_sgl_ShaderHotReloadEvent = R"doc(Event data for hot reload hook.)doc";

static const char *mkd_doc_sgl_ShaderObject = R"doc()doc";

static const char *mkd_doc_sgl_ShaderObject_ShaderObject = R"doc()doc";

static const char *mkd_doc_sgl_ShaderObject_ShaderObject_2 = R"doc()doc";

static const char *mkd_doc_sgl_ShaderObject_class_name = R"doc()doc";

static const char *mkd_doc_sgl_ShaderObject_device = R"doc()doc";

static const char *mkd_doc_sgl_ShaderObject_element_type_layout = R"doc()doc";

static const char *mkd_doc_sgl_ShaderObject_get_child = R"doc()doc";

static const char *mkd_doc_sgl_ShaderObject_get_cuda_interop_buffers = R"doc()doc";

static const char *mkd_doc_sgl_ShaderObject_get_entry_point = R"doc()doc";

static const char *mkd_doc_sgl_ShaderObject_get_entry_point_count = R"doc()doc";

static const char *mkd_doc_sgl_ShaderObject_get_object = R"doc()doc";

static const char *mkd_doc_sgl_ShaderObject_m_cuda_interop_buffers = R"doc()doc";

static const char *mkd_doc_sgl_ShaderObject_m_device = R"doc()doc";

static const char *mkd_doc_sgl_ShaderObject_m_objects = R"doc()doc";

static const char *mkd_doc_sgl_ShaderObject_m_retain = R"doc()doc";

static const char *mkd_doc_sgl_ShaderObject_m_shader_object = R"doc()doc";

static const char *mkd_doc_sgl_ShaderObject_operator_delete = R"doc()doc";

static const char *mkd_doc_sgl_ShaderObject_operator_delete_2 = R"doc()doc";

static const char *mkd_doc_sgl_ShaderObject_operator_new = R"doc()doc";

static const char *mkd_doc_sgl_ShaderObject_operator_new_2 = R"doc()doc";

static const char *mkd_doc_sgl_ShaderObject_reserve_data =
R"doc(Reserves a block of memory within the shader object's internal data
buffer at the specified offset.
WARNING: This function bypasses the immutability of a ShaderObject. To
         use safely, ensure that the address
returned is immediately populated, not retained. Prefer using set_data
unless absolutely necessary.

)doc";

static const char *mkd_doc_sgl_ShaderObject_retain_for_reflection = R"doc()doc";

static const char *mkd_doc_sgl_ShaderObject_rhi_shader_object = R"doc()doc";

static const char *mkd_doc_sgl_ShaderObject_set_acceleration_structure = R"doc()doc";

static const char *mkd_doc_sgl_ShaderObject_set_buffer = R"doc()doc";

static const char *mkd_doc_sgl_ShaderObject_set_buffer_view = R"doc()doc";

static const char *mkd_doc_sgl_ShaderObject_set_cuda_tensor_view_buffer = R"doc()doc";

static const char *mkd_doc_sgl_ShaderObject_set_cuda_tensor_view_pointer = R"doc()doc";

static const char *mkd_doc_sgl_ShaderObject_set_data = R"doc()doc";

static const char *mkd_doc_sgl_ShaderObject_set_data_2 = R"doc()doc";

static const char *mkd_doc_sgl_ShaderObject_set_descriptor_handle = R"doc()doc";

static const char *mkd_doc_sgl_ShaderObject_set_object = R"doc()doc";

static const char *mkd_doc_sgl_ShaderObject_set_sampler = R"doc()doc";

static const char *mkd_doc_sgl_ShaderObject_set_texture = R"doc()doc";

static const char *mkd_doc_sgl_ShaderObject_set_texture_view = R"doc()doc";

static const char *mkd_doc_sgl_ShaderObject_slang_component_type = R"doc()doc";

static const char *mkd_doc_sgl_ShaderObject_slang_element_type_layout = R"doc()doc";

static const char *mkd_doc_sgl_ShaderObject_write_to_cursor = R"doc()doc";

static const char *mkd_doc_sgl_ShaderOffset =
R"doc(Represents the offset of a shader variable relative to its enclosing
type/buffer/block.

A `ShaderOffset` can be used to store the offset of a shader variable
that might use ordinary/uniform data, resources like
textures/buffers/samplers, or some combination.

A `ShaderOffset` can also encode an invalid offset, to indicate that a
particular shader variable is not present.)doc";

static const char *mkd_doc_sgl_ShaderOffset_ShaderOffset = R"doc(Default constructor. Creates an invalid offset.)doc";

static const char *mkd_doc_sgl_ShaderOffset_ShaderOffset_2 = R"doc(Constructor.)doc";

static const char *mkd_doc_sgl_ShaderOffset_binding_array_index = R"doc()doc";

static const char *mkd_doc_sgl_ShaderOffset_binding_range_index = R"doc()doc";

static const char *mkd_doc_sgl_ShaderOffset_has_binding_offset = R"doc(Check whether this has valid binding offset)doc";

static const char *mkd_doc_sgl_ShaderOffset_has_uniform_offset = R"doc(Check whether this has valid uniform offset)doc";

static const char *mkd_doc_sgl_ShaderOffset_invalid = R"doc(Create an invalid offset.)doc";

static const char *mkd_doc_sgl_ShaderOffset_is_valid = R"doc(Check whether this offset is valid.)doc";

static const char *mkd_doc_sgl_ShaderOffset_operator_add =
R"doc(Adds another offset to this offset. Returns an invalid offset if
either offset is invalid.

)doc";

static const char *mkd_doc_sgl_ShaderOffset_operator_le = R"doc(Comparison.)doc";

static const char *mkd_doc_sgl_ShaderOffset_uniform_offset = R"doc()doc";

static const char *mkd_doc_sgl_ShaderOffset_zero = R"doc(Create a zero offset.)doc";

static const char *mkd_doc_sgl_ShaderProgram = R"doc()doc";

static const char *mkd_doc_sgl_ShaderProgramData = R"doc()doc";

static const char *mkd_doc_sgl_ShaderProgramData_class_name = R"doc()doc";

static const char *mkd_doc_sgl_ShaderProgramData_rhi_shader_program = R"doc()doc";

static const char *mkd_doc_sgl_ShaderProgramDesc = R"doc()doc";

static const char *mkd_doc_sgl_ShaderProgramDesc_entry_points = R"doc()doc";

static const char *mkd_doc_sgl_ShaderProgramDesc_label = R"doc()doc";

static const char *mkd_doc_sgl_ShaderProgramDesc_link_options = R"doc()doc";

static const char *mkd_doc_sgl_ShaderProgramDesc_modules = R"doc()doc";

static const char *mkd_doc_sgl_ShaderProgram_ShaderProgram = R"doc()doc";

static const char *mkd_doc_sgl_ShaderProgram_ShaderProgram_2 = R"doc()doc";

static const char *mkd_doc_sgl_ShaderProgram_ShaderProgram_3 = R"doc()doc";

static const char *mkd_doc_sgl_ShaderProgram_class_name = R"doc()doc";

static const char *mkd_doc_sgl_ShaderProgram_data = R"doc()doc";

static const char *mkd_doc_sgl_ShaderProgram_desc = R"doc()doc";

static const char *mkd_doc_sgl_ShaderProgram_layout = R"doc()doc";

static const char *mkd_doc_sgl_ShaderProgram_link =
R"doc(Links program and outputs the resulting ShaderProgramData to current
build info.

)doc";

static const char *mkd_doc_sgl_ShaderProgram_m_data = R"doc()doc";

static const char *mkd_doc_sgl_ShaderProgram_m_desc = R"doc()doc";

static const char *mkd_doc_sgl_ShaderProgram_m_registered_pipelines = R"doc()doc";

static const char *mkd_doc_sgl_ShaderProgram_m_session = R"doc()doc";

static const char *mkd_doc_sgl_ShaderProgram_operator_assign = R"doc()doc";

static const char *mkd_doc_sgl_ShaderProgram_operator_assign_2 = R"doc()doc";

static const char *mkd_doc_sgl_ShaderProgram_reflection = R"doc()doc";

static const char *mkd_doc_sgl_ShaderProgram_register_pipeline = R"doc()doc";

static const char *mkd_doc_sgl_ShaderProgram_release_rhi_resources = R"doc()doc";

static const char *mkd_doc_sgl_ShaderProgram_rhi_shader_program = R"doc()doc";

static const char *mkd_doc_sgl_ShaderProgram_store_built_data =
R"doc(Finds this program in current build and updates internal m_data to
point at it.

)doc";

static const char *mkd_doc_sgl_ShaderProgram_to_string = R"doc()doc";

static const char *mkd_doc_sgl_ShaderProgram_unregister_pipeline = R"doc()doc";

static const char *mkd_doc_sgl_ShaderStage = R"doc()doc";

static const char *mkd_doc_sgl_ShaderStage_amplification = R"doc()doc";

static const char *mkd_doc_sgl_ShaderStage_any_hit = R"doc()doc";

static const char *mkd_doc_sgl_ShaderStage_callable = R"doc()doc";

static const char *mkd_doc_sgl_ShaderStage_closest_hit = R"doc()doc";

static const char *mkd_doc_sgl_ShaderStage_compute = R"doc()doc";

static const char *mkd_doc_sgl_ShaderStage_domain = R"doc()doc";

static const char *mkd_doc_sgl_ShaderStage_fragment = R"doc()doc";

static const char *mkd_doc_sgl_ShaderStage_geometry = R"doc()doc";

static const char *mkd_doc_sgl_ShaderStage_hull = R"doc()doc";

static const char *mkd_doc_sgl_ShaderStage_info = R"doc()doc";

static const char *mkd_doc_sgl_ShaderStage_intersection = R"doc()doc";

static const char *mkd_doc_sgl_ShaderStage_mesh = R"doc()doc";

static const char *mkd_doc_sgl_ShaderStage_miss = R"doc()doc";

static const char *mkd_doc_sgl_ShaderStage_none = R"doc()doc";

static const char *mkd_doc_sgl_ShaderStage_ray_generation = R"doc()doc";

static const char *mkd_doc_sgl_ShaderStage_vertex = R"doc()doc";

static const char *mkd_doc_sgl_ShaderTable = R"doc()doc";

static const char *mkd_doc_sgl_ShaderTableDesc = R"doc()doc";

static const char *mkd_doc_sgl_ShaderTableDesc_callable_entry_points = R"doc()doc";

static const char *mkd_doc_sgl_ShaderTableDesc_hit_group_names = R"doc()doc";

static const char *mkd_doc_sgl_ShaderTableDesc_miss_entry_points = R"doc()doc";

static const char *mkd_doc_sgl_ShaderTableDesc_program = R"doc()doc";

static const char *mkd_doc_sgl_ShaderTableDesc_ray_gen_entry_points = R"doc()doc";

static const char *mkd_doc_sgl_ShaderTable_ShaderTable = R"doc()doc";

static const char *mkd_doc_sgl_ShaderTable_class_name = R"doc()doc";

static const char *mkd_doc_sgl_ShaderTable_m_rhi_shader_table = R"doc()doc";

static const char *mkd_doc_sgl_ShaderTable_release_rhi_resources = R"doc()doc";

static const char *mkd_doc_sgl_ShaderTable_rhi_shader_table = R"doc()doc";

static const char *mkd_doc_sgl_ShaderTable_to_string = R"doc()doc";

static const char *mkd_doc_sgl_SignatureBuffer =
R"doc(Stack-allocated signature buffer. Used in hot paths that need cheap,
append-only signature construction.)doc";

static const char *mkd_doc_sgl_SignatureBuffer_SignatureBuffer = R"doc()doc";

static const char *mkd_doc_sgl_SignatureBuffer_SignatureBuffer_2 = R"doc()doc";

static const char *mkd_doc_sgl_SignatureBuffer_add =
R"doc(Append string data exactly as bytes; no separators or terminators are
added.

)doc";

static const char *mkd_doc_sgl_SignatureBuffer_add_2 =
R"doc(Append string-view data exactly as bytes; no separators or terminators
are added.

)doc";

static const char *mkd_doc_sgl_SignatureBuffer_add_3 = R"doc(Append a null-terminated string without the trailing null byte.)doc";

static const char *mkd_doc_sgl_SignatureBuffer_add_4 = R"doc(Append a 32-bit value as fixed-width lower-case hexadecimal text.)doc";

static const char *mkd_doc_sgl_SignatureBuffer_add_5 = R"doc(Append a 64-bit value as fixed-width lower-case hexadecimal text.)doc";

static const char *mkd_doc_sgl_SignatureBuffer_add_bytes = R"doc(Shared append primitive used by all public add overloads.)doc";

static const char *mkd_doc_sgl_SignatureBuffer_m_buf = R"doc()doc";

static const char *mkd_doc_sgl_SignatureBuffer_operator_assign = R"doc()doc";

static const char *mkd_doc_sgl_SignatureBuffer_operator_lshift = R"doc()doc";

static const char *mkd_doc_sgl_SignatureBuffer_view = R"doc(Return a non-owning view of the accumulated signature bytes.)doc";

static const char *mkd_doc_sgl_SlangCompileError = R"doc(Exception thrown on compilation errors.)doc";

static const char *mkd_doc_sgl_SlangCompileError_SlangCompileError = R"doc()doc";

static const char *mkd_doc_sgl_SlangCompilerOptions = R"doc(Slang compiler options. Can be set when creating a Slang session.)doc";

static const char *mkd_doc_sgl_SlangCompilerOptions_debug_info =
R"doc(Specifies the level of debug information to include in the generated
code.)doc";

static const char *mkd_doc_sgl_SlangCompilerOptions_defines = R"doc(Specifies a list of preprocessor defines.)doc";

static const char *mkd_doc_sgl_SlangCompilerOptions_disable_warnings = R"doc(Specifies a list of warnings to disable (warning codes or names).)doc";

static const char *mkd_doc_sgl_SlangCompilerOptions_downstream_args =
R"doc(Specifies a list of additional arguments to be passed to the
downstream compiler. Only forwarded to downstream compilers that
accept pass-through arguments: DXC (D3D12) and NVRTC (CUDA). Ignored
for other backends. Arguments must be compatible with the selected
profile; use profile for target selection.)doc";

static const char *mkd_doc_sgl_SlangCompilerOptions_dump_intermediates = R"doc(When set will dump the intermediate source output.)doc";

static const char *mkd_doc_sgl_SlangCompilerOptions_dump_intermediates_prefix = R"doc(The file name prefix for the intermediate source output.)doc";

static const char *mkd_doc_sgl_SlangCompilerOptions_enable_experimental_features = R"doc(Enable experimental Slang features (required for neural module).)doc";

static const char *mkd_doc_sgl_SlangCompilerOptions_enable_warnings = R"doc(Specifies a list of warnings to enable (warning codes or names).)doc";

static const char *mkd_doc_sgl_SlangCompilerOptions_floating_point_mode = R"doc(Specifies the floating point mode.)doc";

static const char *mkd_doc_sgl_SlangCompilerOptions_include_paths =
R"doc(Specifies a list of include paths to be used when resolving
module/include paths.)doc";

static const char *mkd_doc_sgl_SlangCompilerOptions_matrix_layout = R"doc(Specifies the matrix layout. Defaults to row-major.)doc";

static const char *mkd_doc_sgl_SlangCompilerOptions_optimization = R"doc(Specifies the optimization level.)doc";

static const char *mkd_doc_sgl_SlangCompilerOptions_profile =
R"doc(Backend compilation profile, e.g. sm_6_6, spirv_1_6, or compute_75.
None selects device defaults. Explicit profiles do not inherit
optional device capabilities. Native Slang profiles can permit higher
shader requirements. CUDA profiles select an exact NVRTC architecture.)doc";

static const char *mkd_doc_sgl_SlangCompilerOptions_report_downstream_time = R"doc(Turn on/off downstream compilation time report.)doc";

static const char *mkd_doc_sgl_SlangCompilerOptions_report_perf_benchmark =
R"doc(Turn on/off reporting of time spend in different parts of the
compiler.)doc";

static const char *mkd_doc_sgl_SlangCompilerOptions_skip_spirv_validation =
R"doc(Specifies whether or not to skip the validation step after emitting
SPIRV.)doc";

static const char *mkd_doc_sgl_SlangCompilerOptions_warnings_as_errors =
R"doc(Specifies a list of warnings to be treated as errors (warning codes or
names, or "all" to indicate all warnings).)doc";

static const char *mkd_doc_sgl_SlangComponentData =
R"doc(Backing storage for one compilation. Slang components borrow their
session.)doc";

static const char *mkd_doc_sgl_SlangComponentData_SlangComponentData = R"doc()doc";

static const char *mkd_doc_sgl_SlangComponentData_component = R"doc()doc";

static const char *mkd_doc_sgl_SlangComponentData_device = R"doc()doc";

static const char *mkd_doc_sgl_SlangComponentData_m_device = R"doc()doc";

static const char *mkd_doc_sgl_SlangComponentData_session = R"doc()doc";

static const char *mkd_doc_sgl_SlangComponentData_slang_component_type = R"doc()doc";

static const char *mkd_doc_sgl_SlangDebugInfoLevel = R"doc(Slang debug info levels.)doc";

static const char *mkd_doc_sgl_SlangDebugInfoLevel_info = R"doc()doc";

static const char *mkd_doc_sgl_SlangDebugInfoLevel_maximal = R"doc(Emit as much debug information as possible for each target.)doc";

static const char *mkd_doc_sgl_SlangDebugInfoLevel_minimal =
R"doc(Emit as little debug information as possible, while still supporting
stack traces.)doc";

static const char *mkd_doc_sgl_SlangDebugInfoLevel_none = R"doc(No debug information.)doc";

static const char *mkd_doc_sgl_SlangDebugInfoLevel_standard =
R"doc(Emit whatever is the standard level of debug information for each
target.)doc";

static const char *mkd_doc_sgl_SlangEntryPoint = R"doc()doc";

static const char *mkd_doc_sgl_SlangEntryPointData = R"doc()doc";

static const char *mkd_doc_sgl_SlangEntryPointData_class_name = R"doc()doc";

static const char *mkd_doc_sgl_SlangEntryPointData_layout =
R"doc(Layout of the entry point, owned by component. Computed on first use
because it is expensive for large modules and not needed to link a
program.)doc";

static const char *mkd_doc_sgl_SlangEntryPointData_name = R"doc()doc";

static const char *mkd_doc_sgl_SlangEntryPointDesc = R"doc()doc";

static const char *mkd_doc_sgl_SlangEntryPointDesc_name = R"doc(Name of the entry point as declared in its module.)doc";

static const char *mkd_doc_sgl_SlangEntryPointDesc_new_name =
R"doc(Name to expose the entry point under, if renamed. Empty to keep the
declared name.)doc";

static const char *mkd_doc_sgl_SlangEntryPointDesc_specialization_args = R"doc(Specialization arguments for generic entrypoints.)doc";

static const char *mkd_doc_sgl_SlangEntryPointDesc_type_conformances = R"doc()doc";

static const char *mkd_doc_sgl_SlangEntryPointDesc_type_lookup_module =
R"doc(Module to use for type lookups (type conformances, specialization
args). When entry point is from a composed module, this contains the
composed module.)doc";

static const char *mkd_doc_sgl_SlangEntryPoint_SlangEntryPoint = R"doc()doc";

static const char *mkd_doc_sgl_SlangEntryPoint_class_name = R"doc()doc";

static const char *mkd_doc_sgl_SlangEntryPoint_create_build_context = R"doc(Helper to create a build context for entry point operations.)doc";

static const char *mkd_doc_sgl_SlangEntryPoint_data = R"doc()doc";

static const char *mkd_doc_sgl_SlangEntryPoint_desc = R"doc()doc";

static const char *mkd_doc_sgl_SlangEntryPoint_init =
R"doc(Inits slang entry point and outputs the resulting SlangEntryPointData
in current build info.

)doc";

static const char *mkd_doc_sgl_SlangEntryPoint_layout = R"doc()doc";

static const char *mkd_doc_sgl_SlangEntryPoint_m_data = R"doc()doc";

static const char *mkd_doc_sgl_SlangEntryPoint_m_desc = R"doc()doc";

static const char *mkd_doc_sgl_SlangEntryPoint_m_module = R"doc()doc";

static const char *mkd_doc_sgl_SlangEntryPoint_module = R"doc()doc";

static const char *mkd_doc_sgl_SlangEntryPoint_name = R"doc()doc";

static const char *mkd_doc_sgl_SlangEntryPoint_populate_build_data = R"doc(Repopulates a build structure with reference to internal m_data ptr.)doc";

static const char *mkd_doc_sgl_SlangEntryPoint_rename = R"doc()doc";

static const char *mkd_doc_sgl_SlangEntryPoint_slang_entry_point = R"doc()doc";

static const char *mkd_doc_sgl_SlangEntryPoint_slang_layout = R"doc(Slang layout of the entry point, computed on first use.)doc";

static const char *mkd_doc_sgl_SlangEntryPoint_specialize =
R"doc(Returns a specialized version of a generic entry point.

Args:
    specialization_args: The specialization arguments for generic
                         parameters.

)doc";

static const char *mkd_doc_sgl_SlangEntryPoint_stage = R"doc()doc";

static const char *mkd_doc_sgl_SlangEntryPoint_store_built_data =
R"doc(Finds this entry point in current build and updates internal m_data to
point at it.

)doc";

static const char *mkd_doc_sgl_SlangEntryPoint_to_string = R"doc()doc";

static const char *mkd_doc_sgl_SlangEntryPoint_with_name = R"doc(Returns a copy of the entry point with a new name.)doc";

static const char *mkd_doc_sgl_SlangFloatingPointMode = R"doc(Slang floating point modes.)doc";

static const char *mkd_doc_sgl_SlangFloatingPointMode_default = R"doc()doc";

static const char *mkd_doc_sgl_SlangFloatingPointMode_fast = R"doc()doc";

static const char *mkd_doc_sgl_SlangFloatingPointMode_info = R"doc()doc";

static const char *mkd_doc_sgl_SlangFloatingPointMode_precise = R"doc()doc";

static const char *mkd_doc_sgl_SlangLinkOptions =
R"doc(Slang link options. These can optionally be set when linking a shader
program.)doc";

static const char *mkd_doc_sgl_SlangLinkOptions_debug_info =
R"doc(Specifies the level of debug information to include in the generated
code.)doc";

static const char *mkd_doc_sgl_SlangLinkOptions_downstream_args =
R"doc(Specifies a list of additional arguments to be passed to the
downstream compiler. Only forwarded to downstream compilers that
accept pass-through arguments: DXC (D3D12) and NVRTC (CUDA). Ignored
for other backends. Arguments must be compatible with the session's
selected profile; use profile for target selection.)doc";

static const char *mkd_doc_sgl_SlangLinkOptions_dump_intermediates = R"doc(When set will dump the intermediate source output.)doc";

static const char *mkd_doc_sgl_SlangLinkOptions_dump_intermediates_prefix = R"doc(The file name prefix for the intermediate source output.)doc";

static const char *mkd_doc_sgl_SlangLinkOptions_floating_point_mode = R"doc(Specifies the floating point mode.)doc";

static const char *mkd_doc_sgl_SlangLinkOptions_optimization = R"doc(Specifies the optimization level.)doc";

static const char *mkd_doc_sgl_SlangMatrixLayout = R"doc(Slang matrix layout modes.)doc";

static const char *mkd_doc_sgl_SlangMatrixLayout_column_major = R"doc()doc";

static const char *mkd_doc_sgl_SlangMatrixLayout_info = R"doc()doc";

static const char *mkd_doc_sgl_SlangMatrixLayout_row_major = R"doc()doc";

static const char *mkd_doc_sgl_SlangModule = R"doc()doc";

static const char *mkd_doc_sgl_SlangModuleData = R"doc()doc";

static const char *mkd_doc_sgl_SlangModuleData_class_name = R"doc()doc";

static const char *mkd_doc_sgl_SlangModuleData_name = R"doc()doc";

static const char *mkd_doc_sgl_SlangModuleData_path = R"doc()doc";

static const char *mkd_doc_sgl_SlangModuleData_slang_module = R"doc(The underlying slang module (null for composed modules).)doc";

static const char *mkd_doc_sgl_SlangModuleDesc = R"doc()doc";

static const char *mkd_doc_sgl_SlangModuleDesc_is_composed = R"doc(Returns true if this is a composed module (has source modules).)doc";

static const char *mkd_doc_sgl_SlangModuleDesc_module_name = R"doc(Required module name)doc";

static const char *mkd_doc_sgl_SlangModuleDesc_path = R"doc(If source specified, additional path for compilation.)doc";

static const char *mkd_doc_sgl_SlangModuleDesc_source =
R"doc(Optional module source. If not specified slang module resolution is
used.)doc";

static const char *mkd_doc_sgl_SlangModuleDesc_source_modules =
R"doc(Source modules that are composed together to form this module (for
composed modules only).)doc";

static const char *mkd_doc_sgl_SlangModuleDesc_type_conformances = R"doc(Type conformances to apply when composing modules.)doc";

static const char *mkd_doc_sgl_SlangModule_SlangModule = R"doc()doc";

static const char *mkd_doc_sgl_SlangModule_SlangModule_2 = R"doc()doc";

static const char *mkd_doc_sgl_SlangModule_SlangModule_3 = R"doc()doc";

static const char *mkd_doc_sgl_SlangModule_break_strong_reference_to_session =
R"doc(Unlinks the session reference for modules that are referred to by the
session to avoid ref loops. The module is no longer returned by later
loads, so callers always get a module that keeps the session alive.

)doc";

static const char *mkd_doc_sgl_SlangModule_class_name = R"doc()doc";

static const char *mkd_doc_sgl_SlangModule_create_entry_point =
R"doc(Create a new entry point with optional type conformances, using full
build context.

)doc";

static const char *mkd_doc_sgl_SlangModule_data = R"doc()doc";

static const char *mkd_doc_sgl_SlangModule_data_2 = R"doc()doc";

static const char *mkd_doc_sgl_SlangModule_desc = R"doc(Descriptor that holds all data required to create this module.)doc";

static const char *mkd_doc_sgl_SlangModule_entry_point = R"doc(Get an entry point, optionally applying type conformances to it.)doc";

static const char *mkd_doc_sgl_SlangModule_entry_points = R"doc(Return vector of all current entry points in the module.)doc";

static const char *mkd_doc_sgl_SlangModule_has_entry_point = R"doc()doc";

static const char *mkd_doc_sgl_SlangModule_is_composed = R"doc(Returns true if this is a composed module.)doc";

static const char *mkd_doc_sgl_SlangModule_layout = R"doc(Combined layout reflecting the primary module and all linked modules.)doc";

static const char *mkd_doc_sgl_SlangModule_load =
R"doc(Loads slang module and outputs the resulting SlangModuleData in
current build info.

)doc";

static const char *mkd_doc_sgl_SlangModule_m_cached_layout = R"doc()doc";

static const char *mkd_doc_sgl_SlangModule_m_data = R"doc()doc";

static const char *mkd_doc_sgl_SlangModule_m_desc = R"doc()doc";

static const char *mkd_doc_sgl_SlangModule_m_registered_entry_points = R"doc()doc";

static const char *mkd_doc_sgl_SlangModule_m_session = R"doc()doc";

static const char *mkd_doc_sgl_SlangModule_module_decl =
R"doc(Get root decl ref for this module. Throws for composed modules (no
single module to reflect).

)doc";

static const char *mkd_doc_sgl_SlangModule_name = R"doc(Module name.)doc";

static const char *mkd_doc_sgl_SlangModule_operator_assign = R"doc()doc";

static const char *mkd_doc_sgl_SlangModule_operator_assign_2 = R"doc()doc";

static const char *mkd_doc_sgl_SlangModule_path =
R"doc(Module source path. This can be empty if the module was generated from
a string.

)doc";

static const char *mkd_doc_sgl_SlangModule_populate_build_data = R"doc(Repopulates a build structure with reference to internal m_data ptr.)doc";

static const char *mkd_doc_sgl_SlangModule_register_entry_point = R"doc()doc";

static const char *mkd_doc_sgl_SlangModule_session = R"doc(The session from which this module was built.)doc";

static const char *mkd_doc_sgl_SlangModule_slang_component_type =
R"doc(Returns the component type for this module. For composed modules,
returns the composite. For regular modules, returns the slang module.

)doc";

static const char *mkd_doc_sgl_SlangModule_slang_module = R"doc(Internal slang module (null for composed modules).)doc";

static const char *mkd_doc_sgl_SlangModule_source_modules =
R"doc(Source modules that make up this composed module (empty for non-
composed modules).

)doc";

static const char *mkd_doc_sgl_SlangModule_store_built_data =
R"doc(Finds this module in current build and updates internal m_data to
point at it.

)doc";

static const char *mkd_doc_sgl_SlangModule_to_string = R"doc(Text summary of the module.)doc";

static const char *mkd_doc_sgl_SlangModule_unregister_entry_point = R"doc()doc";

static const char *mkd_doc_sgl_SlangOptimizationLevel = R"doc(Slang optimization levels.)doc";

static const char *mkd_doc_sgl_SlangOptimizationLevel_default = R"doc(Default optimization level: balance code quality and compilation time.)doc";

static const char *mkd_doc_sgl_SlangOptimizationLevel_high = R"doc(Optimize aggressively.)doc";

static const char *mkd_doc_sgl_SlangOptimizationLevel_info = R"doc()doc";

static const char *mkd_doc_sgl_SlangOptimizationLevel_maximal =
R"doc(Include optimizations that may take a very long time, or may involve
severe space-vs-speed tradeoffs.)doc";

static const char *mkd_doc_sgl_SlangOptimizationLevel_none = R"doc(No optimizations.)doc";

static const char *mkd_doc_sgl_SlangSession = R"doc(A slang session, used to load modules and link programs.)doc";

static const char *mkd_doc_sgl_SlangSessionBuild =
R"doc(Intermediate structure used during a build that stores new session,
module, program and entry point information. This is populated during
a build, then applied to all built modules/entrypoints/programs at
once on success.)doc";

static const char *mkd_doc_sgl_SlangSessionBuild_entry_points = R"doc()doc";

static const char *mkd_doc_sgl_SlangSessionBuild_modules = R"doc()doc";

static const char *mkd_doc_sgl_SlangSessionBuild_programs = R"doc()doc";

static const char *mkd_doc_sgl_SlangSessionBuild_session = R"doc()doc";

static const char *mkd_doc_sgl_SlangSessionData = R"doc(Internal data stored once the slang session has been created.)doc";

static const char *mkd_doc_sgl_SlangSessionData_cache_enabled = R"doc(True if session cache is enabled.)doc";

static const char *mkd_doc_sgl_SlangSessionData_cache_include_paths = R"doc(One cache path for each include path under the root cache path.)doc";

static const char *mkd_doc_sgl_SlangSessionData_cache_path = R"doc(Cache root path.)doc";

static const char *mkd_doc_sgl_SlangSessionData_class_name = R"doc()doc";

static const char *mkd_doc_sgl_SlangSessionData_enable_nvapi = R"doc(Whether this session requires the NVAPI declarations.)doc";

static const char *mkd_doc_sgl_SlangSessionData_include_paths = R"doc(List of include paths used for resolving module/include paths.)doc";

static const char *mkd_doc_sgl_SlangSessionData_loaded_modules = R"doc(Set of all currently loaded slang modules.)doc";

static const char *mkd_doc_sgl_SlangSessionData_resolve_module_name =
R"doc(Finds fully qualified module name by scanning the cache and include
paths.

)doc";

static const char *mkd_doc_sgl_SlangSessionData_slang_session = R"doc(Pointer to internal slang session.)doc";

static const char *mkd_doc_sgl_SlangSessionData_uid = R"doc(Unique session hash.)doc";

static const char *mkd_doc_sgl_SlangSessionDesc = R"doc(Descriptor for slang session initialization.)doc";

static const char *mkd_doc_sgl_SlangSessionDesc_add_default_include_paths = R"doc()doc";

static const char *mkd_doc_sgl_SlangSessionDesc_cache_path = R"doc()doc";

static const char *mkd_doc_sgl_SlangSessionDesc_compiler_options = R"doc()doc";

static const char *mkd_doc_sgl_SlangSession_SlangSession = R"doc()doc";

static const char *mkd_doc_sgl_SlangSession_class_name = R"doc()doc";

static const char *mkd_doc_sgl_SlangSession_compose_modules =
R"doc(Compose multiple modules into a single composed module. The composed
module provides a unified layout and entry point access across all
source modules. Unlike loading, every call creates a new module.

)doc";

static const char *mkd_doc_sgl_SlangSession_create_module = R"doc(Helper to create a module, updating cache afterwards.)doc";

static const char *mkd_doc_sgl_SlangSession_create_session = R"doc()doc";

static const char *mkd_doc_sgl_SlangSession_data = R"doc()doc";

static const char *mkd_doc_sgl_SlangSession_desc = R"doc()doc";

static const char *mkd_doc_sgl_SlangSession_device = R"doc()doc";

static const char *mkd_doc_sgl_SlangSession_enable_prefetch =
R"doc(Accept prefetch requests until the session is first used. Called by
the device for its default session.

)doc";

static const char *mkd_doc_sgl_SlangSession_enqueue_prefetch =
R"doc(Queue a module for prefetching, or warn if this session does not
prefetch.

)doc";

static const char *mkd_doc_sgl_SlangSession_finish_prefetch =
R"doc(End prefetching: stop accepting prefetch requests and wait for the
prefetch worker to finish. Called by every function that uses the
Slang session or the device's Slang global session. Cheap once
prefetching has ended.

)doc";

static const char *mkd_doc_sgl_SlangSession_forget_loaded_module = R"doc()doc";

static const char *mkd_doc_sgl_SlangSession_get_slang_session =
R"doc(Get the Slang session. Ends prefetching and may wait for it (see
prefetch_module).

)doc";

static const char *mkd_doc_sgl_SlangSession_init = R"doc()doc";

static const char *mkd_doc_sgl_SlangSession_is_prefetching = R"doc(True while module prefetching is possible (see prefetch_module).)doc";

static const char *mkd_doc_sgl_SlangSession_link_program = R"doc(Link a program with a set of modules and entry points.)doc";

static const char *mkd_doc_sgl_SlangSession_load_cached_module =
R"doc(Return the live module loaded with the same descriptor, or create and
remember a new one.

)doc";

static const char *mkd_doc_sgl_SlangSession_load_module =
R"doc(Load a module by name. Returns the existing module if load_module
already loaded the same name and that module is still alive.

)doc";

static const char *mkd_doc_sgl_SlangSession_load_module_from_source =
R"doc(Load a module from string source code. Returns the existing module if
load_module_from_source already loaded the same name, source and path
and that module is still alive.

)doc";

static const char *mkd_doc_sgl_SlangSession_load_nvapi_module =
R"doc(Load the NVAPI declarations if the session needs them and they are not
loaded yet.

)doc";

static const char *mkd_doc_sgl_SlangSession_load_program =
R"doc(Load a program from a given module with a set of entry points.
Internally this simply wraps link_program without requiring the user
to explicitly load modules.

)doc";

static const char *mkd_doc_sgl_SlangSession_load_source = R"doc(Load the source code for a given module.)doc";

static const char *mkd_doc_sgl_SlangSession_m_data = R"doc(Data pointer contains all slang pointers + data resulting from build.)doc";

static const char *mkd_doc_sgl_SlangSession_m_desc = R"doc(Descriptor containing all info required to build the session.)doc";

static const char *mkd_doc_sgl_SlangSession_m_device = R"doc()doc";

static const char *mkd_doc_sgl_SlangSession_m_loaded_modules =
R"doc(Live modules created by load_module and load_module_from_source, by
module name. Entries are removed when the module is destroyed.)doc";

static const char *mkd_doc_sgl_SlangSession_m_nvapi_module = R"doc(Global NVAPI module linked to all programs.)doc";

static const char *mkd_doc_sgl_SlangSession_m_prefetcher =
R"doc(Loads modules on a background thread. Only set for the device's
default session. Lives until the session is destroyed, as
_finish_prefetch() reads it without synchronization.)doc";

static const char *mkd_doc_sgl_SlangSession_m_registered_modules =
R"doc(All loaded sgl modules (wrappers around IModule returned from
load_module).
Note: this is a vector, as order of creation matters.)doc";

static const char *mkd_doc_sgl_SlangSession_m_registered_programs = R"doc(All created sgl programs (via link_program))doc";

static const char *mkd_doc_sgl_SlangSession_prefetch_module =
R"doc(Load a module on a background thread, so that a later load_module of
the same module is fast.

Only the device's default session supports prefetching (see
Device::prefetch_module), and only until it is first used: the first
call that loads a module, links a program or accesses the Slang
session waits for the background thread and ends prefetching. Later
prefetch requests are ignored with a warning.

Prefetching is a hint: errors are reported by the later load_module,
not here.

)doc";

static const char *mkd_doc_sgl_SlangSession_prefetch_module_from_source =
R"doc(Load a module from source on a background thread. Same rules as
prefetch_module.

)doc";

static const char *mkd_doc_sgl_SlangSession_recreate_session =
R"doc(Fully recreates this session and any loaded modules or linked
programs.

)doc";

static const char *mkd_doc_sgl_SlangSession_register_module = R"doc()doc";

static const char *mkd_doc_sgl_SlangSession_register_program = R"doc()doc";

static const char *mkd_doc_sgl_SlangSession_stop_prefetch =
R"doc(End prefetching, discarding queued requests. Used when closing the
device.

)doc";

static const char *mkd_doc_sgl_SlangSession_to_string = R"doc()doc";

static const char *mkd_doc_sgl_SlangSession_unregister_module = R"doc()doc";

static const char *mkd_doc_sgl_SlangSession_unregister_program = R"doc()doc";

static const char *mkd_doc_sgl_SlangSession_update_module_cache_and_dependencies = R"doc()doc";

static const char *mkd_doc_sgl_SlangSession_wait_for_prefetch =
R"doc(Wait for prefetched modules to finish loading. Ends prefetching (see
prefetch_module).

)doc";

static const char *mkd_doc_sgl_SlangSession_write_module_to_cache = R"doc()doc";

static const char *mkd_doc_sgl_SpecializationArg =
R"doc(Specialization argument for generic entrypoints.

Mirrors slang::SpecializationArg but uses string values for Python
compatibility.)doc";

static const char *mkd_doc_sgl_SpecializationArgKind =
R"doc(Kind of specialization argument (mirrors
slang::SpecializationArg::Kind).)doc";

static const char *mkd_doc_sgl_SpecializationArgKind_expr = R"doc(Specialize with an expression (e.g., integer constant).)doc";

static const char *mkd_doc_sgl_SpecializationArgKind_info = R"doc()doc";

static const char *mkd_doc_sgl_SpecializationArgKind_type = R"doc(Specialize with a type.)doc";

static const char *mkd_doc_sgl_SpecializationArgKind_unknown = R"doc(An invalid specialization argument.)doc";

static const char *mkd_doc_sgl_SpecializationArg_SpecializationArg = R"doc()doc";

static const char *mkd_doc_sgl_SpecializationArg_SpecializationArg_2 = R"doc()doc";

static const char *mkd_doc_sgl_SpecializationArg_from_expr = R"doc(Create an expression specialization argument.)doc";

static const char *mkd_doc_sgl_SpecializationArg_from_type = R"doc(Create a type specialization argument.)doc";

static const char *mkd_doc_sgl_SpecializationArg_kind = R"doc()doc";

static const char *mkd_doc_sgl_SpecializationArg_to_string = R"doc()doc";

static const char *mkd_doc_sgl_SpecializationArg_value =
R"doc(Type name (for SpecializationArgKind::type) or expression string (for
SpecializationArgKind::expr).)doc";

static const char *mkd_doc_sgl_StencilOp = R"doc()doc";

static const char *mkd_doc_sgl_StencilOp_decrement_saturate = R"doc()doc";

static const char *mkd_doc_sgl_StencilOp_decrement_wrap = R"doc()doc";

static const char *mkd_doc_sgl_StencilOp_increment_saturate = R"doc()doc";

static const char *mkd_doc_sgl_StencilOp_increment_wrap = R"doc()doc";

static const char *mkd_doc_sgl_StencilOp_info = R"doc()doc";

static const char *mkd_doc_sgl_StencilOp_invert = R"doc()doc";

static const char *mkd_doc_sgl_StencilOp_keep = R"doc()doc";

static const char *mkd_doc_sgl_StencilOp_replace = R"doc()doc";

static const char *mkd_doc_sgl_StencilOp_zero = R"doc()doc";

static const char *mkd_doc_sgl_StoreOp = R"doc()doc";

static const char *mkd_doc_sgl_StoreOp_dont_care = R"doc()doc";

static const char *mkd_doc_sgl_StoreOp_info = R"doc()doc";

static const char *mkd_doc_sgl_StoreOp_store = R"doc()doc";

static const char *mkd_doc_sgl_Stream = R"doc(Base class for all stream objects.)doc";

static const char *mkd_doc_sgl_Stream_class_name = R"doc()doc";

static const char *mkd_doc_sgl_Stream_close =
R"doc(Close the stream. No further read/writes are allowed.

Note:
    This is a no-op if the stream is already closed.

)doc";

static const char *mkd_doc_sgl_Stream_flush = R"doc(Flush the internal buffers.)doc";

static const char *mkd_doc_sgl_Stream_is_open = R"doc(Returns true if the stream is open.)doc";

static const char *mkd_doc_sgl_Stream_is_readable = R"doc(Returns true if the stream is readable.)doc";

static const char *mkd_doc_sgl_Stream_is_writable = R"doc(Returns true if the stream is writable.)doc";

static const char *mkd_doc_sgl_Stream_read =
R"doc(Read data from the stream. Throws an exception if not all data could
be read.

)doc";

static const char *mkd_doc_sgl_Stream_seek = R"doc(Seeks a position within the stream.)doc";

static const char *mkd_doc_sgl_Stream_size = R"doc(Get the size of the stream.)doc";

static const char *mkd_doc_sgl_Stream_tell = R"doc(Get the current position in the stream.)doc";

static const char *mkd_doc_sgl_Stream_truncate =
R"doc(Truncate the stream to the given size. Throws an exception if stream
is in read-only mode or does not support truncation.

)doc";

static const char *mkd_doc_sgl_Stream_write =
R"doc(Write data to the stream. Throws an exception if not all data could be
written.

)doc";

static const char *mkd_doc_sgl_SubresourceData = R"doc()doc";

static const char *mkd_doc_sgl_SubresourceData_data = R"doc()doc";

static const char *mkd_doc_sgl_SubresourceData_row_pitch = R"doc()doc";

static const char *mkd_doc_sgl_SubresourceData_size = R"doc()doc";

static const char *mkd_doc_sgl_SubresourceData_slice_pitch = R"doc()doc";

static const char *mkd_doc_sgl_SubresourceLayout = R"doc()doc";

static const char *mkd_doc_sgl_SubresourceLayout_block_height = R"doc(Block height in texels (1 for uncompressed formats).)doc";

static const char *mkd_doc_sgl_SubresourceLayout_block_width = R"doc(Block width in texels (1 for uncompressed formats).)doc";

static const char *mkd_doc_sgl_SubresourceLayout_col_pitch =
R"doc(Stride in bytes between columns (i.e. blocks) of the subresource
tensor.)doc";

static const char *mkd_doc_sgl_SubresourceLayout_row_count =
R"doc(Number of rows. For uncompressed formats this matches size.y. For
compressed formats this matches align_up(size.y, block_height) /
block_height.)doc";

static const char *mkd_doc_sgl_SubresourceLayout_row_pitch = R"doc(Stride in bytes between rows of the subresource tensor.)doc";

static const char *mkd_doc_sgl_SubresourceLayout_size = R"doc(Dimensions of the subresource (in texels).)doc";

static const char *mkd_doc_sgl_SubresourceLayout_size_in_bytes =
R"doc(Overall size required to fit the subresource data (typically size.z *
slice_pitch).)doc";

static const char *mkd_doc_sgl_SubresourceLayout_slice_pitch = R"doc(Stride in bytes between slices of the subresource tensor.)doc";

static const char *mkd_doc_sgl_SubresourceRange = R"doc()doc";

static const char *mkd_doc_sgl_SubresourceRange_layer = R"doc(First array layer.)doc";

static const char *mkd_doc_sgl_SubresourceRange_layer_count = R"doc(Number of array layers.)doc";

static const char *mkd_doc_sgl_SubresourceRange_mip = R"doc(Most detailed mip level.)doc";

static const char *mkd_doc_sgl_SubresourceRange_mip_count = R"doc(Number of mip levels.)doc";

static const char *mkd_doc_sgl_SubresourceRange_operator_le = R"doc()doc";

static const char *mkd_doc_sgl_SubresourceRange_to_string = R"doc()doc";

static const char *mkd_doc_sgl_Surface = R"doc()doc";

static const char *mkd_doc_sgl_SurfaceConfig = R"doc()doc";

static const char *mkd_doc_sgl_SurfaceConfig_desired_image_count = R"doc(Desired number of images.)doc";

static const char *mkd_doc_sgl_SurfaceConfig_format = R"doc(Surface texture format.)doc";

static const char *mkd_doc_sgl_SurfaceConfig_height = R"doc(Surface texture height.)doc";

static const char *mkd_doc_sgl_SurfaceConfig_usage = R"doc(Surface texture usage.)doc";

static const char *mkd_doc_sgl_SurfaceConfig_vsync = R"doc(Enable/disable vertical synchronization.)doc";

static const char *mkd_doc_sgl_SurfaceConfig_width = R"doc(Surface texture width.)doc";

static const char *mkd_doc_sgl_SurfaceInfo = R"doc()doc";

static const char *mkd_doc_sgl_SurfaceInfo_formats = R"doc(Supported texture formats.)doc";

static const char *mkd_doc_sgl_SurfaceInfo_preferred_format = R"doc(Preferred format for the surface.)doc";

static const char *mkd_doc_sgl_SurfaceInfo_supported_usage = R"doc(Supported texture usages.)doc";

static const char *mkd_doc_sgl_Surface_Surface = R"doc()doc";

static const char *mkd_doc_sgl_Surface_Surface_2 = R"doc()doc";

static const char *mkd_doc_sgl_Surface_acquire_next_image = R"doc(Acquries the next surface image.)doc";

static const char *mkd_doc_sgl_Surface_class_name = R"doc()doc";

static const char *mkd_doc_sgl_Surface_config = R"doc(Returns the surface config.)doc";

static const char *mkd_doc_sgl_Surface_configure = R"doc(Configure the surface.)doc";

static const char *mkd_doc_sgl_Surface_get_images = R"doc()doc";

static const char *mkd_doc_sgl_Surface_info = R"doc(Returns the surface info.)doc";

static const char *mkd_doc_sgl_Surface_m_config = R"doc()doc";

static const char *mkd_doc_sgl_Surface_m_device = R"doc()doc";

static const char *mkd_doc_sgl_Surface_m_info = R"doc()doc";

static const char *mkd_doc_sgl_Surface_m_rhi_surface = R"doc()doc";

static const char *mkd_doc_sgl_Surface_present = R"doc(Present the previously acquire image.)doc";

static const char *mkd_doc_sgl_Surface_unconfigure = R"doc(Unconfigure the surface.)doc";

static const char *mkd_doc_sgl_TentFilter = R"doc()doc";

static const char *mkd_doc_sgl_TentFilter_TentFilter = R"doc()doc";

static const char *mkd_doc_sgl_TentFilter_eval = R"doc()doc";

static const char *mkd_doc_sgl_TentFilter_m_inv_radius = R"doc()doc";

static const char *mkd_doc_sgl_TentFilter_m_radius = R"doc()doc";

static const char *mkd_doc_sgl_TentFilter_radius = R"doc()doc";

static const char *mkd_doc_sgl_Texture = R"doc()doc";

static const char *mkd_doc_sgl_TextureAddressingMode = R"doc()doc";

static const char *mkd_doc_sgl_TextureAddressingMode_clamp_to_border = R"doc()doc";

static const char *mkd_doc_sgl_TextureAddressingMode_clamp_to_edge = R"doc()doc";

static const char *mkd_doc_sgl_TextureAddressingMode_info = R"doc()doc";

static const char *mkd_doc_sgl_TextureAddressingMode_mirror_once = R"doc()doc";

static const char *mkd_doc_sgl_TextureAddressingMode_mirror_repeat = R"doc()doc";

static const char *mkd_doc_sgl_TextureAddressingMode_wrap = R"doc()doc";

static const char *mkd_doc_sgl_TextureAspect = R"doc()doc";

static const char *mkd_doc_sgl_TextureAspect_all = R"doc()doc";

static const char *mkd_doc_sgl_TextureAspect_depth_only = R"doc()doc";

static const char *mkd_doc_sgl_TextureAspect_info = R"doc()doc";

static const char *mkd_doc_sgl_TextureAspect_stencil_only = R"doc()doc";

static const char *mkd_doc_sgl_TextureDesc = R"doc()doc";

static const char *mkd_doc_sgl_TextureDesc_array_length = R"doc(Array length.)doc";

static const char *mkd_doc_sgl_TextureDesc_data = R"doc()doc";

static const char *mkd_doc_sgl_TextureDesc_default_state = R"doc()doc";

static const char *mkd_doc_sgl_TextureDesc_depth = R"doc(Depth in pixels.)doc";

static const char *mkd_doc_sgl_TextureDesc_format = R"doc(Texture format.)doc";

static const char *mkd_doc_sgl_TextureDesc_height = R"doc(Height in pixels.)doc";

static const char *mkd_doc_sgl_TextureDesc_label = R"doc(Debug label.)doc";

static const char *mkd_doc_sgl_TextureDesc_memory_type = R"doc()doc";

static const char *mkd_doc_sgl_TextureDesc_mip_count = R"doc(Number of mip levels (ALL_MIPS for all mip levels).)doc";

static const char *mkd_doc_sgl_TextureDesc_sample_count = R"doc(Number of samples per pixel.)doc";

static const char *mkd_doc_sgl_TextureDesc_sample_quality = R"doc(Quality level for multisampled textures.)doc";

static const char *mkd_doc_sgl_TextureDesc_sampler =
R"doc(Default sampler to use for the texture. This specifies the sampler for
combined texture/sampler descriptor handles when getting
Texture::descriptor_handle_combined. On CUDA, texture objects are
always combined texture/sampler objects, so this sampler is used for
all texture access. If not specified, tri-linear filtering and wrap
addressing mode will be used.)doc";

static const char *mkd_doc_sgl_TextureDesc_type = R"doc(Texture type.)doc";

static const char *mkd_doc_sgl_TextureDesc_usage = R"doc()doc";

static const char *mkd_doc_sgl_TextureDesc_width = R"doc(Width in pixels.)doc";

static const char *mkd_doc_sgl_TextureFilteringMode = R"doc()doc";

static const char *mkd_doc_sgl_TextureFilteringMode_info = R"doc()doc";

static const char *mkd_doc_sgl_TextureFilteringMode_linear = R"doc()doc";

static const char *mkd_doc_sgl_TextureFilteringMode_point = R"doc()doc";

static const char *mkd_doc_sgl_TextureLoader = R"doc(Utility class for loading textures from bitmaps and image files.)doc";

static const char *mkd_doc_sgl_TextureLoader_EncodedImageView =
R"doc(Borrowed encoded image data. The data and name must remain alive until
load_textures() returns.)doc";

static const char *mkd_doc_sgl_TextureLoader_EncodedImageView_data = R"doc()doc";

static const char *mkd_doc_sgl_TextureLoader_EncodedImageView_name = R"doc()doc";

static const char *mkd_doc_sgl_TextureLoader_Options = R"doc()doc";

static const char *mkd_doc_sgl_TextureLoader_Options_allocate_mips = R"doc(Allocate mip levels for the texture.)doc";

static const char *mkd_doc_sgl_TextureLoader_Options_extend_alpha =
R"doc(Extend RGB to RGBA if the RGB texture format cannot support the
requested usage.)doc";

static const char *mkd_doc_sgl_TextureLoader_Options_generate_mips = R"doc(Generate mip levels for the texture.)doc";

static const char *mkd_doc_sgl_TextureLoader_Options_load_as_normalized = R"doc(Load 8/16-bit integer data as normalized resource format.)doc";

static const char *mkd_doc_sgl_TextureLoader_Options_max_mip_count =
R"doc(Limit the full mip count implied by the texture dimensions; zero means
unrestricted. For power-of-two textures, 13 allows up to 4096. Non-
power-of-two dimensions use floor(log2(size)) + 1. DDS selects
authored mips by their dimensions, or warns and uses the smallest mip
if none fits. Other images are reduced before upload using successive
box-filtered halvings.)doc";

static const char *mkd_doc_sgl_TextureLoader_Options_srgb_mode =
R"doc(Color interpretation after channel expansion. sRGB sampling is
supported for 8-bit RGBA; other component types and preserved R/RG
layouts retain their usual formats. DDS preserves its authored format
in automatic mode; explicit modes select the corresponding sRGB or
linear variant when one exists, otherwise leaving the format
unchanged. Stored texels, alpha, and DDS mipmaps and layout are
unchanged.)doc";

static const char *mkd_doc_sgl_TextureLoader_Options_usage =
R"doc(Resource usage flags for the texture. Render-target or unordered-
access usage will be added automatically if ``generate_mips`` is true.)doc";

static const char *mkd_doc_sgl_TextureLoader_Options_y_handling =
R"doc(Strategy for handling Y (greyscale) bitmaps, independent of sRGB
interpretation. Expansion preserves component type and gamma encoding;
explicit R/RG bitmaps are unchanged.)doc";

static const char *mkd_doc_sgl_TextureLoader_Options_ya_handling = R"doc(Strategy for handling YA (greyscale + alpha) bitmaps.)doc";

static const char *mkd_doc_sgl_TextureLoader_TextureLoader =
R"doc(Create a texture loader.

Args:
    device: Device receiving the textures.
    memory_budget: Positive, best-effort temporary CPU memory budget
                   in bytes per bulk call. Defaults to 32 GiB.
                   Estimates include decoding, conversion and upload
                   storage. A single image exceeding the budget is
                   loaded alone. Caller-owned bitmaps and final GPU
                   textures are excluded.

)doc";

static const char *mkd_doc_sgl_TextureLoader_class_name = R"doc()doc";

static const char *mkd_doc_sgl_TextureLoader_load_texture =
R"doc(Load a texture from a bitmap.

Args:
    bitmap: Bitmap to load.
    options: Texture loading options.

Returns:
    New texture object.

)doc";

static const char *mkd_doc_sgl_TextureLoader_load_texture_2 =
R"doc(Load a texture from an image stream.

The stream must be readable and seekable. All image formats supported
by the file-path overload, including DDS, are supported.

Args:
    stream: Image data stream.
    options: Texture loading options.

Returns:
    New texture object.

)doc";

static const char *mkd_doc_sgl_TextureLoader_load_texture_3 =
R"doc(Load a texture from an image file.

Args:
    path: Image file path.
    options: Texture loading options.

Returns:
    New texture object.

)doc";

static const char *mkd_doc_sgl_TextureLoader_load_texture_array =
R"doc(Load a texture array from a list of bitmaps.

All bitmaps need to have the same format and dimensions.

Args:
    bitmaps: Bitmaps to load.
    options: Texture loading options.

Returns:
    New texture array object.

)doc";

static const char *mkd_doc_sgl_TextureLoader_load_texture_array_2 =
R"doc(Load a texture array from a list of image files.

All images need to have the same format and dimensions.

Args:
    paths: Image file paths.
    options: Texture loading options.

Returns:
    New texture array object.

)doc";

static const char *mkd_doc_sgl_TextureLoader_load_textures =
R"doc(Load textures from a list of bitmaps.

Args:
    bitmaps: Bitmaps to load.
    options: Texture loading options.

Returns:
    List of new of texture objects.

)doc";

static const char *mkd_doc_sgl_TextureLoader_load_textures_2 =
R"doc(Load textures from a list of bitmaps.

Args:
    bitmaps: Bitmaps to load.
    options: Texture loading options.

Returns:
    List of new of texture objects.

)doc";

static const char *mkd_doc_sgl_TextureLoader_load_textures_3 =
R"doc(Load textures from a list of image files.

Args:
    paths: Image file paths.
    options: Texture loading options.

Returns:
    List of new texture objects.

)doc";

static const char *mkd_doc_sgl_TextureLoader_load_textures_4 =
R"doc(Load textures from a list of image files.

Args:
    paths: Image file paths.
    options: Texture loading options.

Returns:
    List of new texture objects.

)doc";

static const char *mkd_doc_sgl_TextureLoader_load_textures_5 =
R"doc(Decode encoded images on worker threads and upload their textures on
the calling thread. The input bytes and names are borrowed for the
duration of the call; results retain input order.

)doc";

static const char *mkd_doc_sgl_TextureLoader_load_textures_6 = R"doc(As above, with one set of texture options per encoded image.)doc";

static const char *mkd_doc_sgl_TextureLoader_m_blitter = R"doc()doc";

static const char *mkd_doc_sgl_TextureLoader_m_device = R"doc()doc";

static const char *mkd_doc_sgl_TextureLoader_m_memory_budget = R"doc()doc";

static const char *mkd_doc_sgl_TextureReductionOp = R"doc()doc";

static const char *mkd_doc_sgl_TextureReductionOp_average = R"doc()doc";

static const char *mkd_doc_sgl_TextureReductionOp_comparison = R"doc()doc";

static const char *mkd_doc_sgl_TextureReductionOp_info = R"doc()doc";

static const char *mkd_doc_sgl_TextureReductionOp_maximum = R"doc()doc";

static const char *mkd_doc_sgl_TextureReductionOp_minimum = R"doc()doc";

static const char *mkd_doc_sgl_TextureType = R"doc()doc";

static const char *mkd_doc_sgl_TextureType_info = R"doc()doc";

static const char *mkd_doc_sgl_TextureType_texture_1d = R"doc()doc";

static const char *mkd_doc_sgl_TextureType_texture_1d_array = R"doc()doc";

static const char *mkd_doc_sgl_TextureType_texture_2d = R"doc()doc";

static const char *mkd_doc_sgl_TextureType_texture_2d_array = R"doc()doc";

static const char *mkd_doc_sgl_TextureType_texture_2d_ms = R"doc()doc";

static const char *mkd_doc_sgl_TextureType_texture_2d_ms_array = R"doc()doc";

static const char *mkd_doc_sgl_TextureType_texture_3d = R"doc()doc";

static const char *mkd_doc_sgl_TextureType_texture_cube = R"doc()doc";

static const char *mkd_doc_sgl_TextureType_texture_cube_array = R"doc()doc";

static const char *mkd_doc_sgl_TextureUsage = R"doc()doc";

static const char *mkd_doc_sgl_TextureUsage_copy_destination = R"doc()doc";

static const char *mkd_doc_sgl_TextureUsage_copy_source = R"doc()doc";

static const char *mkd_doc_sgl_TextureUsage_depth_stencil = R"doc()doc";

static const char *mkd_doc_sgl_TextureUsage_info = R"doc()doc";

static const char *mkd_doc_sgl_TextureUsage_none = R"doc()doc";

static const char *mkd_doc_sgl_TextureUsage_present = R"doc()doc";

static const char *mkd_doc_sgl_TextureUsage_render_target = R"doc()doc";

static const char *mkd_doc_sgl_TextureUsage_resolve_destination = R"doc()doc";

static const char *mkd_doc_sgl_TextureUsage_resolve_source = R"doc()doc";

static const char *mkd_doc_sgl_TextureUsage_shader_resource = R"doc()doc";

static const char *mkd_doc_sgl_TextureUsage_shared = R"doc()doc";

static const char *mkd_doc_sgl_TextureUsage_typeless = R"doc()doc";

static const char *mkd_doc_sgl_TextureUsage_unordered_access = R"doc()doc";

static const char *mkd_doc_sgl_TextureView = R"doc()doc";

static const char *mkd_doc_sgl_TextureViewDesc = R"doc()doc";

static const char *mkd_doc_sgl_TextureViewDesc_aspect = R"doc()doc";

static const char *mkd_doc_sgl_TextureViewDesc_format = R"doc()doc";

static const char *mkd_doc_sgl_TextureViewDesc_label = R"doc()doc";

static const char *mkd_doc_sgl_TextureViewDesc_sampler =
R"doc(Sampler to use for the texture view. This specifies the sampler for
combined texture/sampler descriptor handles when getting
TextureView::descriptor_handle_combined. On CUDA, texture objects are
always combined texture/sampler objects, so this sampler is used for
all texture access. If not specified, the default sampler from the
texture will be used.)doc";

static const char *mkd_doc_sgl_TextureViewDesc_subresource_range = R"doc()doc";

static const char *mkd_doc_sgl_TextureView_TextureView = R"doc()doc";

static const char *mkd_doc_sgl_TextureView_aspect = R"doc()doc";

static const char *mkd_doc_sgl_TextureView_class_name = R"doc()doc";

static const char *mkd_doc_sgl_TextureView_desc = R"doc()doc";

static const char *mkd_doc_sgl_TextureView_descriptor_handle_combined = R"doc(Get bindless combined texture/sampler descriptor handle.)doc";

static const char *mkd_doc_sgl_TextureView_descriptor_handle_ro = R"doc(Get bindless texture descriptor handle for read access.)doc";

static const char *mkd_doc_sgl_TextureView_descriptor_handle_rw = R"doc(Get bindless texture descriptor handle for read-write access.)doc";

static const char *mkd_doc_sgl_TextureView_format = R"doc()doc";

static const char *mkd_doc_sgl_TextureView_label = R"doc()doc";

static const char *mkd_doc_sgl_TextureView_m_desc = R"doc()doc";

static const char *mkd_doc_sgl_TextureView_m_rhi_texture_view = R"doc()doc";

static const char *mkd_doc_sgl_TextureView_m_texture = R"doc()doc";

static const char *mkd_doc_sgl_TextureView_native_handle = R"doc(Get the native texture view handle.)doc";

static const char *mkd_doc_sgl_TextureView_release_rhi_resources = R"doc()doc";

static const char *mkd_doc_sgl_TextureView_rhi_texture_view = R"doc()doc";

static const char *mkd_doc_sgl_TextureView_subresource_range = R"doc()doc";

static const char *mkd_doc_sgl_TextureView_texture = R"doc()doc";

static const char *mkd_doc_sgl_TextureView_to_string = R"doc()doc";

static const char *mkd_doc_sgl_TextureView_write_to_cursor = R"doc(Bind a nullable texture view value to a shader cursor.)doc";

static const char *mkd_doc_sgl_Texture_Texture = R"doc()doc";

static const char *mkd_doc_sgl_Texture_Texture_2 = R"doc()doc";

static const char *mkd_doc_sgl_Texture_array_length = R"doc()doc";

static const char *mkd_doc_sgl_Texture_class_name = R"doc()doc";

static const char *mkd_doc_sgl_Texture_create_view = R"doc()doc";

static const char *mkd_doc_sgl_Texture_depth = R"doc()doc";

static const char *mkd_doc_sgl_Texture_desc = R"doc()doc";

static const char *mkd_doc_sgl_Texture_descriptor_handle_combined = R"doc(Get bindless combined texture/sampler descriptor handle.)doc";

static const char *mkd_doc_sgl_Texture_descriptor_handle_ro = R"doc(Get bindless texture descriptor handle for read access.)doc";

static const char *mkd_doc_sgl_Texture_descriptor_handle_rw = R"doc(Get bindless texture descriptor handle for read-write access.)doc";

static const char *mkd_doc_sgl_Texture_format = R"doc()doc";

static const char *mkd_doc_sgl_Texture_get_mip_depth = R"doc()doc";

static const char *mkd_doc_sgl_Texture_get_mip_height = R"doc()doc";

static const char *mkd_doc_sgl_Texture_get_mip_size = R"doc()doc";

static const char *mkd_doc_sgl_Texture_get_mip_width = R"doc()doc";

static const char *mkd_doc_sgl_Texture_get_subresource_data =
R"doc(Get subresource data to host memory.

Args:
    layer: Layer index.
    mip: Mip level.

Returns:
    Subresource data.

Note:
    This will wait until the data is copied back to host memory.

)doc";

static const char *mkd_doc_sgl_Texture_get_subresource_layout =
R"doc(Get layout of a texture subresource. By default, the row alignment
used is that required by the target for direct buffer upload/download.
Pass in 1 for a completely packed layout.

)doc";

static const char *mkd_doc_sgl_Texture_height = R"doc()doc";

static const char *mkd_doc_sgl_Texture_layer_count = R"doc()doc";

static const char *mkd_doc_sgl_Texture_m_desc = R"doc()doc";

static const char *mkd_doc_sgl_Texture_m_rhi_texture = R"doc()doc";

static const char *mkd_doc_sgl_Texture_memory_usage = R"doc()doc";

static const char *mkd_doc_sgl_Texture_mip_count = R"doc()doc";

static const char *mkd_doc_sgl_Texture_release_rhi_resources = R"doc()doc";

static const char *mkd_doc_sgl_Texture_rhi_resource = R"doc()doc";

static const char *mkd_doc_sgl_Texture_rhi_texture = R"doc()doc";

static const char *mkd_doc_sgl_Texture_set_subresource_data =
R"doc(Set subresource data from host memory.

Args:
    layer: Layer index.
    mip: Mip level.
    subresource_data: Subresource data.

)doc";

static const char *mkd_doc_sgl_Texture_shared_handle =
R"doc(Get the shared resource handle.

Note:
    Texture must be created with the ``TextureUsage::shared`` usage
    flag.

)doc";

static const char *mkd_doc_sgl_Texture_subresource_count = R"doc()doc";

static const char *mkd_doc_sgl_Texture_to_bitmap = R"doc()doc";

static const char *mkd_doc_sgl_Texture_to_string = R"doc()doc";

static const char *mkd_doc_sgl_Texture_type = R"doc()doc";

static const char *mkd_doc_sgl_Texture_width = R"doc()doc";

static const char *mkd_doc_sgl_Texture_write_slangpy_signature = R"doc(Write the SlangPy cache signature used by functional dispatch.)doc";

static const char *mkd_doc_sgl_Texture_write_to_cursor = R"doc(Bind a nullable texture value to a shader cursor.)doc";

static const char *mkd_doc_sgl_Timer = R"doc(High resolution CPU timer.)doc";

static const char *mkd_doc_sgl_Timer_Timer = R"doc()doc";

static const char *mkd_doc_sgl_Timer_delta_ms = R"doc(Compute elapsed milliseconds between two time points.)doc";

static const char *mkd_doc_sgl_Timer_delta_ns = R"doc(Compute elapsed nanoseconds between two time points.)doc";

static const char *mkd_doc_sgl_Timer_delta_s = R"doc(Compute elapsed seconds between two time points.)doc";

static const char *mkd_doc_sgl_Timer_delta_us = R"doc(Compute elapsed microseconds between two time points.)doc";

static const char *mkd_doc_sgl_Timer_elapsed_ms = R"doc(Elapsed milliseconds since last reset.)doc";

static const char *mkd_doc_sgl_Timer_elapsed_ns = R"doc(Elapsed nanoseconds since last reset.)doc";

static const char *mkd_doc_sgl_Timer_elapsed_s = R"doc(Elapsed seconds since last reset.)doc";

static const char *mkd_doc_sgl_Timer_elapsed_us = R"doc(Elapsed microseconds since last reset.)doc";

static const char *mkd_doc_sgl_Timer_m_start = R"doc()doc";

static const char *mkd_doc_sgl_Timer_now = R"doc(Current time point in nanoseconds since epoch.)doc";

static const char *mkd_doc_sgl_Timer_reset = R"doc(Reset the timer.)doc";

static const char *mkd_doc_sgl_TimestampCalibration = R"doc()doc";

static const char *mkd_doc_sgl_TimestampCalibration_cpu_domain = R"doc(The domain of the CPU timestamp.)doc";

static const char *mkd_doc_sgl_TimestampCalibration_cpu_frequency = R"doc(The frequency of the CPU timestamp in ticks per second.)doc";

static const char *mkd_doc_sgl_TimestampCalibration_cpu_timestamp = R"doc(The current CPU timestamp.)doc";

static const char *mkd_doc_sgl_TimestampCalibration_gpu_frequency = R"doc(The frequency of the GPU timestamp in ticks per second.)doc";

static const char *mkd_doc_sgl_TimestampCalibration_gpu_timestamp = R"doc(The current GPU timestamp.)doc";

static const char *mkd_doc_sgl_TimestampCalibration_max_deviation_ns =
R"doc(The maximum deviation between the CPU and GPU timestamps in
nanoseconds.)doc";

static const char *mkd_doc_sgl_TypeConformance =
R"doc(Type conformance entry.

Type conformances are used to narrow the set of types supported by a
slang interface.

They can be specified on an entry point to omit generating code for
types that do not conform.)doc";

static const char *mkd_doc_sgl_TypeConformance_TypeConformance = R"doc()doc";

static const char *mkd_doc_sgl_TypeConformance_TypeConformance_2 = R"doc()doc";

static const char *mkd_doc_sgl_TypeConformance_id = R"doc(Unique id per type for an interface (optional).)doc";

static const char *mkd_doc_sgl_TypeConformance_interface_name = R"doc(Name of the interface.)doc";

static const char *mkd_doc_sgl_TypeConformance_operator_le = R"doc()doc";

static const char *mkd_doc_sgl_TypeConformance_to_string = R"doc()doc";

static const char *mkd_doc_sgl_TypeConformance_type_name = R"doc(Name of the concrete type.)doc";

static const char *mkd_doc_sgl_TypeLayoutReflection = R"doc()doc";

static const char *mkd_doc_sgl_TypeLayoutReflectionFieldList = R"doc(TypeLayoutReflection lazy field list evaluation.)doc";

static const char *mkd_doc_sgl_TypeLayoutReflectionFieldList_TypeLayoutReflectionFieldList = R"doc()doc";

static const char *mkd_doc_sgl_TypeLayoutReflectionFieldList_evaluate = R"doc(Get a specific child.)doc";

static const char *mkd_doc_sgl_TypeLayoutReflectionFieldList_size = R"doc(Number of entries in list.)doc";

static const char *mkd_doc_sgl_TypeLayoutReflection_alignment = R"doc()doc";

static const char *mkd_doc_sgl_TypeLayoutReflection_class_name = R"doc()doc";

static const char *mkd_doc_sgl_TypeLayoutReflection_container_var_layout = R"doc()doc";

static const char *mkd_doc_sgl_TypeLayoutReflection_element_count = R"doc()doc";

static const char *mkd_doc_sgl_TypeLayoutReflection_element_stride = R"doc()doc";

static const char *mkd_doc_sgl_TypeLayoutReflection_element_type_layout = R"doc()doc";

static const char *mkd_doc_sgl_TypeLayoutReflection_element_var_layout = R"doc()doc";

static const char *mkd_doc_sgl_TypeLayoutReflection_field_count = R"doc()doc";

static const char *mkd_doc_sgl_TypeLayoutReflection_fields = R"doc()doc";

static const char *mkd_doc_sgl_TypeLayoutReflection_find_field_by_name = R"doc()doc";

static const char *mkd_doc_sgl_TypeLayoutReflection_find_field_index_by_name = R"doc()doc";

static const char *mkd_doc_sgl_TypeLayoutReflection_from_slang = R"doc()doc";

static const char *mkd_doc_sgl_TypeLayoutReflection_get_field_binding_range_offset = R"doc()doc";

static const char *mkd_doc_sgl_TypeLayoutReflection_get_field_by_index = R"doc()doc";

static const char *mkd_doc_sgl_TypeLayoutReflection_get_slang_type_layout = R"doc()doc";

static const char *mkd_doc_sgl_TypeLayoutReflection_is_array = R"doc()doc";

static const char *mkd_doc_sgl_TypeLayoutReflection_kind = R"doc()doc";

static const char *mkd_doc_sgl_TypeLayoutReflection_name = R"doc()doc";

static const char *mkd_doc_sgl_TypeLayoutReflection_parameter_category = R"doc()doc";

static const char *mkd_doc_sgl_TypeLayoutReflection_size = R"doc()doc";

static const char *mkd_doc_sgl_TypeLayoutReflection_stride = R"doc()doc";

static const char *mkd_doc_sgl_TypeLayoutReflection_to_string = R"doc()doc";

static const char *mkd_doc_sgl_TypeLayoutReflection_type = R"doc()doc";

static const char *mkd_doc_sgl_TypeLayoutReflection_unwrap_array = R"doc()doc";

static const char *mkd_doc_sgl_TypeReflection = R"doc()doc";

static const char *mkd_doc_sgl_TypeReflectionFieldList = R"doc(TypeReflection lazy field list evaluation.)doc";

static const char *mkd_doc_sgl_TypeReflectionFieldList_TypeReflectionFieldList = R"doc()doc";

static const char *mkd_doc_sgl_TypeReflectionFieldList_evaluate = R"doc(Get a specific child.)doc";

static const char *mkd_doc_sgl_TypeReflectionFieldList_size = R"doc(Number of entries in list.)doc";

static const char *mkd_doc_sgl_TypeReflection_Kind = R"doc()doc";

static const char *mkd_doc_sgl_TypeReflection_Kind_array = R"doc()doc";

static const char *mkd_doc_sgl_TypeReflection_Kind_constant_buffer = R"doc()doc";

static const char *mkd_doc_sgl_TypeReflection_Kind_feedback = R"doc()doc";

static const char *mkd_doc_sgl_TypeReflection_Kind_generic_type_parameter = R"doc()doc";

static const char *mkd_doc_sgl_TypeReflection_Kind_info = R"doc()doc";

static const char *mkd_doc_sgl_TypeReflection_Kind_interface = R"doc()doc";

static const char *mkd_doc_sgl_TypeReflection_Kind_matrix = R"doc()doc";

static const char *mkd_doc_sgl_TypeReflection_Kind_none = R"doc()doc";

static const char *mkd_doc_sgl_TypeReflection_Kind_output_stream = R"doc()doc";

static const char *mkd_doc_sgl_TypeReflection_Kind_parameter_block = R"doc()doc";

static const char *mkd_doc_sgl_TypeReflection_Kind_pointer = R"doc()doc";

static const char *mkd_doc_sgl_TypeReflection_Kind_resource = R"doc()doc";

static const char *mkd_doc_sgl_TypeReflection_Kind_sampler_state = R"doc()doc";

static const char *mkd_doc_sgl_TypeReflection_Kind_scalar = R"doc()doc";

static const char *mkd_doc_sgl_TypeReflection_Kind_shader_storage_buffer = R"doc()doc";

static const char *mkd_doc_sgl_TypeReflection_Kind_specialized = R"doc()doc";

static const char *mkd_doc_sgl_TypeReflection_Kind_struct = R"doc()doc";

static const char *mkd_doc_sgl_TypeReflection_Kind_texture_buffer = R"doc()doc";

static const char *mkd_doc_sgl_TypeReflection_Kind_vector = R"doc()doc";

static const char *mkd_doc_sgl_TypeReflection_ParameterCategory = R"doc()doc";

static const char *mkd_doc_sgl_TypeReflection_ParameterCategory_callable_payload = R"doc()doc";

static const char *mkd_doc_sgl_TypeReflection_ParameterCategory_constant_buffer = R"doc()doc";

static const char *mkd_doc_sgl_TypeReflection_ParameterCategory_descriptor_table_slot = R"doc()doc";

static const char *mkd_doc_sgl_TypeReflection_ParameterCategory_existential_object_param = R"doc()doc";

static const char *mkd_doc_sgl_TypeReflection_ParameterCategory_existential_type_param = R"doc()doc";

static const char *mkd_doc_sgl_TypeReflection_ParameterCategory_generic = R"doc()doc";

static const char *mkd_doc_sgl_TypeReflection_ParameterCategory_hit_attributes = R"doc()doc";

static const char *mkd_doc_sgl_TypeReflection_ParameterCategory_info = R"doc()doc";

static const char *mkd_doc_sgl_TypeReflection_ParameterCategory_mixed = R"doc()doc";

static const char *mkd_doc_sgl_TypeReflection_ParameterCategory_none = R"doc()doc";

static const char *mkd_doc_sgl_TypeReflection_ParameterCategory_push_constant_buffer = R"doc()doc";

static const char *mkd_doc_sgl_TypeReflection_ParameterCategory_ray_payload = R"doc()doc";

static const char *mkd_doc_sgl_TypeReflection_ParameterCategory_register_space = R"doc()doc";

static const char *mkd_doc_sgl_TypeReflection_ParameterCategory_sampler_state = R"doc()doc";

static const char *mkd_doc_sgl_TypeReflection_ParameterCategory_shader_record = R"doc()doc";

static const char *mkd_doc_sgl_TypeReflection_ParameterCategory_shader_resource = R"doc()doc";

static const char *mkd_doc_sgl_TypeReflection_ParameterCategory_specialization_constant = R"doc()doc";

static const char *mkd_doc_sgl_TypeReflection_ParameterCategory_uniform = R"doc()doc";

static const char *mkd_doc_sgl_TypeReflection_ParameterCategory_unordered_access = R"doc()doc";

static const char *mkd_doc_sgl_TypeReflection_ParameterCategory_varying_input = R"doc()doc";

static const char *mkd_doc_sgl_TypeReflection_ParameterCategory_varying_output = R"doc()doc";

static const char *mkd_doc_sgl_TypeReflection_ResourceAccess = R"doc()doc";

static const char *mkd_doc_sgl_TypeReflection_ResourceAccess_access_append = R"doc()doc";

static const char *mkd_doc_sgl_TypeReflection_ResourceAccess_access_consume = R"doc()doc";

static const char *mkd_doc_sgl_TypeReflection_ResourceAccess_access_write = R"doc()doc";

static const char *mkd_doc_sgl_TypeReflection_ResourceAccess_info = R"doc()doc";

static const char *mkd_doc_sgl_TypeReflection_ResourceAccess_none = R"doc()doc";

static const char *mkd_doc_sgl_TypeReflection_ResourceAccess_raster_ordered = R"doc()doc";

static const char *mkd_doc_sgl_TypeReflection_ResourceAccess_read = R"doc()doc";

static const char *mkd_doc_sgl_TypeReflection_ResourceAccess_read_write = R"doc()doc";

static const char *mkd_doc_sgl_TypeReflection_ResourceShape = R"doc()doc";

static const char *mkd_doc_sgl_TypeReflection_ResourceShape_acceleration_structure = R"doc()doc";

static const char *mkd_doc_sgl_TypeReflection_ResourceShape_base_shape_mask = R"doc()doc";

static const char *mkd_doc_sgl_TypeReflection_ResourceShape_byte_address_buffer = R"doc()doc";

static const char *mkd_doc_sgl_TypeReflection_ResourceShape_ext_shape_mask = R"doc()doc";

static const char *mkd_doc_sgl_TypeReflection_ResourceShape_info = R"doc()doc";

static const char *mkd_doc_sgl_TypeReflection_ResourceShape_none = R"doc()doc";

static const char *mkd_doc_sgl_TypeReflection_ResourceShape_structured_buffer = R"doc()doc";

static const char *mkd_doc_sgl_TypeReflection_ResourceShape_texture_1d = R"doc()doc";

static const char *mkd_doc_sgl_TypeReflection_ResourceShape_texture_1d_array = R"doc()doc";

static const char *mkd_doc_sgl_TypeReflection_ResourceShape_texture_2d = R"doc()doc";

static const char *mkd_doc_sgl_TypeReflection_ResourceShape_texture_2d_array = R"doc()doc";

static const char *mkd_doc_sgl_TypeReflection_ResourceShape_texture_2d_multisample = R"doc()doc";

static const char *mkd_doc_sgl_TypeReflection_ResourceShape_texture_2d_multisample_array = R"doc()doc";

static const char *mkd_doc_sgl_TypeReflection_ResourceShape_texture_3d = R"doc()doc";

static const char *mkd_doc_sgl_TypeReflection_ResourceShape_texture_array_flag = R"doc()doc";

static const char *mkd_doc_sgl_TypeReflection_ResourceShape_texture_buffer = R"doc()doc";

static const char *mkd_doc_sgl_TypeReflection_ResourceShape_texture_cube = R"doc()doc";

static const char *mkd_doc_sgl_TypeReflection_ResourceShape_texture_cube_array = R"doc()doc";

static const char *mkd_doc_sgl_TypeReflection_ResourceShape_texture_feedback_flag = R"doc()doc";

static const char *mkd_doc_sgl_TypeReflection_ResourceShape_texture_multisample_flag = R"doc()doc";

static const char *mkd_doc_sgl_TypeReflection_ResourceShape_unknown = R"doc()doc";

static const char *mkd_doc_sgl_TypeReflection_ScalarType = R"doc()doc";

static const char *mkd_doc_sgl_TypeReflection_ScalarType_COUNT = R"doc()doc";

static const char *mkd_doc_sgl_TypeReflection_ScalarType_bool = R"doc()doc";

static const char *mkd_doc_sgl_TypeReflection_ScalarType_float16 = R"doc()doc";

static const char *mkd_doc_sgl_TypeReflection_ScalarType_float32 = R"doc()doc";

static const char *mkd_doc_sgl_TypeReflection_ScalarType_float64 = R"doc()doc";

static const char *mkd_doc_sgl_TypeReflection_ScalarType_info = R"doc()doc";

static const char *mkd_doc_sgl_TypeReflection_ScalarType_int16 = R"doc()doc";

static const char *mkd_doc_sgl_TypeReflection_ScalarType_int32 = R"doc()doc";

static const char *mkd_doc_sgl_TypeReflection_ScalarType_int64 = R"doc()doc";

static const char *mkd_doc_sgl_TypeReflection_ScalarType_int8 = R"doc()doc";

static const char *mkd_doc_sgl_TypeReflection_ScalarType_intptr = R"doc()doc";

static const char *mkd_doc_sgl_TypeReflection_ScalarType_none = R"doc()doc";

static const char *mkd_doc_sgl_TypeReflection_ScalarType_uint16 = R"doc()doc";

static const char *mkd_doc_sgl_TypeReflection_ScalarType_uint32 = R"doc()doc";

static const char *mkd_doc_sgl_TypeReflection_ScalarType_uint64 = R"doc()doc";

static const char *mkd_doc_sgl_TypeReflection_ScalarType_uint8 = R"doc()doc";

static const char *mkd_doc_sgl_TypeReflection_ScalarType_uintptr = R"doc()doc";

static const char *mkd_doc_sgl_TypeReflection_ScalarType_void = R"doc()doc";

static const char *mkd_doc_sgl_TypeReflection_class_name = R"doc()doc";

static const char *mkd_doc_sgl_TypeReflection_col_count = R"doc()doc";

static const char *mkd_doc_sgl_TypeReflection_element_count = R"doc()doc";

static const char *mkd_doc_sgl_TypeReflection_element_type = R"doc()doc";

static const char *mkd_doc_sgl_TypeReflection_field_count = R"doc()doc";

static const char *mkd_doc_sgl_TypeReflection_fields = R"doc()doc";

static const char *mkd_doc_sgl_TypeReflection_find_user_attribute_by_name = R"doc()doc";

static const char *mkd_doc_sgl_TypeReflection_full_name = R"doc()doc";

static const char *mkd_doc_sgl_TypeReflection_get_field_by_index = R"doc()doc";

static const char *mkd_doc_sgl_TypeReflection_get_user_attribute_by_index = R"doc()doc";

static const char *mkd_doc_sgl_TypeReflection_get_user_attribute_count = R"doc()doc";

static const char *mkd_doc_sgl_TypeReflection_is_array = R"doc()doc";

static const char *mkd_doc_sgl_TypeReflection_is_struct = R"doc()doc";

static const char *mkd_doc_sgl_TypeReflection_kind = R"doc()doc";

static const char *mkd_doc_sgl_TypeReflection_name = R"doc()doc";

static const char *mkd_doc_sgl_TypeReflection_resource_access = R"doc()doc";

static const char *mkd_doc_sgl_TypeReflection_resource_result_type = R"doc()doc";

static const char *mkd_doc_sgl_TypeReflection_resource_shape = R"doc()doc";

static const char *mkd_doc_sgl_TypeReflection_row_count = R"doc()doc";

static const char *mkd_doc_sgl_TypeReflection_scalar_type = R"doc()doc";

static const char *mkd_doc_sgl_TypeReflection_to_string = R"doc()doc";

static const char *mkd_doc_sgl_TypeReflection_total_element_count = R"doc()doc";

static const char *mkd_doc_sgl_TypeReflection_unwrap_array = R"doc()doc";

static const char *mkd_doc_sgl_UnownedSlangBlob =
R"doc(Implementation of slang's ISlangBlob interface to access an unowned
blob of data.)doc";

static const char *mkd_doc_sgl_UnownedSlangBlob_UnownedSlangBlob = R"doc()doc";

static const char *mkd_doc_sgl_UnownedSlangBlob_addRef = R"doc()doc";

static const char *mkd_doc_sgl_UnownedSlangBlob_getBufferPointer = R"doc()doc";

static const char *mkd_doc_sgl_UnownedSlangBlob_getBufferSize = R"doc()doc";

static const char *mkd_doc_sgl_UnownedSlangBlob_m_data = R"doc()doc";

static const char *mkd_doc_sgl_UnownedSlangBlob_m_size = R"doc()doc";

static const char *mkd_doc_sgl_UnownedSlangBlob_queryInterface = R"doc()doc";

static const char *mkd_doc_sgl_UnownedSlangBlob_release = R"doc()doc";

static const char *mkd_doc_sgl_VariableLayoutReflection = R"doc()doc";

static const char *mkd_doc_sgl_VariableLayoutReflection_name = R"doc()doc";

static const char *mkd_doc_sgl_VariableLayoutReflection_offset = R"doc()doc";

static const char *mkd_doc_sgl_VariableLayoutReflection_to_string = R"doc()doc";

static const char *mkd_doc_sgl_VariableLayoutReflection_type_layout = R"doc()doc";

static const char *mkd_doc_sgl_VariableLayoutReflection_variable = R"doc()doc";

static const char *mkd_doc_sgl_VariableReflection = R"doc()doc";

static const char *mkd_doc_sgl_VariableReflection_class_name = R"doc()doc";

static const char *mkd_doc_sgl_VariableReflection_from_slang = R"doc()doc";

static const char *mkd_doc_sgl_VariableReflection_has_modifier = R"doc(Check if variable has a given modifier (e.g. 'inout').)doc";

static const char *mkd_doc_sgl_VariableReflection_name = R"doc(Variable name.)doc";

static const char *mkd_doc_sgl_VariableReflection_type = R"doc(Variable type reflection.)doc";

static const char *mkd_doc_sgl_VertexStreamDesc = R"doc()doc";

static const char *mkd_doc_sgl_VertexStreamDesc_instance_data_step_rate = R"doc(How many instances to draw per chunk of data.)doc";

static const char *mkd_doc_sgl_VertexStreamDesc_slot_class = R"doc(Whether the stream contains per-vertex or per-instance data.)doc";

static const char *mkd_doc_sgl_VertexStreamDesc_stride = R"doc(The stride in bytes for this vertex stream.)doc";

static const char *mkd_doc_sgl_Viewport = R"doc()doc";

static const char *mkd_doc_sgl_Viewport_from_size = R"doc()doc";

static const char *mkd_doc_sgl_Viewport_height = R"doc()doc";

static const char *mkd_doc_sgl_Viewport_max_depth = R"doc()doc";

static const char *mkd_doc_sgl_Viewport_min_depth = R"doc()doc";

static const char *mkd_doc_sgl_Viewport_to_string = R"doc()doc";

static const char *mkd_doc_sgl_Viewport_width = R"doc()doc";

static const char *mkd_doc_sgl_Viewport_x = R"doc()doc";

static const char *mkd_doc_sgl_Viewport_y = R"doc()doc";

static const char *mkd_doc_sgl_Window =
R"doc(Window class.

Platform independent class for managing a window and handle input
events. Window operations and monitor queries must run on the main
thread.)doc";

static const char *mkd_doc_sgl_WindowDesc = R"doc(Window description.)doc";

static const char *mkd_doc_sgl_WindowDesc_height = R"doc(Height of the client area in screen coordinates.)doc";

static const char *mkd_doc_sgl_WindowDesc_mode = R"doc(Initial window mode. Minimized windows are shown, then minimized.)doc";

static const char *mkd_doc_sgl_WindowDesc_placement =
R"doc(Optional saved placement. Overrides width, height, position, and mode
with its normal geometry and normal/maximized state. Cannot be
combined with WindowMode::fullscreen. Title, resizable, and visible
remain independent.)doc";

static const char *mkd_doc_sgl_WindowDesc_position =
R"doc(Initial client-area position in screen coordinates; omitted lets the
OS choose. Some window systems (such as Wayland) do not support
explicit positioning.)doc";

static const char *mkd_doc_sgl_WindowDesc_resizable = R"doc(Whether the window is resizable.)doc";

static const char *mkd_doc_sgl_WindowDesc_title = R"doc(Title of the window.)doc";

static const char *mkd_doc_sgl_WindowDesc_visible =
R"doc(Whether to show the window after positioning it, then apply its
initial mode. False creates a hidden window without applying initial
minimization/maximization. show() does not apply the initial mode
later.)doc";

static const char *mkd_doc_sgl_WindowDesc_width = R"doc(Width of the client area in screen coordinates.)doc";

static const char *mkd_doc_sgl_WindowHandle =
R"doc(Native window handle. Create with one of the from_* functions; `type`
selects the active member of the union.)doc";

static const char *mkd_doc_sgl_WindowHandleType = R"doc(Native window handle type.)doc";

static const char *mkd_doc_sgl_WindowHandleType_hwnd = R"doc()doc";

static const char *mkd_doc_sgl_WindowHandleType_none = R"doc()doc";

static const char *mkd_doc_sgl_WindowHandleType_nswindow = R"doc()doc";

static const char *mkd_doc_sgl_WindowHandleType_wayland_surface = R"doc()doc";

static const char *mkd_doc_sgl_WindowHandleType_xlib_window = R"doc()doc";

static const char *mkd_doc_sgl_WindowHandle_from_hwnd = R"doc(Create a handle from a Win32 window.)doc";

static const char *mkd_doc_sgl_WindowHandle_from_nswindow = R"doc(Create a handle from a Cocoa window.)doc";

static const char *mkd_doc_sgl_WindowHandle_from_wayland_surface = R"doc(Create a handle from a Wayland display and surface.)doc";

static const char *mkd_doc_sgl_WindowHandle_from_xlib_window = R"doc(Create a handle from an Xlib display and window.)doc";

static const char *mkd_doc_sgl_WindowHandle_hwnd = R"doc()doc";

static const char *mkd_doc_sgl_WindowHandle_type = R"doc()doc";

static const char *mkd_doc_sgl_WindowMode = R"doc(Window modes.)doc";

static const char *mkd_doc_sgl_WindowMode_fullscreen = R"doc()doc";

static const char *mkd_doc_sgl_WindowMode_info = R"doc()doc";

static const char *mkd_doc_sgl_WindowMode_maximized = R"doc()doc";

static const char *mkd_doc_sgl_WindowMode_minimized = R"doc()doc";

static const char *mkd_doc_sgl_WindowMode_normal = R"doc()doc";

static const char *mkd_doc_sgl_WindowPlacement =
R"doc(Copied window placement for session restoration. Geometry describes
the client area in screen coordinates, not framebuffer pixels.
Minimized geometry is never returned. Fullscreen windows retain their
initial normal placement. Pass as WindowDesc::placement to recreate
the normal geometry and maximization state.)doc";

static const char *mkd_doc_sgl_WindowPlacement_maximized =
R"doc(Captured maximization state; for minimized windows, the last non-
minimized state.)doc";

static const char *mkd_doc_sgl_WindowPlacement_normal_position =
R"doc(Client-area origin in virtual-desktop screen coordinates. Negative
values are valid.)doc";

static const char *mkd_doc_sgl_WindowPlacement_normal_size =
R"doc(Client-area size before maximization or minimization, in screen
coordinates.)doc";

static const char *mkd_doc_sgl_Window_Window =
R"doc(Constructor.

Args:
    width: Width of the client area in screen coordinates.
    height: Height of the client area in screen coordinates.
    title: Title of the window.
    mode: Window mode.
    resizable: Whether the window is resizable.
    position: Optional initial client origin in screen coordinates.
    visible: Show after applying initial placement. False creates a
             hidden window. Hidden windows ignore initial
             minimization/maximization; show() does not apply it
             later.
    placement: Optional saved placement. Overrides width, height,
               position, and mode. Cannot be combined with fullscreen
               mode; title, resizable, and visible remain independent.

)doc";

static const char *mkd_doc_sgl_Window_class_name = R"doc()doc";

static const char *mkd_doc_sgl_Window_close = R"doc(Close the window.)doc";

static const char *mkd_doc_sgl_Window_content_scale =
R"doc(Per-window horizontal and vertical content scale, not a framebuffer-
size ratio.

)doc";

static const char *mkd_doc_sgl_Window_create = R"doc()doc";

static const char *mkd_doc_sgl_Window_cursor_mode = R"doc(The mouse cursor mode.)doc";

static const char *mkd_doc_sgl_Window_cursor_shape = R"doc(The mouse cursor shape.)doc";

static const char *mkd_doc_sgl_Window_destroy_all_windows =
R"doc(Destroy all native windows and cursors before GLFW shutdown. This MUST
NOT be called by the user!

)doc";

static const char *mkd_doc_sgl_Window_destroy_window = R"doc()doc";

static const char *mkd_doc_sgl_Window_frame_size =
R"doc(Decoration extents (left, top, right, bottom) in screen coordinates.
Values may be unavailable until the window manager decorates the
window.

)doc";

static const char *mkd_doc_sgl_Window_get_clipboard = R"doc(Get the clipboard content.)doc";

static const char *mkd_doc_sgl_Window_glfw_window = R"doc()doc";

static const char *mkd_doc_sgl_Window_handle_drop_files = R"doc()doc";

static const char *mkd_doc_sgl_Window_handle_gamepad_event = R"doc()doc";

static const char *mkd_doc_sgl_Window_handle_keyboard_event = R"doc()doc";

static const char *mkd_doc_sgl_Window_handle_mouse_event = R"doc()doc";

static const char *mkd_doc_sgl_Window_handle_window_refresh = R"doc()doc";

static const char *mkd_doc_sgl_Window_handle_window_size = R"doc()doc";

static const char *mkd_doc_sgl_Window_height = R"doc(The height of the client area in screen coordinates.)doc";

static const char *mkd_doc_sgl_Window_hide = R"doc(Hide a window without minimizing it.)doc";

static const char *mkd_doc_sgl_Window_is_fullscreen =
R"doc(Whether the window uses fullscreen mode, even while minimized or
hidden.

)doc";

static const char *mkd_doc_sgl_Window_is_maximized = R"doc(Whether the window is currently maximized.)doc";

static const char *mkd_doc_sgl_Window_is_minimized = R"doc(Whether the window is currently minimized (iconified).)doc";

static const char *mkd_doc_sgl_Window_is_visible =
R"doc(Whether the window is visible. A minimized window can still be
visible.

)doc";

static const char *mkd_doc_sgl_Window_m_cursor_cache = R"doc()doc";

static const char *mkd_doc_sgl_Window_m_cursor_mode = R"doc()doc";

static const char *mkd_doc_sgl_Window_m_cursor_shape = R"doc()doc";

static const char *mkd_doc_sgl_Window_m_fullscreen = R"doc()doc";

static const char *mkd_doc_sgl_Window_m_gamepad_id = R"doc()doc";

static const char *mkd_doc_sgl_Window_m_gamepad_prev_state = R"doc()doc";

static const char *mkd_doc_sgl_Window_m_height = R"doc()doc";

static const char *mkd_doc_sgl_Window_m_mods = R"doc()doc";

static const char *mkd_doc_sgl_Window_m_mouse_pos = R"doc()doc";

static const char *mkd_doc_sgl_Window_m_on_drop_files = R"doc()doc";

static const char *mkd_doc_sgl_Window_m_on_gamepad_event = R"doc()doc";

static const char *mkd_doc_sgl_Window_m_on_gamepad_state = R"doc()doc";

static const char *mkd_doc_sgl_Window_m_on_keyboard_event = R"doc()doc";

static const char *mkd_doc_sgl_Window_m_on_mouse_event = R"doc()doc";

static const char *mkd_doc_sgl_Window_m_on_refresh = R"doc()doc";

static const char *mkd_doc_sgl_Window_m_on_resize = R"doc()doc";

static const char *mkd_doc_sgl_Window_m_placement = R"doc()doc";

static const char *mkd_doc_sgl_Window_m_should_close = R"doc()doc";

static const char *mkd_doc_sgl_Window_m_title = R"doc()doc";

static const char *mkd_doc_sgl_Window_m_width = R"doc()doc";

static const char *mkd_doc_sgl_Window_m_window = R"doc()doc";

static const char *mkd_doc_sgl_Window_maximize =
R"doc(Maximize a window without replacing its normal placement. Does not
show hidden windows. Not supported for WindowMode::fullscreen windows.

)doc";

static const char *mkd_doc_sgl_Window_minimize =
R"doc(Minimize (iconify) a window, retaining its normal placement and
maximized state.

)doc";

static const char *mkd_doc_sgl_Window_on_drop_files = R"doc(Event handler to be called when files are dropped onto the window.)doc";

static const char *mkd_doc_sgl_Window_on_gamepad_event = R"doc(Event handler to be called when a gamepad event occurs.)doc";

static const char *mkd_doc_sgl_Window_on_gamepad_state = R"doc(Event handler to be called when the gamepad state changes.)doc";

static const char *mkd_doc_sgl_Window_on_keyboard_event = R"doc(Event handler to be called when a keyboard event occurs.)doc";

static const char *mkd_doc_sgl_Window_on_mouse_event = R"doc(Event handler to be called when a mouse event occurs.)doc";

static const char *mkd_doc_sgl_Window_on_refresh =
R"doc(Event handler to be called when the window contents need to be
refreshed.

)doc";

static const char *mkd_doc_sgl_Window_on_resize = R"doc(Event handler to be called when the window is resized.)doc";

static const char *mkd_doc_sgl_Window_placement =
R"doc(Normal client geometry and the last non-minimized maximization state.
Position is best effort where the window system restricts positioning.

)doc";

static const char *mkd_doc_sgl_Window_poll_gamepad_input = R"doc()doc";

static const char *mkd_doc_sgl_Window_position =
R"doc(Client-area origin in virtual-desktop screen coordinates. Negative
values are valid.

)doc";

static const char *mkd_doc_sgl_Window_process_events = R"doc(Process any pending events.)doc";

static const char *mkd_doc_sgl_Window_resize =
R"doc(Resize the window.

Args:
    width: The new client width in screen coordinates.
    height: The new client height in screen coordinates.

)doc";

static const char *mkd_doc_sgl_Window_restore =
R"doc(Ask the window system to restore a minimized or maximized window. A
minimized maximized window may return to maximized state first. Not
supported for WindowMode::fullscreen windows. Show hidden maximized
windows before restoring; restoring while hidden is platform
dependent.

)doc";

static const char *mkd_doc_sgl_Window_set_clipboard = R"doc(Set the clipboard content.)doc";

static const char *mkd_doc_sgl_Window_set_cursor_mode = R"doc()doc";

static const char *mkd_doc_sgl_Window_set_cursor_shape = R"doc()doc";

static const char *mkd_doc_sgl_Window_set_height = R"doc()doc";

static const char *mkd_doc_sgl_Window_set_icon = R"doc()doc";

static const char *mkd_doc_sgl_Window_set_on_drop_files = R"doc()doc";

static const char *mkd_doc_sgl_Window_set_on_gamepad_event = R"doc()doc";

static const char *mkd_doc_sgl_Window_set_on_gamepad_state = R"doc()doc";

static const char *mkd_doc_sgl_Window_set_on_keyboard_event = R"doc()doc";

static const char *mkd_doc_sgl_Window_set_on_mouse_event = R"doc()doc";

static const char *mkd_doc_sgl_Window_set_on_refresh = R"doc()doc";

static const char *mkd_doc_sgl_Window_set_on_resize = R"doc()doc";

static const char *mkd_doc_sgl_Window_set_position = R"doc()doc";

static const char *mkd_doc_sgl_Window_set_size = R"doc()doc";

static const char *mkd_doc_sgl_Window_set_title = R"doc()doc";

static const char *mkd_doc_sgl_Window_set_width = R"doc()doc";

static const char *mkd_doc_sgl_Window_should_close = R"doc(True if the window should be closed.)doc";

static const char *mkd_doc_sgl_Window_show = R"doc(Show a hidden window.)doc";

static const char *mkd_doc_sgl_Window_size = R"doc(Size of the client area in screen coordinates, not framebuffer pixels.)doc";

static const char *mkd_doc_sgl_Window_title = R"doc(The title of the window.)doc";

static const char *mkd_doc_sgl_Window_to_string = R"doc()doc";

static const char *mkd_doc_sgl_Window_update_normal_placement = R"doc()doc";

static const char *mkd_doc_sgl_Window_width = R"doc(The width of the client area in screen coordinates.)doc";

static const char *mkd_doc_sgl_Window_window_handle = R"doc(The native window handle.)doc";

static const char *mkd_doc_sgl_YAHandling =
R"doc(Strategy for handling YA (greyscale + alpha) bitmaps during texture
loading.)doc";

static const char *mkd_doc_sgl_YAHandling_expand_to_rgba = R"doc(Replicate luminance into RGB and preserve alpha (the default).)doc";

static const char *mkd_doc_sgl_YAHandling_info = R"doc()doc";

static const char *mkd_doc_sgl_YAHandling_preserve_as_rg = R"doc(Preserve luminance and alpha as red and green channels.)doc";

static const char *mkd_doc_sgl_YHandling = R"doc(Strategy for handling Y (greyscale) bitmaps during texture loading.)doc";

static const char *mkd_doc_sgl_YHandling_expand_to_rgba = R"doc(Replicate luminance into RGB and set alpha to one.)doc";

static const char *mkd_doc_sgl_YHandling_info = R"doc()doc";

static const char *mkd_doc_sgl_YHandling_preserve_as_r = R"doc(Preserve luminance as a single red channel (the default).)doc";

static const char *mkd_doc_sgl_align_to = R"doc(Align an integer value to the given alignment.)doc";

static const char *mkd_doc_sgl_bc_block_count = R"doc(Number of 4-pixel blocks needed for one image dimension.)doc";

static const char *mkd_doc_sgl_bc_compressed_image_from_dds =
R"doc(Extract a BCCompressedImage from a DDS file. The DDS file must contain
a BC-compressed 2D texture with array_size == 1 and depth == 1.

)doc";

static const char *mkd_doc_sgl_bc_compressed_image_to_dds = R"doc(Write a BCCompressedImage as a DDS file to a stream.)doc";

static const char *mkd_doc_sgl_bc_compressed_image_to_dds_2 = R"doc(Write a BCCompressedImage as a DDS file to a file path.)doc";

static const char *mkd_doc_sgl_bc_compressed_size =
R"doc(Total compressed size in bytes for one mip level (ceiling division for
non-multiple-of-4).

)doc";

static const char *mkd_doc_sgl_bc_format_bytes_per_block = R"doc(Bytes per 4x4 compressed block.)doc";

static const char *mkd_doc_sgl_bc_image_from_bitmap =
R"doc(Create a raw BCImage view from a Bitmap, without interpreting pixel
format or gamma. Use BCEncoder::encode(const Bitmap*, ...) to honor
bitmap metadata.

)doc";

static const char *mkd_doc_sgl_bc_mip_count = R"doc(Full mip chain level count: floor(log2(max(w,h))) + 1.)doc";

static const char *mkd_doc_sgl_breakable_ref =
R"doc(Breakable reference counting helper for avoding reference cycles.

This helper represents a strong reference (ref<T>) that can be broken.
This is accomplished by storing both a strong reference and a raw
pointer. When the strong reference is broken, we access the referenced
object through the raw pointer.

This helper can be used in scenarios where some object holds nested
objects that themselves hold a reference to the parent object. In such
cases, the nested objects should hold a breakable reference to the
parent object. When the nested objects are created, we can immediately
break the strong reference to the parent object. This allows the
parent object to be destroyed when all of the external references to
it are released.

This helper can be used in place of a *ref,* but it cannot be
reassigned.)doc";

static const char *mkd_doc_sgl_breakable_ref_break_strong_reference = R"doc()doc";

static const char *mkd_doc_sgl_breakable_ref_breakable_ref = R"doc()doc";

static const char *mkd_doc_sgl_breakable_ref_breakable_ref_2 = R"doc()doc";

static const char *mkd_doc_sgl_breakable_ref_breakable_ref_3 = R"doc()doc";

static const char *mkd_doc_sgl_breakable_ref_get = R"doc()doc";

static const char *mkd_doc_sgl_breakable_ref_m_strong_ref = R"doc()doc";

static const char *mkd_doc_sgl_breakable_ref_m_weak_ref = R"doc()doc";

static const char *mkd_doc_sgl_breakable_ref_operator_T0 = R"doc()doc";

static const char *mkd_doc_sgl_breakable_ref_operator_assign = R"doc()doc";

static const char *mkd_doc_sgl_breakable_ref_operator_assign_2 = R"doc()doc";

static const char *mkd_doc_sgl_breakable_ref_operator_bool = R"doc()doc";

static const char *mkd_doc_sgl_breakable_ref_operator_mul = R"doc()doc";

static const char *mkd_doc_sgl_breakable_ref_operator_ref = R"doc()doc";

static const char *mkd_doc_sgl_breakable_ref_operator_sub = R"doc()doc";

static const char *mkd_doc_sgl_clamp = R"doc(Clamp x to [lo..hi] range.)doc";

static const char *mkd_doc_sgl_comparator = R"doc()doc";

static const char *mkd_doc_sgl_comparator_operator_call = R"doc()doc";

static const char *mkd_doc_sgl_compose_modules = R"doc(Compose multiple slang modules into one.)doc";

static const char *mkd_doc_sgl_convert_coop_vec_matrices = R"doc(Convert multiple cooperative vector matrices between formats.)doc";

static const char *mkd_doc_sgl_convert_coop_vec_matrix = R"doc(Convert a single cooperative vector matrix between formats.)doc";

static const char *mkd_doc_sgl_crashpad_is_supported = R"doc(Returns true if Crashpad is supported in this build.)doc";

static const char *mkd_doc_sgl_crashpad_start_handler =
R"doc(Starts the Crashpad handler.

Start the chromium Crashpad handler to capture crashes and generate
crash reports.

Args:
    handler: Path to the handler executable. Defaults to
             `<runtime_directory>/crashpad_handler{.exe}` if empty.
    database: Path to the database directory. Defaults to
              `<runtime_directory>/crashpad_database` if empty.
    annotations: Annotations to include with crash reports.

)doc";

static const char *mkd_doc_sgl_create_acceleration_structure = R"doc(Create a new acceleration structure.)doc";

static const char *mkd_doc_sgl_create_acceleration_structure_instance_list = R"doc(Create a new acceleration structure instance list.)doc";

static const char *mkd_doc_sgl_create_buffer =
R"doc(Create a new buffer.

Args:
    size: Buffer size in bytes.
    element_count: Buffer size in number of struct elements. Can be
                   used instead of ``size.``
    struct_size: Struct size in bytes.
    resource_type_layout: Resource type layout of the buffer. Can be
                          used instead of ``struct_size`` to specify
                          the size of the struct.
    format: Buffer format. Used when creating typed buffer views.
    initial_state: Initial resource state.
    usage: Resource usage flags.
    memory_type: Memory type.
    label: Debug label.
    data: Initial data to upload to the buffer.
    data_size: Size of the initial data in bytes.

Returns:
    New buffer object.

)doc";

static const char *mkd_doc_sgl_create_buffer_view = R"doc(Create a new buffer view.)doc";

static const char *mkd_doc_sgl_create_command_encoder = R"doc(Create a command encoder.)doc";

static const char *mkd_doc_sgl_create_compute_kernel = R"doc(Create a compute kernel.)doc";

static const char *mkd_doc_sgl_create_compute_pipeline = R"doc(Create a compute pipeline.)doc";

static const char *mkd_doc_sgl_create_coop_vec_matrix_desc = R"doc(Create a cooperative vector matrix descriptor.)doc";

static const char *mkd_doc_sgl_create_fence =
R"doc(Create a new fence.

Args:
    initial_value: Initial fence value.
    shared: Create a shared fence.

Returns:
    New fence object.

)doc";

static const char *mkd_doc_sgl_create_input_layout =
R"doc(Create a new input layout.

Args:
    input_elements: List of input elements (see InputElementDesc for
                    details).
    vertex_streams: List of vertex streams (see VertexStreamDesc for
                    details).

Returns:
    New input layout object.

)doc";

static const char *mkd_doc_sgl_create_micromap = R"doc(Create a new micromap on the current device.)doc";

static const char *mkd_doc_sgl_create_query_pool =
R"doc(Create a new query pool.

Args:
    type: Query type.
    count: Number of queries in the pool.

Returns:
    New query pool object.

)doc";

static const char *mkd_doc_sgl_create_ray_tracing_pipeline = R"doc(Create a ray tracing pipeline.)doc";

static const char *mkd_doc_sgl_create_render_pipeline = R"doc(Create a render pipeline.)doc";

static const char *mkd_doc_sgl_create_root_shader_object = R"doc(Create a root shader object for a shader program.)doc";

static const char *mkd_doc_sgl_create_sampler =
R"doc(Create a new sampler.

Args:
    min_filter: Minification filter.
    mag_filter: Magnification filter.
    mip_filter: Mip-map filter.
    reduction_op: Reduction operation.
    address_u: Texture addressing mode for the U coordinate.
    address_v: Texture addressing mode for the V coordinate.
    address_w: Texture addressing mode for the W coordinate.
    mip_lod_bias: Mip-map LOD bias.
    max_anisotropy: Maximum anisotropy.
    comparison_func: Comparison function.
    border_color: Border color.
    min_lod: Minimum LOD level.
    max_lod: Maximum LOD level.
    label: Debug label.

Returns:
    New sampler object.

)doc";

static const char *mkd_doc_sgl_create_shader_object =
R"doc(Create a shader object from a type layout. For a reflected parameter
block, pass the field's type layout, including the container, so the
backend can select the block's storage layout.

)doc";

static const char *mkd_doc_sgl_create_shader_object_2 = R"doc(Create a shader object from a reflection cursor.)doc";

static const char *mkd_doc_sgl_create_shader_table = R"doc(Create a new shader table.)doc";

static const char *mkd_doc_sgl_create_slang_session =
R"doc(Create a new slang session.

Args:
    compiler_options: Compiler options (see SlangCompilerOptions for
                      details).

Returns:
    New slang session object.

)doc";

static const char *mkd_doc_sgl_create_surface =
R"doc(Create a new surface.

Args:
    window: Window to create the surface for.

Returns:
    New surface object.

)doc";

static const char *mkd_doc_sgl_create_surface_2 =
R"doc(Create a new surface.

Args:
    window_handle: Native window handle to create the surface for.

Returns:
    New surface object.

)doc";

static const char *mkd_doc_sgl_create_texture =
R"doc(Create a new texture.

Args:
    type: Texture type.
    format: Texture format.
    width: Width in pixels.
    height: Height in pixels.
    depth: Depth in pixels.
    array_length: Array length.
    mip_count: Mip level count. Number of mip levels (ALL_MIPS for all
               mip levels).
    sample_count: Number of samples for multisampled textures.
    quality: Quality level for multisampled textures.
    usage: Resource usage.
    memory_type: Memory type.
    label: Debug label.
    data: Initial data.

Returns:
    New texture object.

)doc";

static const char *mkd_doc_sgl_create_texture_from_resource = R"doc(Create a texture from an existing RHI resource.)doc";

static const char *mkd_doc_sgl_create_texture_view = R"doc(Create a new texture view.)doc";

static const char *mkd_doc_sgl_cuda_ContextScope = R"doc()doc";

static const char *mkd_doc_sgl_cuda_ContextScope_ContextScope = R"doc()doc";

static const char *mkd_doc_sgl_cuda_ContextScope_ContextScope_2 = R"doc()doc";

static const char *mkd_doc_sgl_cuda_Device = R"doc(Wraps a CUDA device, context and stream.)doc";

static const char *mkd_doc_sgl_cuda_Device_Device = R"doc(Constructor.)doc";

static const char *mkd_doc_sgl_cuda_Device_Device_2 = R"doc()doc";

static const char *mkd_doc_sgl_cuda_Device_RetainedPrimaryContext = R"doc()doc";

static const char *mkd_doc_sgl_cuda_Device_RetainedPrimaryContext_RetainedPrimaryContext = R"doc()doc";

static const char *mkd_doc_sgl_cuda_Device_RetainedPrimaryContext_RetainedPrimaryContext_2 = R"doc()doc";

static const char *mkd_doc_sgl_cuda_Device_RetainedPrimaryContext_RetainedPrimaryContext_3 = R"doc()doc";

static const char *mkd_doc_sgl_cuda_Device_RetainedPrimaryContext_context = R"doc()doc";

static const char *mkd_doc_sgl_cuda_Device_RetainedPrimaryContext_m_context = R"doc()doc";

static const char *mkd_doc_sgl_cuda_Device_RetainedPrimaryContext_m_device = R"doc()doc";

static const char *mkd_doc_sgl_cuda_Device_RetainedPrimaryContext_operator_assign = R"doc()doc";

static const char *mkd_doc_sgl_cuda_Device_RetainedPrimaryContext_operator_assign_2 = R"doc()doc";

static const char *mkd_doc_sgl_cuda_Device_adapter_luid = R"doc()doc";

static const char *mkd_doc_sgl_cuda_Device_adapter_name = R"doc()doc";

static const char *mkd_doc_sgl_cuda_Device_class_name = R"doc()doc";

static const char *mkd_doc_sgl_cuda_Device_context = R"doc()doc";

static const char *mkd_doc_sgl_cuda_Device_device = R"doc()doc";

static const char *mkd_doc_sgl_cuda_Device_m_context = R"doc()doc";

static const char *mkd_doc_sgl_cuda_Device_m_device = R"doc()doc";

static const char *mkd_doc_sgl_cuda_Device_m_primary_context = R"doc()doc";

static const char *mkd_doc_sgl_cuda_Device_select_device =
R"doc(Select the CUDA device on the same adapter as the sgl device: by LUID,
then by name, and finally the first compatible device. Initializes the
CUDA driver if needed.

)doc";

static const char *mkd_doc_sgl_cuda_ErrorInfo = R"doc()doc";

static const char *mkd_doc_sgl_cuda_ErrorInfo_description = R"doc()doc";

static const char *mkd_doc_sgl_cuda_ErrorInfo_name = R"doc()doc";

static const char *mkd_doc_sgl_cuda_ExternalMemory = R"doc(Wraps an external memory resource.)doc";

static const char *mkd_doc_sgl_cuda_ExternalMemory_ExternalMemory = R"doc()doc";

static const char *mkd_doc_sgl_cuda_ExternalMemory_class_name = R"doc()doc";

static const char *mkd_doc_sgl_cuda_ExternalMemory_m_context = R"doc(Borrowed context, kept alive by the owning resource's device.)doc";

static const char *mkd_doc_sgl_cuda_ExternalMemory_m_external_memory = R"doc()doc";

static const char *mkd_doc_sgl_cuda_ExternalMemory_m_mapped_data = R"doc()doc";

static const char *mkd_doc_sgl_cuda_ExternalMemory_m_size = R"doc()doc";

static const char *mkd_doc_sgl_cuda_ExternalMemory_mapped_data = R"doc()doc";

static const char *mkd_doc_sgl_cuda_ExternalMemory_size = R"doc()doc";

static const char *mkd_doc_sgl_cuda_ExternalSemaphore = R"doc(Wraps an external semaphore.)doc";

static const char *mkd_doc_sgl_cuda_ExternalSemaphore_ExternalSemaphore = R"doc()doc";

static const char *mkd_doc_sgl_cuda_ExternalSemaphore_class_name = R"doc()doc";

static const char *mkd_doc_sgl_cuda_ExternalSemaphore_m_context = R"doc(Borrowed context, kept alive by the owning device.)doc";

static const char *mkd_doc_sgl_cuda_ExternalSemaphore_m_external_semaphore = R"doc()doc";

static const char *mkd_doc_sgl_cuda_ExternalSemaphore_signal = R"doc()doc";

static const char *mkd_doc_sgl_cuda_ExternalSemaphore_wait = R"doc()doc";

static const char *mkd_doc_sgl_cuda_InteropBuffer = R"doc()doc";

static const char *mkd_doc_sgl_cuda_InteropBuffer_InteropBuffer = R"doc()doc";

static const char *mkd_doc_sgl_cuda_InteropBuffer_buffer = R"doc()doc";

static const char *mkd_doc_sgl_cuda_InteropBuffer_class_name = R"doc()doc";

static const char *mkd_doc_sgl_cuda_InteropBuffer_copy_from_cuda = R"doc()doc";

static const char *mkd_doc_sgl_cuda_InteropBuffer_copy_to_cuda = R"doc()doc";

static const char *mkd_doc_sgl_cuda_InteropBuffer_is_uav = R"doc()doc";

static const char *mkd_doc_sgl_cuda_InteropBuffer_m_buffer = R"doc()doc";

static const char *mkd_doc_sgl_cuda_InteropBuffer_m_device = R"doc()doc";

static const char *mkd_doc_sgl_cuda_InteropBuffer_m_is_uav = R"doc()doc";

static const char *mkd_doc_sgl_cuda_InteropBuffer_m_tensor_view = R"doc()doc";

static const char *mkd_doc_sgl_cuda_TensorView = R"doc()doc";

static const char *mkd_doc_sgl_cuda_TensorView_data = R"doc()doc";

static const char *mkd_doc_sgl_cuda_TensorView_device_id = R"doc()doc";

static const char *mkd_doc_sgl_cuda_TensorView_size = R"doc()doc";

static const char *mkd_doc_sgl_cuda_TensorView_stride = R"doc()doc";

static const char *mkd_doc_sgl_cuda_destroy_external_memory = R"doc()doc";

static const char *mkd_doc_sgl_cuda_destroy_external_semaphore = R"doc()doc";

static const char *mkd_doc_sgl_cuda_external_memory_get_mapped_buffer = R"doc()doc";

static const char *mkd_doc_sgl_cuda_free_device = R"doc()doc";

static const char *mkd_doc_sgl_cuda_get_cuda_error_info =
R"doc(Get the CUDA error name and description, using fallback strings for
unknown errors.

)doc";

static const char *mkd_doc_sgl_cuda_get_current_device_index =
R"doc(Get the CUDA device index from the current CUDA context. Returns 0 if
no CUDA context is active.

)doc";

static const char *mkd_doc_sgl_cuda_import_external_memory = R"doc()doc";

static const char *mkd_doc_sgl_cuda_import_external_semaphore = R"doc()doc";

static const char *mkd_doc_sgl_cuda_malloc_device = R"doc()doc";

static const char *mkd_doc_sgl_cuda_memcpy_device_to_device = R"doc()doc";

static const char *mkd_doc_sgl_cuda_memcpy_device_to_host = R"doc()doc";

static const char *mkd_doc_sgl_cuda_memcpy_host_to_device = R"doc()doc";

static const char *mkd_doc_sgl_cuda_memset_device = R"doc()doc";

static const char *mkd_doc_sgl_cuda_memset_device_async = R"doc()doc";

static const char *mkd_doc_sgl_cuda_signal_external_semaphore = R"doc()doc";

static const char *mkd_doc_sgl_cuda_wait_external_semaphore = R"doc()doc";

static const char *mkd_doc_sgl_current_device =
R"doc(Get the current device from the top of the thread-local device stack.
Throws if the stack is empty.

Returns:
    The current device.

)doc";

static const char *mkd_doc_sgl_current_profiler = R"doc(Return the current thread's profiler or throw if none is active.)doc";

static const char *mkd_doc_sgl_current_profiler_or_null = R"doc(Return the current thread's profiler, or nullptr if none is active.)doc";

static const char *mkd_doc_sgl_cursor_utils_CursorWriterTypeInfo =
R"doc(Native registry entry for one cursor-writable value type.

The SlangPy cache signature is required, while the simple
WriteToCursorMarshall fallback type name is optional. This lets
resource types provide native signatures and direct cursor writes
while still using bespoke functional API marshalls.)doc";

static const char *mkd_doc_sgl_cursor_utils_CursorWriterTypeInfo_imports =
R"doc(Static imports copied from T::slangpy_imports() at registration time
for the simple functional fallback.)doc";

static const char *mkd_doc_sgl_cursor_utils_CursorWriterTypeInfo_slang_type_name =
R"doc(Static Slang type name supplied by T::slang_type_name for the simple
functional fallback.)doc";

static const char *mkd_doc_sgl_cursor_utils_CursorWriterTypeInfo_type = R"doc(Native C++ type exposed through nanobind.)doc";

static const char *mkd_doc_sgl_cursor_utils_CursorWriterTypeInfo_write_buffer_cursor = R"doc(Write an object instance into a BufferElementCursor.)doc";

static const char *mkd_doc_sgl_cursor_utils_CursorWriterTypeInfo_write_shader_cursor = R"doc(Write an object instance into a ShaderCursor.)doc";

static const char *mkd_doc_sgl_cursor_utils_CursorWriterTypeInfo_write_signature =
R"doc(Writes the cache signature for a concrete value instance when native
signature metadata is available.)doc";

static const char *mkd_doc_sgl_cursor_utils_check_array = R"doc()doc";

static const char *mkd_doc_sgl_cursor_utils_check_matrix = R"doc()doc";

static const char *mkd_doc_sgl_cursor_utils_check_scalar = R"doc()doc";

static const char *mkd_doc_sgl_cursor_utils_check_vector = R"doc()doc";

static const char *mkd_doc_sgl_cursor_utils_cursor_writer_type_infos = R"doc(Return a read-only view of all registered cursor-writer type entries.)doc";

static const char *mkd_doc_sgl_cursor_utils_find_cursor_writer_type_info =
R"doc(Find the exact native cursor-writer entry for a std::type_info, if one
exists.

)doc";

static const char *mkd_doc_sgl_cursor_utils_get_scalar_type_cpu_size = R"doc()doc";

static const char *mkd_doc_sgl_cursor_utils_register_cursor_writer =
R"doc(Register T as a native bindable value for direct cursor writes.

If T also owns static slang_type_name metadata, it is used as a simple
functional API fallback. Types with bespoke marshalls should omit that
metadata and keep the Python/native marshall as owner.

)doc";

static const char *mkd_doc_sgl_cursor_utils_register_cursor_writer_type =
R"doc(Add a type entry to the cursor-writer registry. Duplicate
registrations for the same native type are rejected.

)doc";

static const char *mkd_doc_sgl_cursor_utils_register_cursor_writers = R"doc(Register cursor writers for built-in SGL value types.)doc";

static const char *mkd_doc_sgl_cursor_utils_unwrap_array = R"doc()doc";

static const char *mkd_doc_sgl_cursor_utils_write_cursor_writer_signature =
R"doc(Write the SlangPy cache signature for a registered cursor-writer
value.

)doc";

static const char *mkd_doc_sgl_cursor_utils_write_to_cursor = R"doc()doc";

static const char *mkd_doc_sgl_data_type_size = R"doc(Get the size of a type in bytes.)doc";

static const char *mkd_doc_sgl_decode_bc = R"doc(Decode a single BC-compressed mip level into the destination image.)doc";

static const char *mkd_doc_sgl_detail_CursorWriterOwner = R"doc()doc";

static const char *mkd_doc_sgl_detail_HostTypeToFormat = R"doc()doc";

static const char *mkd_doc_sgl_detail_HostTypeToFormat_2 = R"doc()doc";

static const char *mkd_doc_sgl_detail_HostTypeToFormat_3 = R"doc()doc";

static const char *mkd_doc_sgl_detail_HostTypeToFormat_4 = R"doc()doc";

static const char *mkd_doc_sgl_detail_HostTypeToFormat_5 = R"doc()doc";

static const char *mkd_doc_sgl_detail_HostTypeToFormat_6 = R"doc()doc";

static const char *mkd_doc_sgl_detail_HostTypeToFormat_7 = R"doc()doc";

static const char *mkd_doc_sgl_detail_HostTypeToFormat_8 = R"doc()doc";

static const char *mkd_doc_sgl_detail_HostTypeToFormat_9 = R"doc()doc";

static const char *mkd_doc_sgl_detail_HostTypeToFormat_10 = R"doc()doc";

static const char *mkd_doc_sgl_detail_HostTypeToFormat_11 = R"doc()doc";

static const char *mkd_doc_sgl_detail_HostTypeToFormat_12 = R"doc()doc";

static const char *mkd_doc_sgl_detail_HostTypeToFormat_13 = R"doc()doc";

static const char *mkd_doc_sgl_detail_HostTypeToFormat_14 = R"doc()doc";

static const char *mkd_doc_sgl_detail_HostTypeToFormat_15 = R"doc()doc";

static const char *mkd_doc_sgl_detail_HostTypeToFormat_16 = R"doc()doc";

static const char *mkd_doc_sgl_detail_HostTypeToFormat_17 = R"doc()doc";

static const char *mkd_doc_sgl_detail_HostTypeToFormat_18 = R"doc()doc";

static const char *mkd_doc_sgl_detail_ProfilerFrameGuard = R"doc()doc";

static const char *mkd_doc_sgl_detail_ProfilerFrameGuard_ProfilerFrameGuard = R"doc()doc";

static const char *mkd_doc_sgl_detail_ProfilerFrameGuard_ProfilerFrameGuard_2 = R"doc()doc";

static const char *mkd_doc_sgl_detail_ProfilerFrameGuard_ProfilerFrameGuard_3 = R"doc()doc";

static const char *mkd_doc_sgl_detail_ProfilerFrameGuard_m_token = R"doc()doc";

static const char *mkd_doc_sgl_detail_ProfilerFrameGuard_operator_assign = R"doc()doc";

static const char *mkd_doc_sgl_detail_ProfilerFrameGuard_operator_assign_2 = R"doc()doc";

static const char *mkd_doc_sgl_detail_ProfilerZoneGuard = R"doc()doc";

static const char *mkd_doc_sgl_detail_ProfilerZoneGuard_ProfilerZoneGuard = R"doc()doc";

static const char *mkd_doc_sgl_detail_ProfilerZoneGuard_ProfilerZoneGuard_2 = R"doc()doc";

static const char *mkd_doc_sgl_detail_ProfilerZoneGuard_ProfilerZoneGuard_3 = R"doc()doc";

static const char *mkd_doc_sgl_detail_ProfilerZoneGuard_m_token = R"doc()doc";

static const char *mkd_doc_sgl_detail_ProfilerZoneGuard_operator_assign = R"doc()doc";

static const char *mkd_doc_sgl_detail_ProfilerZoneGuard_operator_assign_2 = R"doc()doc";

static const char *mkd_doc_sgl_detail_ReflectionOwner =
R"doc(Backing object that can keep one compilation alive for a reflection
wrapper.)doc";

static const char *mkd_doc_sgl_detail_ReflectionOwner_device = R"doc()doc";

static const char *mkd_doc_sgl_detail_ReflectionOwner_retain_for_reflection = R"doc()doc";

static const char *mkd_doc_sgl_detail_ReflectionOwner_slang_component_type = R"doc()doc";

static const char *mkd_doc_sgl_detail_build_slang_error_message = R"doc()doc";

static const char *mkd_doc_sgl_detail_build_slang_rhi_error_message = R"doc()doc";

static const char *mkd_doc_sgl_detail_compute_coop_vec_row_col_stride = R"doc()doc";

static const char *mkd_doc_sgl_detail_downsample_2x_box_unorm8_scalar =
R"doc(Scalar-only variant of `downsample_2x_box_unorm8`, kept as a reference
for testing the SIMD paths.

)doc";

static const char *mkd_doc_sgl_detail_ensure_glfw_initialized = R"doc()doc";

static const char *mkd_doc_sgl_detail_format_enum =
R"doc(Format an enum value. First, we check for a single value and return
"name::value" if it succeeds. Otherwise, we check for flags and return
"name::(value1 | value2 | ...)". Any bits that are not found in the
enum information are formatted as hex.

)doc";

static const char *mkd_doc_sgl_detail_from_slang = R"doc()doc";

static const char *mkd_doc_sgl_detail_from_slang_2 = R"doc()doc";

static const char *mkd_doc_sgl_detail_from_slang_3 = R"doc()doc";

static const char *mkd_doc_sgl_detail_from_slang_4 = R"doc()doc";

static const char *mkd_doc_sgl_detail_from_slang_5 = R"doc()doc";

static const char *mkd_doc_sgl_detail_from_slang_6 = R"doc()doc";

static const char *mkd_doc_sgl_detail_from_slang_7 = R"doc()doc";

static const char *mkd_doc_sgl_detail_from_slang_8 = R"doc()doc";

static const char *mkd_doc_sgl_detail_from_slang_9 = R"doc()doc";

static const char *mkd_doc_sgl_detail_get_slang_rhi_message_count = R"doc()doc";

static const char *mkd_doc_sgl_detail_invalidate_reflection_data =
R"doc(Invalidate reflection data. If device is set, only reflection data
owned by that device is invalidated.

)doc";

static const char *mkd_doc_sgl_detail_log_print = R"doc()doc";

static const char *mkd_doc_sgl_detail_on_slang_wrapper_destroyed = R"doc()doc";

static const char *mkd_doc_sgl_detail_profiler_frame_name = R"doc()doc";

static const char *mkd_doc_sgl_detail_profiler_frame_name_2 = R"doc()doc";

static const char *mkd_doc_sgl_detail_reflection_owner = R"doc()doc";

static const char *mkd_doc_sgl_detail_report_assertion = R"doc()doc";

static const char *mkd_doc_sgl_detail_shutdown_glfw = R"doc()doc";

static const char *mkd_doc_sgl_detail_strip_class_key = R"doc(Remove MSVC's "class " / "struct " prefix from a type name fragment.)doc";

static const char *mkd_doc_sgl_detail_throw_exception = R"doc()doc";

static const char *mkd_doc_sgl_detail_throw_exception_2 = R"doc()doc";

static const char *mkd_doc_sgl_detail_to_rhi = R"doc()doc";

static const char *mkd_doc_sgl_detail_to_rhi_2 = R"doc()doc";

static const char *mkd_doc_sgl_detail_to_rhi_3 = R"doc()doc";

static const char *mkd_doc_sgl_detail_to_rhi_cooperative_vector_component_type = R"doc()doc";

static const char *mkd_doc_sgl_detail_type_name =
R"doc(Best-effort default signature name used when T provides no explicit
signature.

)doc";

static const char *mkd_doc_sgl_detail_unused = R"doc()doc";

static const char *mkd_doc_sgl_detail_wrapped_type_name = R"doc(Return the compiler-specific spelling that contains T's name.)doc";

static const char *mkd_doc_sgl_div_round_up = R"doc(Divide a by b and round up to the next integer.)doc";

static const char *mkd_doc_sgl_downsample_2x_box =
R"doc(Downsample an interleaved float image by exactly 2x in each dimension
using a 2x2 box filter.

The source image is `2 * dst_width` by `2 * dst_height` pixels.
Results match `Bitmap::resample` with a `BoxFilter` for the same
dimensions. Rows may be padded and any row range can be processed
independently, which allows callers to split the work across threads.

Args:
    src: Source pixels.
    src_row_pitch: Distance between source rows in bytes.
    dst: Destination pixels.
    dst_row_pitch: Distance between destination rows in bytes.
    dst_width: Destination width in pixels.
    dst_height: Destination height in pixels.
    channel_count: Number of interleaved channels per pixel.

)doc";

static const char *mkd_doc_sgl_downsample_2x_box_unorm16 =
R"doc(Downsample an interleaved 16-bit unorm image by exactly 2x in each
dimension using a 2x2 box filter.

All channels are averaged as linear values, computing `(a + b + c + d
+ 2) >> 2`. This is within one unit of decoding to float, resampling
with a `BoxFilter` and re-encoding with `Bitmap::convert`. sRGB-
encoded 16-bit data is not supported.

Args:
    src: Source pixels, `2 * dst_width` by `2 * dst_height`.
    src_row_pitch: Distance between source rows in bytes.
    dst: Destination pixels.
    dst_row_pitch: Distance between destination rows in bytes.
    dst_width: Destination width in pixels.
    dst_height: Destination height in pixels.
    channel_count: Number of interleaved channels per pixel.

)doc";

static const char *mkd_doc_sgl_downsample_2x_box_unorm8 =
R"doc(Downsample an interleaved 8-bit unorm image by exactly 2x in each
dimension using a 2x2 box filter.

Filtering happens in linear light: with `srgb` set, every channel
except the alpha channel is decoded from sRGB before averaging and
encoded back afterwards. Results are within one unit of decoding to
float, resampling with a `BoxFilter` and re-encoding with
`Bitmap::convert`, without allocating float intermediates.

Args:
    src: Source pixels, `2 * dst_width` by `2 * dst_height`.
    src_row_pitch: Distance between source rows in bytes.
    dst: Destination pixels.
    dst_row_pitch: Distance between destination rows in bytes.
    dst_width: Destination width in pixels.
    dst_height: Destination height in pixels.
    channel_count: Number of interleaved channels per pixel.
    srgb: Whether color channels are sRGB encoded.
    has_alpha: Whether the last channel is a linear alpha channel.

)doc";

static const char *mkd_doc_sgl_dynamic_ref_cast = R"doc()doc";

static const char *mkd_doc_sgl_enum_has_value = R"doc(Check if an enum has a value with the given name.)doc";

static const char *mkd_doc_sgl_enum_to_string = R"doc(Convert an enum value to a string.)doc";

static const char *mkd_doc_sgl_find_enum_info_adl = R"doc()doc";

static const char *mkd_doc_sgl_find_enum_info_adl_2 = R"doc()doc";

static const char *mkd_doc_sgl_find_enum_info_adl_3 = R"doc()doc";

static const char *mkd_doc_sgl_find_enum_info_adl_4 = R"doc()doc";

static const char *mkd_doc_sgl_find_enum_info_adl_5 = R"doc()doc";

static const char *mkd_doc_sgl_find_enum_info_adl_6 = R"doc()doc";

static const char *mkd_doc_sgl_find_enum_info_adl_7 = R"doc()doc";

static const char *mkd_doc_sgl_find_enum_info_adl_8 = R"doc()doc";

static const char *mkd_doc_sgl_find_enum_info_adl_9 = R"doc()doc";

static const char *mkd_doc_sgl_find_enum_info_adl_10 = R"doc()doc";

static const char *mkd_doc_sgl_find_enum_info_adl_11 = R"doc()doc";

static const char *mkd_doc_sgl_find_enum_info_adl_12 = R"doc()doc";

static const char *mkd_doc_sgl_find_enum_info_adl_13 = R"doc()doc";

static const char *mkd_doc_sgl_find_enum_info_adl_14 = R"doc()doc";

static const char *mkd_doc_sgl_find_enum_info_adl_15 = R"doc()doc";

static const char *mkd_doc_sgl_find_enum_info_adl_16 = R"doc()doc";

static const char *mkd_doc_sgl_find_enum_info_adl_17 = R"doc()doc";

static const char *mkd_doc_sgl_find_enum_info_adl_18 = R"doc()doc";

static const char *mkd_doc_sgl_find_enum_info_adl_19 = R"doc()doc";

static const char *mkd_doc_sgl_find_enum_info_adl_20 = R"doc()doc";

static const char *mkd_doc_sgl_find_enum_info_adl_21 = R"doc()doc";

static const char *mkd_doc_sgl_find_enum_info_adl_22 = R"doc()doc";

static const char *mkd_doc_sgl_find_enum_info_adl_23 = R"doc()doc";

static const char *mkd_doc_sgl_find_enum_info_adl_24 = R"doc()doc";

static const char *mkd_doc_sgl_find_enum_info_adl_25 = R"doc()doc";

static const char *mkd_doc_sgl_find_enum_info_adl_26 = R"doc()doc";

static const char *mkd_doc_sgl_find_enum_info_adl_27 = R"doc()doc";

static const char *mkd_doc_sgl_find_enum_info_adl_28 = R"doc()doc";

static const char *mkd_doc_sgl_find_enum_info_adl_29 = R"doc()doc";

static const char *mkd_doc_sgl_find_enum_info_adl_30 = R"doc()doc";

static const char *mkd_doc_sgl_find_enum_info_adl_31 = R"doc()doc";

static const char *mkd_doc_sgl_find_enum_info_adl_32 = R"doc()doc";

static const char *mkd_doc_sgl_find_enum_info_adl_33 = R"doc()doc";

static const char *mkd_doc_sgl_find_enum_info_adl_34 = R"doc()doc";

static const char *mkd_doc_sgl_find_enum_info_adl_35 = R"doc()doc";

static const char *mkd_doc_sgl_find_enum_info_adl_36 = R"doc()doc";

static const char *mkd_doc_sgl_find_enum_info_adl_37 = R"doc()doc";

static const char *mkd_doc_sgl_find_enum_info_adl_38 = R"doc()doc";

static const char *mkd_doc_sgl_find_enum_info_adl_39 = R"doc()doc";

static const char *mkd_doc_sgl_find_enum_info_adl_40 = R"doc()doc";

static const char *mkd_doc_sgl_find_enum_info_adl_41 = R"doc()doc";

static const char *mkd_doc_sgl_find_enum_info_adl_42 = R"doc()doc";

static const char *mkd_doc_sgl_find_enum_info_adl_43 = R"doc()doc";

static const char *mkd_doc_sgl_find_enum_info_adl_44 = R"doc()doc";

static const char *mkd_doc_sgl_find_enum_info_adl_45 = R"doc()doc";

static const char *mkd_doc_sgl_find_enum_info_adl_46 = R"doc()doc";

static const char *mkd_doc_sgl_find_enum_info_adl_47 = R"doc()doc";

static const char *mkd_doc_sgl_find_enum_info_adl_48 = R"doc()doc";

static const char *mkd_doc_sgl_find_enum_info_adl_49 = R"doc()doc";

static const char *mkd_doc_sgl_find_enum_info_adl_50 = R"doc()doc";

static const char *mkd_doc_sgl_find_enum_info_adl_51 = R"doc()doc";

static const char *mkd_doc_sgl_find_enum_info_adl_52 = R"doc()doc";

static const char *mkd_doc_sgl_find_enum_info_adl_53 = R"doc()doc";

static const char *mkd_doc_sgl_find_enum_info_adl_54 = R"doc()doc";

static const char *mkd_doc_sgl_find_enum_info_adl_55 = R"doc()doc";

static const char *mkd_doc_sgl_find_enum_info_adl_56 = R"doc()doc";

static const char *mkd_doc_sgl_find_enum_info_adl_57 = R"doc()doc";

static const char *mkd_doc_sgl_find_enum_info_adl_58 = R"doc()doc";

static const char *mkd_doc_sgl_find_enum_info_adl_59 = R"doc()doc";

static const char *mkd_doc_sgl_find_enum_info_adl_60 = R"doc()doc";

static const char *mkd_doc_sgl_find_enum_info_adl_61 = R"doc()doc";

static const char *mkd_doc_sgl_find_enum_info_adl_62 = R"doc()doc";

static const char *mkd_doc_sgl_find_enum_info_adl_63 = R"doc()doc";

static const char *mkd_doc_sgl_find_enum_info_adl_64 = R"doc()doc";

static const char *mkd_doc_sgl_find_enum_info_adl_65 = R"doc()doc";

static const char *mkd_doc_sgl_find_enum_info_adl_66 = R"doc()doc";

static const char *mkd_doc_sgl_find_enum_info_adl_67 = R"doc()doc";

static const char *mkd_doc_sgl_find_enum_info_adl_68 = R"doc()doc";

static const char *mkd_doc_sgl_find_enum_info_adl_69 = R"doc()doc";

static const char *mkd_doc_sgl_find_enum_info_adl_70 = R"doc()doc";

static const char *mkd_doc_sgl_find_enum_info_adl_71 = R"doc()doc";

static const char *mkd_doc_sgl_find_enum_info_adl_72 = R"doc()doc";

static const char *mkd_doc_sgl_find_enum_info_adl_73 = R"doc()doc";

static const char *mkd_doc_sgl_find_enum_info_adl_74 = R"doc()doc";

static const char *mkd_doc_sgl_find_enum_info_adl_75 = R"doc()doc";

static const char *mkd_doc_sgl_find_enum_info_adl_76 = R"doc()doc";

static const char *mkd_doc_sgl_find_enum_info_adl_77 = R"doc()doc";

static const char *mkd_doc_sgl_find_enum_info_adl_78 = R"doc()doc";

static const char *mkd_doc_sgl_find_enum_info_adl_79 = R"doc()doc";

static const char *mkd_doc_sgl_find_enum_info_adl_80 = R"doc()doc";

static const char *mkd_doc_sgl_find_enum_info_adl_81 = R"doc()doc";

static const char *mkd_doc_sgl_find_enum_info_adl_82 = R"doc()doc";

static const char *mkd_doc_sgl_find_enum_info_adl_83 = R"doc()doc";

static const char *mkd_doc_sgl_find_enum_info_adl_84 = R"doc()doc";

static const char *mkd_doc_sgl_find_enum_info_adl_85 = R"doc()doc";

static const char *mkd_doc_sgl_find_enum_info_adl_86 = R"doc()doc";

static const char *mkd_doc_sgl_find_enum_info_adl_87 = R"doc()doc";

static const char *mkd_doc_sgl_find_enum_info_adl_88 = R"doc()doc";

static const char *mkd_doc_sgl_find_enum_info_adl_89 = R"doc()doc";

static const char *mkd_doc_sgl_find_enum_info_adl_90 = R"doc()doc";

static const char *mkd_doc_sgl_find_enum_info_adl_91 = R"doc()doc";

static const char *mkd_doc_sgl_find_enum_info_adl_92 = R"doc()doc";

static const char *mkd_doc_sgl_find_enum_info_adl_93 = R"doc()doc";

static const char *mkd_doc_sgl_find_enum_info_adl_94 = R"doc()doc";

static const char *mkd_doc_sgl_find_enum_info_adl_95 = R"doc()doc";

static const char *mkd_doc_sgl_find_enum_info_adl_96 = R"doc()doc";

static const char *mkd_doc_sgl_find_enum_info_adl_97 = R"doc()doc";

static const char *mkd_doc_sgl_find_enum_info_adl_98 = R"doc()doc";

static const char *mkd_doc_sgl_find_enum_info_adl_99 = R"doc()doc";

static const char *mkd_doc_sgl_flags_to_string_list = R"doc(Convert an flags enum value to a list of strings.)doc";

static const char *mkd_doc_sgl_flip_bit = R"doc()doc";

static const char *mkd_doc_sgl_flip_bit_2 = R"doc()doc";

static const char *mkd_doc_sgl_flip_bit_3 = R"doc()doc";

static const char *mkd_doc_sgl_flip_bit_4 = R"doc()doc";

static const char *mkd_doc_sgl_flip_bit_5 = R"doc()doc";

static const char *mkd_doc_sgl_flip_bit_6 = R"doc()doc";

static const char *mkd_doc_sgl_flip_bit_7 = R"doc()doc";

static const char *mkd_doc_sgl_flip_bit_8 = R"doc()doc";

static const char *mkd_doc_sgl_flip_bit_9 = R"doc()doc";

static const char *mkd_doc_sgl_flip_bit_10 = R"doc()doc";

static const char *mkd_doc_sgl_flip_bit_11 = R"doc()doc";

static const char *mkd_doc_sgl_flip_bit_12 = R"doc()doc";

static const char *mkd_doc_sgl_flip_bit_13 = R"doc()doc";

static const char *mkd_doc_sgl_flip_bit_14 = R"doc()doc";

static const char *mkd_doc_sgl_flip_bit_15 = R"doc()doc";

static const char *mkd_doc_sgl_func_BaseModule = R"doc(Base class for functional slangpy module.)doc";

static const char *mkd_doc_sgl_func_BaseModule_BaseModule =
R"doc(Create a native functional module base from a compiled Slang module
and reflection layout.

)doc";

static const char *mkd_doc_sgl_func_BaseModule_class_name = R"doc()doc";

static const char *mkd_doc_sgl_func_BaseModule_device = R"doc(Return the device that owns this module.)doc";

static const char *mkd_doc_sgl_func_BaseModule_layout = R"doc(Return the reflection layout for this module.)doc";

static const char *mkd_doc_sgl_func_BaseModule_m_layout = R"doc()doc";

static const char *mkd_doc_sgl_func_BaseModule_m_module = R"doc()doc";

static const char *mkd_doc_sgl_func_BaseModule_module = R"doc(Return the compiled Slang module.)doc";

static const char *mkd_doc_sgl_func_BaseModule_name = R"doc(Return the module name.)doc";

static const char *mkd_doc_sgl_func_BaseModule_on_hot_reload = R"doc(Refresh the module and layout after a Slang hot reload.)doc";

static const char *mkd_doc_sgl_func_BaseModule_to_string = R"doc(Return a debug string for this module base.)doc";

static const char *mkd_doc_sgl_func_BaseStruct = R"doc(Base class for functional slangpy struct.)doc";

static const char *mkd_doc_sgl_func_BaseStruct_BaseStruct =
R"doc(Create a native functional struct base from its owning module and
reflection type.

)doc";

static const char *mkd_doc_sgl_func_BaseStruct_class_name = R"doc()doc";

static const char *mkd_doc_sgl_func_BaseStruct_full_name = R"doc(Return the fully specialized reflected struct name.)doc";

static const char *mkd_doc_sgl_func_BaseStruct_layout = R"doc(Return the reflection layout for the owning module.)doc";

static const char *mkd_doc_sgl_func_BaseStruct_m_module = R"doc()doc";

static const char *mkd_doc_sgl_func_BaseStruct_m_type = R"doc()doc";

static const char *mkd_doc_sgl_func_BaseStruct_module = R"doc(Return the owning native module base.)doc";

static const char *mkd_doc_sgl_func_BaseStruct_name = R"doc(Return the short reflected struct name.)doc";

static const char *mkd_doc_sgl_func_BaseStruct_on_hot_reload = R"doc(Refresh the reflected type after a Slang hot reload.)doc";

static const char *mkd_doc_sgl_func_BaseStruct_reflection = R"doc(Return the low-level reflected type.)doc";

static const char *mkd_doc_sgl_func_BaseStruct_shape = R"doc(Return the reflected value shape of this struct.)doc";

static const char *mkd_doc_sgl_func_BaseStruct_to_string = R"doc(Return a debug string for this struct base.)doc";

static const char *mkd_doc_sgl_func_BaseStruct_type = R"doc(Return the reflected type for this struct.)doc";

static const char *mkd_doc_sgl_func_DiffTensorViewData = R"doc(CPU representation of Slang's DiffTensorView uniform payload.)doc";

static const char *mkd_doc_sgl_func_DiffTensorViewData_diff = R"doc()doc";

static const char *mkd_doc_sgl_func_DiffTensorViewData_primal = R"doc()doc";

static const char *mkd_doc_sgl_func_Tensor =
R"doc(Native tensor runtime object.

This class deliberately contains no language-binding dependency.
Adapter conveniences such as NumPy/Torch conversion and indexing
syntax live in the slangpy extension layer.)doc";

static const char *mkd_doc_sgl_func_TensorDesc =
R"doc(Native Tensor descriptor shared by native code and the extension
binding layer.)doc";

static const char *mkd_doc_sgl_func_TensorDesc_dtype = R"doc()doc";

static const char *mkd_doc_sgl_func_TensorDesc_element_layout = R"doc()doc";

static const char *mkd_doc_sgl_func_TensorDesc_memory_type = R"doc()doc";

static const char *mkd_doc_sgl_func_TensorDesc_offset = R"doc()doc";

static const char *mkd_doc_sgl_func_TensorDesc_shape = R"doc()doc";

static const char *mkd_doc_sgl_func_TensorDesc_strides = R"doc()doc";

static const char *mkd_doc_sgl_func_TensorDesc_usage = R"doc()doc";

static const char *mkd_doc_sgl_func_TensorViewData = R"doc(CPU representation of Slang's TensorView uniform payload.)doc";

static const char *mkd_doc_sgl_func_TensorViewData_data = R"doc()doc";

static const char *mkd_doc_sgl_func_TensorViewData_dimensionCount = R"doc()doc";

static const char *mkd_doc_sgl_func_TensorViewData_sizes = R"doc()doc";

static const char *mkd_doc_sgl_func_TensorViewData_strides = R"doc()doc";

static const char *mkd_doc_sgl_func_Tensor_Tensor = R"doc()doc";

static const char *mkd_doc_sgl_func_Tensor_broadcast_to = R"doc()doc";

static const char *mkd_doc_sgl_func_Tensor_broadcast_to_inplace = R"doc()doc";

static const char *mkd_doc_sgl_func_Tensor_class_name = R"doc()doc";

static const char *mkd_doc_sgl_func_Tensor_clear = R"doc()doc";

static const char *mkd_doc_sgl_func_Tensor_cursor = R"doc()doc";

static const char *mkd_doc_sgl_func_Tensor_desc = R"doc()doc";

static const char *mkd_doc_sgl_func_Tensor_desc_2 = R"doc()doc";

static const char *mkd_doc_sgl_func_Tensor_detach = R"doc()doc";

static const char *mkd_doc_sgl_func_Tensor_device = R"doc()doc";

static const char *mkd_doc_sgl_func_Tensor_dims = R"doc()doc";

static const char *mkd_doc_sgl_func_Tensor_dtype = R"doc()doc";

static const char *mkd_doc_sgl_func_Tensor_element_count = R"doc()doc";

static const char *mkd_doc_sgl_func_Tensor_element_stride = R"doc()doc";

static const char *mkd_doc_sgl_func_Tensor_grad = R"doc()doc";

static const char *mkd_doc_sgl_func_Tensor_grad_in = R"doc()doc";

static const char *mkd_doc_sgl_func_Tensor_grad_out = R"doc()doc";

static const char *mkd_doc_sgl_func_Tensor_is_contiguous = R"doc()doc";

static const char *mkd_doc_sgl_func_Tensor_m_desc = R"doc()doc";

static const char *mkd_doc_sgl_func_Tensor_m_grad_in = R"doc()doc";

static const char *mkd_doc_sgl_func_Tensor_m_grad_out = R"doc()doc";

static const char *mkd_doc_sgl_func_Tensor_m_signature = R"doc()doc";

static const char *mkd_doc_sgl_func_Tensor_m_storage = R"doc()doc";

static const char *mkd_doc_sgl_func_Tensor_make_tensor_view_data = R"doc(Build the POD payload used by Slang TensorView fields.)doc";

static const char *mkd_doc_sgl_func_Tensor_memory_type = R"doc()doc";

static const char *mkd_doc_sgl_func_Tensor_offset = R"doc()doc";

static const char *mkd_doc_sgl_func_Tensor_point_to = R"doc()doc";

static const char *mkd_doc_sgl_func_Tensor_set_grad_in = R"doc()doc";

static const char *mkd_doc_sgl_func_Tensor_set_grad_out = R"doc()doc";

static const char *mkd_doc_sgl_func_Tensor_shape = R"doc()doc";

static const char *mkd_doc_sgl_func_Tensor_signature = R"doc(Signature fragment used by SlangPy's native call-data cache.)doc";

static const char *mkd_doc_sgl_func_Tensor_storage = R"doc()doc";

static const char *mkd_doc_sgl_func_Tensor_strides = R"doc()doc";

static const char *mkd_doc_sgl_func_Tensor_to_string = R"doc()doc";

static const char *mkd_doc_sgl_func_Tensor_update_signature = R"doc()doc";

static const char *mkd_doc_sgl_func_Tensor_usage = R"doc()doc";

static const char *mkd_doc_sgl_func_Tensor_view = R"doc()doc";

static const char *mkd_doc_sgl_func_Tensor_view_inplace = R"doc()doc";

static const char *mkd_doc_sgl_func_Tensor_with_grads = R"doc()doc";

static const char *mkd_doc_sgl_func_Tensor_write_slangpy_signature = R"doc(Write the SlangPy cache signature used by functional dispatch.)doc";

static const char *mkd_doc_sgl_func_Tensor_write_to_cursor =
R"doc(Write a tensor to a shader cursor.

Plain Tensor/WTensor/RWTensor/PrimalTensor targets are handled by
writing the cursor's tensor fields directly. Differentiable wrapper
targets write the primal tensor plus any gradient fields that are
present on the target type.

)doc";

static const char *mkd_doc_sgl_func_Tensor_write_to_cursor_2 =
R"doc(Write a tensor to buffer cursor storage for pointer-backed Tensor
fields or TensorView payloads.

Resource-backed tensor fields require a ShaderCursor and will throw
when encountered.

)doc";

static const char *mkd_doc_sgl_get_acceleration_structure_sizes =
R"doc(Query the device for buffer sizes required for acceleration structure
builds.

Args:
    desc: Acceleration structure build description.

Returns:
    Acceleration structure sizes.

)doc";

static const char *mkd_doc_sgl_get_cluster_operation_sizes =
R"doc(Query the current device for buffer sizes required for a cluster
operation.

)doc";

static const char *mkd_doc_sgl_get_coop_vec_matrix_size = R"doc(Get the size of a cooperative vector matrix in bytes.)doc";

static const char *mkd_doc_sgl_get_cuda_current_context_native_handles =
R"doc(Gets the device and context handles for the current CUDA context. Use
to retrieve an existing context (eg from PyTorch) to pass as the
existing_device_handles from which to create a device in the
DeviceDesc.

)doc";

static const char *mkd_doc_sgl_get_dxgi_format = R"doc(Convert from sgl to DXGI format.)doc";

static const char *mkd_doc_sgl_get_format = R"doc(Convert from DXGI to sgl format.)doc";

static const char *mkd_doc_sgl_get_format_2 = R"doc(Convert from Vulkan to sgl format.)doc";

static const char *mkd_doc_sgl_get_format_info = R"doc()doc";

static const char *mkd_doc_sgl_get_micromap_sizes =
R"doc(Query the current device for buffer sizes required for a micromap
build.

)doc";

static const char *mkd_doc_sgl_get_vulkan_format = R"doc(Convert from sgl to Vulkan format.)doc";

static const char *mkd_doc_sgl_hash = R"doc()doc";

static const char *mkd_doc_sgl_hash_2 = R"doc()doc";

static const char *mkd_doc_sgl_hash_3 = R"doc()doc";

static const char *mkd_doc_sgl_hash_append =
R"doc(Appends one or more values to an existing hash.

Args:
    seed: Existing hash value.
    t1: First value to append.
    rest: Additional values to append.

Returns:
    Hash containing the seed followed by the supplied values.

)doc";

static const char *mkd_doc_sgl_hash_combine = R"doc()doc";

static const char *mkd_doc_sgl_hasher = R"doc()doc";

static const char *mkd_doc_sgl_hasher_operator_call = R"doc()doc";

static const char *mkd_doc_sgl_host_type_to_format = R"doc()doc";

static const char *mkd_doc_sgl_is_boolean = R"doc()doc";

static const char *mkd_doc_sgl_is_power_of_two = R"doc(Returns true if integer value is a power of two.)doc";

static const char *mkd_doc_sgl_is_ref = R"doc()doc";

static const char *mkd_doc_sgl_is_set = R"doc()doc";

static const char *mkd_doc_sgl_is_set_2 = R"doc()doc";

static const char *mkd_doc_sgl_is_set_3 = R"doc()doc";

static const char *mkd_doc_sgl_is_set_4 = R"doc()doc";

static const char *mkd_doc_sgl_is_set_5 = R"doc()doc";

static const char *mkd_doc_sgl_is_set_6 = R"doc()doc";

static const char *mkd_doc_sgl_is_set_7 = R"doc()doc";

static const char *mkd_doc_sgl_is_set_8 = R"doc()doc";

static const char *mkd_doc_sgl_is_set_9 = R"doc()doc";

static const char *mkd_doc_sgl_is_set_10 = R"doc()doc";

static const char *mkd_doc_sgl_is_set_11 = R"doc()doc";

static const char *mkd_doc_sgl_is_set_12 = R"doc()doc";

static const char *mkd_doc_sgl_is_set_13 = R"doc()doc";

static const char *mkd_doc_sgl_is_set_14 = R"doc()doc";

static const char *mkd_doc_sgl_is_set_15 = R"doc()doc";

static const char *mkd_doc_sgl_layout_from_rhilayout = R"doc()doc";

static const char *mkd_doc_sgl_lerp = R"doc(Linearly interpolate between a and b.)doc";

static const char *mkd_doc_sgl_link_program = R"doc(Link modules and entry points into a shader program.)doc";

static const char *mkd_doc_sgl_load_module =
R"doc(Load a slang module by name. Returns the existing module if
load_module already loaded the same name and that module is still
alive.

)doc";

static const char *mkd_doc_sgl_load_module_from_source =
R"doc(Load a slang module from source code. Returns the existing module if
load_module_from_source already loaded the same name, source and path
and that module is still alive.

)doc";

static const char *mkd_doc_sgl_load_program = R"doc(Load a module and link a shader program in one step.)doc";

static const char *mkd_doc_sgl_log =
R"doc(Log a message through the global logger. See Logger::log() for
emission behavior and Logger::get() for initialization and shutdown
requirements.

Args:
    level: The log level.
    msg: The message.
    frequency: The log frequency.

)doc";

static const char *mkd_doc_sgl_log_debug = R"doc()doc";

static const char *mkd_doc_sgl_log_debug_2 = R"doc()doc";

static const char *mkd_doc_sgl_log_debug_once = R"doc()doc";

static const char *mkd_doc_sgl_log_debug_once_2 = R"doc()doc";

static const char *mkd_doc_sgl_log_error = R"doc()doc";

static const char *mkd_doc_sgl_log_error_2 = R"doc()doc";

static const char *mkd_doc_sgl_log_error_once = R"doc()doc";

static const char *mkd_doc_sgl_log_error_once_2 = R"doc()doc";

static const char *mkd_doc_sgl_log_fatal = R"doc()doc";

static const char *mkd_doc_sgl_log_fatal_2 = R"doc()doc";

static const char *mkd_doc_sgl_log_fatal_once = R"doc()doc";

static const char *mkd_doc_sgl_log_fatal_once_2 = R"doc()doc";

static const char *mkd_doc_sgl_log_info = R"doc()doc";

static const char *mkd_doc_sgl_log_info_2 = R"doc()doc";

static const char *mkd_doc_sgl_log_info_once = R"doc()doc";

static const char *mkd_doc_sgl_log_info_once_2 = R"doc()doc";

static const char *mkd_doc_sgl_log_warn = R"doc()doc";

static const char *mkd_doc_sgl_log_warn_2 = R"doc()doc";

static const char *mkd_doc_sgl_log_warn_once = R"doc()doc";

static const char *mkd_doc_sgl_log_warn_once_2 = R"doc()doc";

static const char *mkd_doc_sgl_make_ref = R"doc()doc";

static const char *mkd_doc_sgl_math_Handedness = R"doc()doc";

static const char *mkd_doc_sgl_math_Handedness_left_handed = R"doc()doc";

static const char *mkd_doc_sgl_math_Handedness_right_handed = R"doc()doc";

static const char *mkd_doc_sgl_math_ScalarTraits = R"doc()doc";

static const char *mkd_doc_sgl_math_ScalarTraits_2 = R"doc()doc";

static const char *mkd_doc_sgl_math_ScalarTraits_3 = R"doc()doc";

static const char *mkd_doc_sgl_math_ScalarTraits_4 = R"doc()doc";

static const char *mkd_doc_sgl_math_ScalarTraits_5 = R"doc()doc";

static const char *mkd_doc_sgl_math_ScalarTraits_6 = R"doc()doc";

static const char *mkd_doc_sgl_math_ScalarTraits_7 = R"doc()doc";

static const char *mkd_doc_sgl_math_abs = R"doc()doc";

static const char *mkd_doc_sgl_math_abs_2 = R"doc(abs)doc";

static const char *mkd_doc_sgl_math_acos = R"doc()doc";

static const char *mkd_doc_sgl_math_acos_2 = R"doc()doc";

static const char *mkd_doc_sgl_math_acos_3 = R"doc()doc";

static const char *mkd_doc_sgl_math_acos_4 = R"doc(acos)doc";

static const char *mkd_doc_sgl_math_all = R"doc()doc";

static const char *mkd_doc_sgl_math_all_2 = R"doc()doc";

static const char *mkd_doc_sgl_math_all_3 = R"doc()doc";

static const char *mkd_doc_sgl_math_all_4 = R"doc()doc";

static const char *mkd_doc_sgl_math_all_5 = R"doc()doc";

static const char *mkd_doc_sgl_math_any = R"doc()doc";

static const char *mkd_doc_sgl_math_any_2 = R"doc()doc";

static const char *mkd_doc_sgl_math_any_3 = R"doc()doc";

static const char *mkd_doc_sgl_math_any_4 = R"doc()doc";

static const char *mkd_doc_sgl_math_any_5 = R"doc()doc";

static const char *mkd_doc_sgl_math_asfloat = R"doc()doc";

static const char *mkd_doc_sgl_math_asfloat_2 = R"doc()doc";

static const char *mkd_doc_sgl_math_asfloat16 = R"doc()doc";

static const char *mkd_doc_sgl_math_asin = R"doc()doc";

static const char *mkd_doc_sgl_math_asin_2 = R"doc()doc";

static const char *mkd_doc_sgl_math_asin_3 = R"doc()doc";

static const char *mkd_doc_sgl_math_asin_4 = R"doc(asin)doc";

static const char *mkd_doc_sgl_math_asint = R"doc()doc";

static const char *mkd_doc_sgl_math_asuint = R"doc()doc";

static const char *mkd_doc_sgl_math_asuint_2 = R"doc()doc";

static const char *mkd_doc_sgl_math_asuint_3 = R"doc()doc";

static const char *mkd_doc_sgl_math_asuint_4 = R"doc()doc";

static const char *mkd_doc_sgl_math_asuint16 = R"doc()doc";

static const char *mkd_doc_sgl_math_atan = R"doc()doc";

static const char *mkd_doc_sgl_math_atan_2 = R"doc()doc";

static const char *mkd_doc_sgl_math_atan_3 = R"doc()doc";

static const char *mkd_doc_sgl_math_atan_4 = R"doc(atan)doc";

static const char *mkd_doc_sgl_math_atan2 = R"doc()doc";

static const char *mkd_doc_sgl_math_atan2_2 = R"doc()doc";

static const char *mkd_doc_sgl_math_atan2_3 = R"doc()doc";

static const char *mkd_doc_sgl_math_atan2_4 = R"doc(atan2)doc";

static const char *mkd_doc_sgl_math_ceil = R"doc()doc";

static const char *mkd_doc_sgl_math_ceil_2 = R"doc()doc";

static const char *mkd_doc_sgl_math_ceil_3 = R"doc()doc";

static const char *mkd_doc_sgl_math_ceil_4 = R"doc(ceil)doc";

static const char *mkd_doc_sgl_math_clamp = R"doc()doc";

static const char *mkd_doc_sgl_math_clamp_2 = R"doc(clamp)doc";

static const char *mkd_doc_sgl_math_conjugate = R"doc(conjugate)doc";

static const char *mkd_doc_sgl_math_cos = R"doc()doc";

static const char *mkd_doc_sgl_math_cos_2 = R"doc()doc";

static const char *mkd_doc_sgl_math_cos_3 = R"doc()doc";

static const char *mkd_doc_sgl_math_cos_4 = R"doc(cos)doc";

static const char *mkd_doc_sgl_math_cosh = R"doc()doc";

static const char *mkd_doc_sgl_math_cosh_2 = R"doc()doc";

static const char *mkd_doc_sgl_math_cosh_3 = R"doc()doc";

static const char *mkd_doc_sgl_math_cosh_4 = R"doc(cosh)doc";

static const char *mkd_doc_sgl_math_cross = R"doc(cross)doc";

static const char *mkd_doc_sgl_math_cross_2 = R"doc(cross)doc";

static const char *mkd_doc_sgl_math_decompose =
R"doc(Decomposes a homogeneous matrix into translation, rotation, scale,
shear and perspective. The factors reconstruct model_matrix /
model_matrix[3][3] as P * T * R * H * S, where H has unit diagonal and
upper entries (H01, H02, H12) = (skew.z, skew.y, skew.x). P has an
identity upper three rows and perspective as its last row. Reflections
use three negative scales and a proper rotation, matching the existing
convention. Returns false for nonfinite input, zero homogeneous
weight, numerically dependent spatial columns, or factors outside the
output type's range. Outputs are unchanged on failure.

)doc";

static const char *mkd_doc_sgl_math_decompose_trs =
R"doc(Decomposes an affine matrix into translation, rotation, and scale,
orthogonalizing it if needed. Also returns the rotation matrix
directly to avoid precision loss from a quaternion round trip. Returns
false for invalid or degenerate input, leaving the outputs unchanged.

)doc";

static const char *mkd_doc_sgl_math_decompose_trs_2 =
R"doc(Decomposes an affine matrix into translation, rotation, and scale,
orthogonalizing it if needed. Use the matrix-output overload to also
receive the precise rotation matrix. Returns false for invalid or
degenerate input, leaving the outputs unchanged.

)doc";

static const char *mkd_doc_sgl_math_degrees = R"doc()doc";

static const char *mkd_doc_sgl_math_degrees_2 = R"doc()doc";

static const char *mkd_doc_sgl_math_degrees_3 = R"doc()doc";

static const char *mkd_doc_sgl_math_degrees_4 = R"doc(degrees)doc";

static const char *mkd_doc_sgl_math_determinant = R"doc(Compute determinant of a 2x2 matrix.)doc";

static const char *mkd_doc_sgl_math_determinant_2 = R"doc(Compute determinant of a 3x3 matrix.)doc";

static const char *mkd_doc_sgl_math_determinant_3 = R"doc(Compute determinant of a 4x4 matrix.)doc";

static const char *mkd_doc_sgl_math_dot = R"doc(dot)doc";

static const char *mkd_doc_sgl_math_dot_2 = R"doc(dot)doc";

static const char *mkd_doc_sgl_math_eq = R"doc(Component-wise == comparison.)doc";

static const char *mkd_doc_sgl_math_eq_2 = R"doc(Component-wise == comparison.)doc";

static const char *mkd_doc_sgl_math_eq_3 = R"doc(Component-wise == comparison (vector-scalar).)doc";

static const char *mkd_doc_sgl_math_eq_4 = R"doc(Component-wise == comparison (scalar-vector).)doc";

static const char *mkd_doc_sgl_math_euler_angles =
R"doc(Extract the euler angles in radians from a quaternion (pitch as x, yaw
as y, roll as z).

)doc";

static const char *mkd_doc_sgl_math_exp = R"doc()doc";

static const char *mkd_doc_sgl_math_exp_2 = R"doc()doc";

static const char *mkd_doc_sgl_math_exp_3 = R"doc()doc";

static const char *mkd_doc_sgl_math_exp_4 = R"doc()doc";

static const char *mkd_doc_sgl_math_exp_5 = R"doc(exp)doc";

static const char *mkd_doc_sgl_math_exp2 = R"doc()doc";

static const char *mkd_doc_sgl_math_exp2_2 = R"doc()doc";

static const char *mkd_doc_sgl_math_exp2_3 = R"doc()doc";

static const char *mkd_doc_sgl_math_exp2_4 = R"doc()doc";

static const char *mkd_doc_sgl_math_exp2_5 = R"doc(exp2)doc";

static const char *mkd_doc_sgl_math_extract_euler_angle_xyz = R"doc(Compute the (X * Y * Z) euler angles of a 4x4 matrix.)doc";

static const char *mkd_doc_sgl_math_f16tof32 = R"doc()doc";

static const char *mkd_doc_sgl_math_f16tof32_2 = R"doc()doc";

static const char *mkd_doc_sgl_math_f16tof32_3 = R"doc()doc";

static const char *mkd_doc_sgl_math_f16tof32_4 = R"doc()doc";

static const char *mkd_doc_sgl_math_f32tof16 = R"doc()doc";

static const char *mkd_doc_sgl_math_f32tof16_2 = R"doc()doc";

static const char *mkd_doc_sgl_math_f32tof16_3 = R"doc()doc";

static const char *mkd_doc_sgl_math_f32tof16_4 = R"doc()doc";

static const char *mkd_doc_sgl_math_float16_t = R"doc()doc";

static const char *mkd_doc_sgl_math_float16_t_Tag = R"doc()doc";

static const char *mkd_doc_sgl_math_float16_t_Tag_FromBits = R"doc()doc";

static const char *mkd_doc_sgl_math_float16_t_exponent = R"doc()doc";

static const char *mkd_doc_sgl_math_float16_t_float16_t = R"doc()doc";

static const char *mkd_doc_sgl_math_float16_t_float16_t_2 = R"doc()doc";

static const char *mkd_doc_sgl_math_float16_t_float16_t_3 = R"doc()doc";

static const char *mkd_doc_sgl_math_float16_t_float16_t_4 = R"doc()doc";

static const char *mkd_doc_sgl_math_float16_t_float16_t_5 = R"doc()doc";

static const char *mkd_doc_sgl_math_float16_t_fromBits = R"doc()doc";

static const char *mkd_doc_sgl_math_float16_t_is_denormalized = R"doc()doc";

static const char *mkd_doc_sgl_math_float16_t_is_normalized = R"doc()doc";

static const char *mkd_doc_sgl_math_float16_t_isfinite = R"doc()doc";

static const char *mkd_doc_sgl_math_float16_t_isinf = R"doc()doc";

static const char *mkd_doc_sgl_math_float16_t_isnan = R"doc()doc";

static const char *mkd_doc_sgl_math_float16_t_m_bits = R"doc()doc";

static const char *mkd_doc_sgl_math_float16_t_mantissa = R"doc()doc";

static const char *mkd_doc_sgl_math_float16_t_operator_add = R"doc()doc";

static const char *mkd_doc_sgl_math_float16_t_operator_add_2 = R"doc()doc";

static const char *mkd_doc_sgl_math_float16_t_operator_div = R"doc()doc";

static const char *mkd_doc_sgl_math_float16_t_operator_eq = R"doc()doc";

static const char *mkd_doc_sgl_math_float16_t_operator_float = R"doc()doc";

static const char *mkd_doc_sgl_math_float16_t_operator_ge = R"doc()doc";

static const char *mkd_doc_sgl_math_float16_t_operator_gt = R"doc()doc";

static const char *mkd_doc_sgl_math_float16_t_operator_iadd = R"doc()doc";

static const char *mkd_doc_sgl_math_float16_t_operator_idiv = R"doc()doc";

static const char *mkd_doc_sgl_math_float16_t_operator_imul = R"doc()doc";

static const char *mkd_doc_sgl_math_float16_t_operator_isub = R"doc()doc";

static const char *mkd_doc_sgl_math_float16_t_operator_le = R"doc()doc";

static const char *mkd_doc_sgl_math_float16_t_operator_lt = R"doc()doc";

static const char *mkd_doc_sgl_math_float16_t_operator_mul = R"doc()doc";

static const char *mkd_doc_sgl_math_float16_t_operator_ne = R"doc()doc";

static const char *mkd_doc_sgl_math_float16_t_operator_sub = R"doc()doc";

static const char *mkd_doc_sgl_math_float16_t_operator_sub_2 = R"doc()doc";

static const char *mkd_doc_sgl_math_float16_t_toBits = R"doc()doc";

static const char *mkd_doc_sgl_math_float16_to_float32 = R"doc(Convert float16 bits to a float32 value (exact).)doc";

static const char *mkd_doc_sgl_math_float16_to_float32_2 =
R"doc(Convert an array of float16 bits to float32 values (exact). Uses F16C
on x86-64 when supported by the CPU.

Args:
    dst: Destination array of float32 values.
    src: Source array of float16 bits. Must not overlap with ``dst.``
    count: Number of values to convert.

)doc";

static const char *mkd_doc_sgl_math_float16_to_float32_soft =
R"doc(Portable float16 -> float32 conversion (exact). Prefer
float16_to_float32(). Based on "half_to_float" by Fabian Giesen
(public domain).

)doc";

static const char *mkd_doc_sgl_math_float32_to_float16 = R"doc(Convert a float32 value to float16 bits (round to nearest even).)doc";

static const char *mkd_doc_sgl_math_float32_to_float16_2 =
R"doc(Convert an array of float32 values to float16 bits (round to nearest
even). Uses F16C on x86-64 when supported by the CPU.

Args:
    dst: Destination array of float16 bits.
    src: Source array of float32 values. Must not overlap with
         ``dst.``
    count: Number of values to convert.

)doc";

static const char *mkd_doc_sgl_math_float32_to_float16_soft =
R"doc(Portable float32 -> float16 conversion (round to nearest even). Prefer
float32_to_float16(). Based on "float_to_half_fast3_rtne" by Fabian
Giesen (public domain).

)doc";

static const char *mkd_doc_sgl_math_floor = R"doc()doc";

static const char *mkd_doc_sgl_math_floor_2 = R"doc()doc";

static const char *mkd_doc_sgl_math_floor_3 = R"doc()doc";

static const char *mkd_doc_sgl_math_floor_4 = R"doc(floor)doc";

static const char *mkd_doc_sgl_math_fmod = R"doc()doc";

static const char *mkd_doc_sgl_math_fmod_2 = R"doc()doc";

static const char *mkd_doc_sgl_math_fmod_3 = R"doc()doc";

static const char *mkd_doc_sgl_math_fmod_4 = R"doc(fmod)doc";

static const char *mkd_doc_sgl_math_frac = R"doc()doc";

static const char *mkd_doc_sgl_math_frac_2 = R"doc()doc";

static const char *mkd_doc_sgl_math_frac_3 = R"doc()doc";

static const char *mkd_doc_sgl_math_frac_4 = R"doc(frac)doc";

static const char *mkd_doc_sgl_math_ge = R"doc(Component-wise >= comparison.)doc";

static const char *mkd_doc_sgl_math_ge_2 = R"doc(Component-wise >= comparison (vector-scalar).)doc";

static const char *mkd_doc_sgl_math_ge_3 = R"doc(Component-wise >= comparison (scalar-vector).)doc";

static const char *mkd_doc_sgl_math_gt = R"doc(Component-wise > comparison.)doc";

static const char *mkd_doc_sgl_math_gt_2 = R"doc(Component-wise > comparison (vector-scalar).)doc";

static const char *mkd_doc_sgl_math_gt_3 = R"doc(Component-wise > comparison (scalar-vector).)doc";

static const char *mkd_doc_sgl_math_inverse = R"doc(Compute inverse of a 2x2 matrix.)doc";

static const char *mkd_doc_sgl_math_inverse_2 = R"doc(Compute inverse of a 3x3 matrix.)doc";

static const char *mkd_doc_sgl_math_inverse_3 = R"doc(Compute inverse of a 4x4 matrix.)doc";

static const char *mkd_doc_sgl_math_inverse_4 = R"doc(inverse)doc";

static const char *mkd_doc_sgl_math_isfinite = R"doc(isfinite)doc";

static const char *mkd_doc_sgl_math_isfinite_2 = R"doc()doc";

static const char *mkd_doc_sgl_math_isfinite_3 = R"doc()doc";

static const char *mkd_doc_sgl_math_isfinite_4 = R"doc()doc";

static const char *mkd_doc_sgl_math_isfinite_5 = R"doc()doc";

static const char *mkd_doc_sgl_math_isfinite_6 = R"doc(isfinite)doc";

static const char *mkd_doc_sgl_math_isinf = R"doc(isinf)doc";

static const char *mkd_doc_sgl_math_isinf_2 = R"doc()doc";

static const char *mkd_doc_sgl_math_isinf_3 = R"doc()doc";

static const char *mkd_doc_sgl_math_isinf_4 = R"doc()doc";

static const char *mkd_doc_sgl_math_isinf_5 = R"doc()doc";

static const char *mkd_doc_sgl_math_isinf_6 = R"doc(isinf)doc";

static const char *mkd_doc_sgl_math_isnan = R"doc(isnan)doc";

static const char *mkd_doc_sgl_math_isnan_2 = R"doc()doc";

static const char *mkd_doc_sgl_math_isnan_3 = R"doc()doc";

static const char *mkd_doc_sgl_math_isnan_4 = R"doc()doc";

static const char *mkd_doc_sgl_math_isnan_5 = R"doc()doc";

static const char *mkd_doc_sgl_math_isnan_6 = R"doc(isnan)doc";

static const char *mkd_doc_sgl_math_le = R"doc(Component-wise <= comparison.)doc";

static const char *mkd_doc_sgl_math_le_2 = R"doc(Component-wise <= comparison (vector-scalar).)doc";

static const char *mkd_doc_sgl_math_le_3 = R"doc(Component-wise <= comparison (scalar-vector).)doc";

static const char *mkd_doc_sgl_math_length = R"doc(length)doc";

static const char *mkd_doc_sgl_math_length_2 = R"doc(length)doc";

static const char *mkd_doc_sgl_math_lerp = R"doc(Linear interpolation.)doc";

static const char *mkd_doc_sgl_math_lerp_2 = R"doc()doc";

static const char *mkd_doc_sgl_math_lerp_3 = R"doc()doc";

static const char *mkd_doc_sgl_math_lerp_4 = R"doc()doc";

static const char *mkd_doc_sgl_math_lerp_5 = R"doc(lerp)doc";

static const char *mkd_doc_sgl_math_lerp_6 = R"doc()doc";

static const char *mkd_doc_sgl_math_linear_to_srgb = R"doc()doc";

static const char *mkd_doc_sgl_math_linear_to_srgb_2 = R"doc()doc";

static const char *mkd_doc_sgl_math_log = R"doc()doc";

static const char *mkd_doc_sgl_math_log_2 = R"doc()doc";

static const char *mkd_doc_sgl_math_log_3 = R"doc()doc";

static const char *mkd_doc_sgl_math_log_4 = R"doc()doc";

static const char *mkd_doc_sgl_math_log_5 = R"doc(log)doc";

static const char *mkd_doc_sgl_math_log10 = R"doc()doc";

static const char *mkd_doc_sgl_math_log10_2 = R"doc()doc";

static const char *mkd_doc_sgl_math_log10_3 = R"doc()doc";

static const char *mkd_doc_sgl_math_log10_4 = R"doc(log10)doc";

static const char *mkd_doc_sgl_math_log2 = R"doc()doc";

static const char *mkd_doc_sgl_math_log2_2 = R"doc()doc";

static const char *mkd_doc_sgl_math_log2_3 = R"doc()doc";

static const char *mkd_doc_sgl_math_log2_4 = R"doc(log2)doc";

static const char *mkd_doc_sgl_math_lt = R"doc(Component-wise < comparison.)doc";

static const char *mkd_doc_sgl_math_lt_2 = R"doc(Component-wise < comparison (vector-scalar).)doc";

static const char *mkd_doc_sgl_math_lt_3 = R"doc(Component-wise < comparison (scalar-vector).)doc";

static const char *mkd_doc_sgl_math_matrix =
R"doc(Matrix type with row-major storage.

The semantics are aligned with Slang:
- Row major storage - Math operators are element-wise (e.g. +, -, *,
  /) - Free standing functions for matrix operations (e.g. mul(),
  transpose(), etc.)

Template Args:
    T: Scalar type
    RowCount: Number of rows (1-4)
    ColCount: Number of columns (1-4))doc";

static const char *mkd_doc_sgl_math_matrix_4x4_from_3x4 = R"doc()doc";

static const char *mkd_doc_sgl_math_matrix_Form = R"doc()doc";

static const char *mkd_doc_sgl_math_matrix_Form_Identity = R"doc()doc";

static const char *mkd_doc_sgl_math_matrix_Form_Undefined = R"doc()doc";

static const char *mkd_doc_sgl_math_matrix_Form_Zeros = R"doc()doc";

static const char *mkd_doc_sgl_math_matrix_data = R"doc()doc";

static const char *mkd_doc_sgl_math_matrix_data_2 = R"doc()doc";

static const char *mkd_doc_sgl_math_matrix_from_coefficients = R"doc(Creates a matrix from coefficients in row-major order.)doc";

static const char *mkd_doc_sgl_math_matrix_from_columns = R"doc(Creates a matrix from column vectors.)doc";

static const char *mkd_doc_sgl_math_matrix_from_columns_2 = R"doc(Creates a matrix from column vectors.)doc";

static const char *mkd_doc_sgl_math_matrix_from_columns_3 = R"doc(Creates a matrix from column vectors.)doc";

static const char *mkd_doc_sgl_math_matrix_from_columns_4 = R"doc(Creates a matrix from column vectors.)doc";

static const char *mkd_doc_sgl_math_matrix_from_diagonal = R"doc(Creates a square matrix from a diagonal vector.)doc";

static const char *mkd_doc_sgl_math_matrix_from_look_at =
R"doc(Build a look-at matrix. If right handed, forward direction is mapped
onto -Z axis. If left handed, forward direction is mapped onto +Z
axis.

Args:
    eye: Eye position
    center: Center position
    up: Up vector
    handedness: Coordinate system handedness.

)doc";

static const char *mkd_doc_sgl_math_matrix_from_quat = R"doc()doc";

static const char *mkd_doc_sgl_math_matrix_from_rotation = R"doc(Creates a rotation matrix from an angle and an axis.)doc";

static const char *mkd_doc_sgl_math_matrix_from_rotation_2d = R"doc(Creates a 2D rotation matrix from an angle.)doc";

static const char *mkd_doc_sgl_math_matrix_from_rotation_x = R"doc(Creates a rotation matrix around the X-axis.)doc";

static const char *mkd_doc_sgl_math_matrix_from_rotation_xyz = R"doc(Creates a rotation matrix (X * Y * Z).)doc";

static const char *mkd_doc_sgl_math_matrix_from_rotation_xyz_2 = R"doc()doc";

static const char *mkd_doc_sgl_math_matrix_from_rotation_y = R"doc(Creates a rotation matrix around the Y-axis.)doc";

static const char *mkd_doc_sgl_math_matrix_from_rotation_z = R"doc(Creates a rotation matrix around the Z-axis.)doc";

static const char *mkd_doc_sgl_math_matrix_from_scaling = R"doc(Creates a scaling matrix.)doc";

static const char *mkd_doc_sgl_math_matrix_from_scaling_2d = R"doc(Creates a scaling matrix.)doc";

static const char *mkd_doc_sgl_math_matrix_from_translation = R"doc(Creates a translation matrix.)doc";

static const char *mkd_doc_sgl_math_matrix_from_translation_2d = R"doc(Creates a translation matrix.)doc";

static const char *mkd_doc_sgl_math_matrix_get_col = R"doc()doc";

static const char *mkd_doc_sgl_math_matrix_get_row = R"doc()doc";

static const char *mkd_doc_sgl_math_matrix_get_row_2 = R"doc()doc";

static const char *mkd_doc_sgl_math_matrix_identity = R"doc(Identity matrix.)doc";

static const char *mkd_doc_sgl_math_matrix_m_rows = R"doc()doc";

static const char *mkd_doc_sgl_math_matrix_matrix = R"doc()doc";

static const char *mkd_doc_sgl_math_matrix_matrix_2 = R"doc()doc";

static const char *mkd_doc_sgl_math_matrix_matrix_3 = R"doc()doc";

static const char *mkd_doc_sgl_math_matrix_matrix_4 = R"doc()doc";

static const char *mkd_doc_sgl_math_matrix_matrix_5 = R"doc()doc";

static const char *mkd_doc_sgl_math_matrix_matrix_6 =
R"doc(Construct matrix from another matrix with different dimensions. In
HLSL/Slang, destination matrix must be equal or smaller than source
matrix. In sgl, destination matrix can be larger than source matrix
(initialized with identity).

)doc";

static const char *mkd_doc_sgl_math_matrix_matrix_7 = R"doc()doc";

static const char *mkd_doc_sgl_math_matrix_operator_array = R"doc()doc";

static const char *mkd_doc_sgl_math_matrix_operator_array_2 = R"doc()doc";

static const char *mkd_doc_sgl_math_matrix_operator_assign = R"doc()doc";

static const char *mkd_doc_sgl_math_matrix_operator_assign_2 = R"doc()doc";

static const char *mkd_doc_sgl_math_matrix_operator_assign_3 = R"doc()doc";

static const char *mkd_doc_sgl_math_matrix_set_col = R"doc()doc";

static const char *mkd_doc_sgl_math_matrix_set_row = R"doc()doc";

static const char *mkd_doc_sgl_math_matrix_zeros = R"doc(Zero matrix.)doc";

static const char *mkd_doc_sgl_math_max = R"doc()doc";

static const char *mkd_doc_sgl_math_max_2 = R"doc(max)doc";

static const char *mkd_doc_sgl_math_min = R"doc()doc";

static const char *mkd_doc_sgl_math_min_2 = R"doc(min)doc";

static const char *mkd_doc_sgl_math_mul = R"doc(Multiply matrix and matrix.)doc";

static const char *mkd_doc_sgl_math_mul_2 = R"doc(Multiply matrix and vector. Vector is treated as a column vector.)doc";

static const char *mkd_doc_sgl_math_mul_3 = R"doc(Multiply vector and matrix. Vector is treated as a row vector.)doc";

static const char *mkd_doc_sgl_math_mul_4 = R"doc(Multiply quaternion with another quaternion.)doc";

static const char *mkd_doc_sgl_math_mul_5 = R"doc(Multiply quaternion and 3 component vector.)doc";

static const char *mkd_doc_sgl_math_ne = R"doc(Component-wise != comparison.)doc";

static const char *mkd_doc_sgl_math_ne_2 = R"doc(Component-wise != comparison.)doc";

static const char *mkd_doc_sgl_math_ne_3 = R"doc(Component-wise != comparison (vector-scalar).)doc";

static const char *mkd_doc_sgl_math_ne_4 = R"doc(Component-wise != comparison (scalar-vector).)doc";

static const char *mkd_doc_sgl_math_none = R"doc()doc";

static const char *mkd_doc_sgl_math_none_2 = R"doc()doc";

static const char *mkd_doc_sgl_math_none_3 = R"doc()doc";

static const char *mkd_doc_sgl_math_none_4 = R"doc()doc";

static const char *mkd_doc_sgl_math_normalize = R"doc(normalize)doc";

static const char *mkd_doc_sgl_math_normalize_2 = R"doc(normalize)doc";

static const char *mkd_doc_sgl_math_operator = R"doc(Binary ^ operator)doc";

static const char *mkd_doc_sgl_math_operator_2 = R"doc(Binary ^ operator)doc";

static const char *mkd_doc_sgl_math_operator_3 = R"doc(Binary ^ operator)doc";

static const char *mkd_doc_sgl_math_operator_add = R"doc(Unary plus operator)doc";

static const char *mkd_doc_sgl_math_operator_add_2 = R"doc(Binary + operator)doc";

static const char *mkd_doc_sgl_math_operator_add_3 = R"doc(Binary + operator)doc";

static const char *mkd_doc_sgl_math_operator_add_4 = R"doc(Binary + operator)doc";

static const char *mkd_doc_sgl_math_operator_add_5 = R"doc(Unary plus operator)doc";

static const char *mkd_doc_sgl_math_operator_add_6 = R"doc(Binary + operator)doc";

static const char *mkd_doc_sgl_math_operator_add_7 = R"doc(Binary + operator)doc";

static const char *mkd_doc_sgl_math_operator_add_8 = R"doc(Binary + operator)doc";

static const char *mkd_doc_sgl_math_operator_band = R"doc(Binary & operator)doc";

static const char *mkd_doc_sgl_math_operator_band_2 = R"doc(Binary & operator)doc";

static const char *mkd_doc_sgl_math_operator_band_3 = R"doc(Binary & operator)doc";

static const char *mkd_doc_sgl_math_operator_bnot = R"doc(Unary not operator)doc";

static const char *mkd_doc_sgl_math_operator_bor = R"doc(Binary | operator)doc";

static const char *mkd_doc_sgl_math_operator_bor_2 = R"doc(Binary | operator)doc";

static const char *mkd_doc_sgl_math_operator_bor_3 = R"doc(Binary | operator)doc";

static const char *mkd_doc_sgl_math_operator_div = R"doc(Binary / operator)doc";

static const char *mkd_doc_sgl_math_operator_div_2 = R"doc(Binary / operator)doc";

static const char *mkd_doc_sgl_math_operator_div_3 = R"doc(Binary / operator)doc";

static const char *mkd_doc_sgl_math_operator_div_4 = R"doc(Binary / operator)doc";

static const char *mkd_doc_sgl_math_operator_eq = R"doc(Equality operator.)doc";

static const char *mkd_doc_sgl_math_operator_eq_2 = R"doc(Equality operator.)doc";

static const char *mkd_doc_sgl_math_operator_eq_3 = R"doc(Equality operator.)doc";

static const char *mkd_doc_sgl_math_operator_h = R"doc(h suffix for "half float" literals.)doc";

static const char *mkd_doc_sgl_math_operator_iadd = R"doc(+= assignment operator)doc";

static const char *mkd_doc_sgl_math_operator_iadd_2 = R"doc(+= assignment operator)doc";

static const char *mkd_doc_sgl_math_operator_iand = R"doc(&= assignment operator)doc";

static const char *mkd_doc_sgl_math_operator_iand_2 = R"doc(&= assignment operator)doc";

static const char *mkd_doc_sgl_math_operator_idiv = R"doc(/= assignment operator)doc";

static const char *mkd_doc_sgl_math_operator_idiv_2 = R"doc(/= assignment operator)doc";

static const char *mkd_doc_sgl_math_operator_ilshift = R"doc(<<= assignment operator)doc";

static const char *mkd_doc_sgl_math_operator_ilshift_2 = R"doc(<<= assignment operator)doc";

static const char *mkd_doc_sgl_math_operator_imod = R"doc(%= assignment operator)doc";

static const char *mkd_doc_sgl_math_operator_imod_2 = R"doc(%= assignment operator)doc";

static const char *mkd_doc_sgl_math_operator_imul = R"doc(*= assignment operator)doc";

static const char *mkd_doc_sgl_math_operator_imul_2 = R"doc(*= assignment operator)doc";

static const char *mkd_doc_sgl_math_operator_ior = R"doc(|= assignment operator)doc";

static const char *mkd_doc_sgl_math_operator_ior_2 = R"doc(|= assignment operator)doc";

static const char *mkd_doc_sgl_math_operator_irshift = R"doc(>>= assignment operator)doc";

static const char *mkd_doc_sgl_math_operator_irshift_2 = R"doc(>>= assignment operator)doc";

static const char *mkd_doc_sgl_math_operator_isub = R"doc(-= assignment operator)doc";

static const char *mkd_doc_sgl_math_operator_isub_2 = R"doc(-= assignment operator)doc";

static const char *mkd_doc_sgl_math_operator_ixor = R"doc(^= assignment operator)doc";

static const char *mkd_doc_sgl_math_operator_ixor_2 = R"doc(^= assignment operator)doc";

static const char *mkd_doc_sgl_math_operator_land = R"doc(Binary && operator)doc";

static const char *mkd_doc_sgl_math_operator_land_2 = R"doc(Binary && operator)doc";

static const char *mkd_doc_sgl_math_operator_land_3 = R"doc(Binary && operator)doc";

static const char *mkd_doc_sgl_math_operator_le = R"doc(Lexicographic three-way operator.)doc";

static const char *mkd_doc_sgl_math_operator_le_2 = R"doc(Lexicographic three-way operator.)doc";

static const char *mkd_doc_sgl_math_operator_le_3 = R"doc(Lexicographic three-way operator.)doc";

static const char *mkd_doc_sgl_math_operator_lnot = R"doc(Unary not operator)doc";

static const char *mkd_doc_sgl_math_operator_lor = R"doc(Binary || operator)doc";

static const char *mkd_doc_sgl_math_operator_lor_2 = R"doc(Binary || operator)doc";

static const char *mkd_doc_sgl_math_operator_lor_3 = R"doc(Binary || operator)doc";

static const char *mkd_doc_sgl_math_operator_lshift = R"doc(Binary << operator)doc";

static const char *mkd_doc_sgl_math_operator_lshift_2 = R"doc(Binary << operator)doc";

static const char *mkd_doc_sgl_math_operator_lshift_3 = R"doc(Binary << operator)doc";

static const char *mkd_doc_sgl_math_operator_mod = R"doc(Binary % operator)doc";

static const char *mkd_doc_sgl_math_operator_mod_2 = R"doc(Binary % operator)doc";

static const char *mkd_doc_sgl_math_operator_mod_3 = R"doc(Binary % operator)doc";

static const char *mkd_doc_sgl_math_operator_mul = R"doc(Binary * operator)doc";

static const char *mkd_doc_sgl_math_operator_mul_2 = R"doc(Binary * operator)doc";

static const char *mkd_doc_sgl_math_operator_mul_3 = R"doc(Binary * operator)doc";

static const char *mkd_doc_sgl_math_operator_mul_4 = R"doc(Binary * operator)doc";

static const char *mkd_doc_sgl_math_operator_mul_5 = R"doc(Binary * operator)doc";

static const char *mkd_doc_sgl_math_operator_mul_6 = R"doc(Binary * operator)doc";

static const char *mkd_doc_sgl_math_operator_rshift = R"doc(Binary >> operator)doc";

static const char *mkd_doc_sgl_math_operator_rshift_2 = R"doc(Binary >> operator)doc";

static const char *mkd_doc_sgl_math_operator_rshift_3 = R"doc(Binary >> operator)doc";

static const char *mkd_doc_sgl_math_operator_sub = R"doc(Unary minus operator)doc";

static const char *mkd_doc_sgl_math_operator_sub_2 = R"doc(Binary - operator)doc";

static const char *mkd_doc_sgl_math_operator_sub_3 = R"doc(Binary - operator)doc";

static const char *mkd_doc_sgl_math_operator_sub_4 = R"doc(Binary - operator)doc";

static const char *mkd_doc_sgl_math_operator_sub_5 = R"doc(Unary minus operator)doc";

static const char *mkd_doc_sgl_math_operator_sub_6 = R"doc(Binary - operator)doc";

static const char *mkd_doc_sgl_math_operator_sub_7 = R"doc(Binary - operator)doc";

static const char *mkd_doc_sgl_math_operator_sub_8 = R"doc(Binary - operator)doc";

static const char *mkd_doc_sgl_math_ortho =
R"doc(Creates a right-handed orthographic projection matrix. Depth is mapped
to [0, 1].

)doc";

static const char *mkd_doc_sgl_math_perspective =
R"doc(Creates a right-handed perspective projection matrix. Depth is mapped
to [0, 1]. The aspect ratio must be finite and positive.

)doc";

static const char *mkd_doc_sgl_math_pitch = R"doc(Returns pitch value of euler angles expressed in radians.)doc";

static const char *mkd_doc_sgl_math_pow = R"doc()doc";

static const char *mkd_doc_sgl_math_pow_2 = R"doc()doc";

static const char *mkd_doc_sgl_math_pow_3 = R"doc()doc";

static const char *mkd_doc_sgl_math_pow_4 = R"doc(pow)doc";

static const char *mkd_doc_sgl_math_quat =
R"doc(Quaternion type.

A quaternion is an expression of the form:

q = w + xi + yj + zk

where w, x, y, and z are real numbers and i, j, and k are the
imaginary units.

The quaternion is normalized if: w^2 + x^2 + y^2 + z^2 = 1

Quaternions are stored as (x, y, z, w) to make them better for interop
with the GPU.

Comparison operators (==, !=, <, etc.) return a single bool for STL
compatibility. Use eq(), ne(), etc. for component-wise comparisons.

Template Args:
    T: Scalar type)doc";

static const char *mkd_doc_sgl_math_quat_from_angle_axis =
R"doc(Build a quaternion from an angle and a normalized axis.

Args:
    angle: Angle expressed in radians.
    axis: Axis of the quaternion (must be normalized).

)doc";

static const char *mkd_doc_sgl_math_quat_from_euler_angles = R"doc(Build a quaternion from euler angles (pitch, yaw, roll), in radians.)doc";

static const char *mkd_doc_sgl_math_quat_from_look_at =
R"doc(Build a look-at quaternion. If right handed, forward direction is
mapped onto -Z axis. If left handed, forward direction is mapped onto
+Z axis.

Args:
    dir: Forward direction (must to be normalized).
    up: Up vector (must be normalized).
    handedness: Coordinate system handedness.

)doc";

static const char *mkd_doc_sgl_math_quat_from_matrix = R"doc(Construct a quaternion from a 3x3 rotation matrix.)doc";

static const char *mkd_doc_sgl_math_quat_from_rotation_between_vectors =
R"doc(Compute the rotation between two vectors.

Args:
    from: From vector (must to be normalized).
    to: To vector (must to be normalized).

)doc";

static const char *mkd_doc_sgl_math_quat_identity = R"doc(Identity quaternion.)doc";

static const char *mkd_doc_sgl_math_quat_operator_array = R"doc()doc";

static const char *mkd_doc_sgl_math_quat_operator_array_2 = R"doc()doc";

static const char *mkd_doc_sgl_math_quat_quat = R"doc()doc";

static const char *mkd_doc_sgl_math_quat_quat_2 = R"doc()doc";

static const char *mkd_doc_sgl_math_quat_quat_3 = R"doc()doc";

static const char *mkd_doc_sgl_math_quat_quat_4 = R"doc()doc";

static const char *mkd_doc_sgl_math_quat_w = R"doc()doc";

static const char *mkd_doc_sgl_math_quat_x = R"doc()doc";

static const char *mkd_doc_sgl_math_quat_y = R"doc()doc";

static const char *mkd_doc_sgl_math_quat_z = R"doc()doc";

static const char *mkd_doc_sgl_math_radians = R"doc()doc";

static const char *mkd_doc_sgl_math_radians_2 = R"doc()doc";

static const char *mkd_doc_sgl_math_radians_3 = R"doc()doc";

static const char *mkd_doc_sgl_math_radians_4 = R"doc(radians)doc";

static const char *mkd_doc_sgl_math_rcp = R"doc()doc";

static const char *mkd_doc_sgl_math_rcp_2 = R"doc()doc";

static const char *mkd_doc_sgl_math_rcp_3 = R"doc()doc";

static const char *mkd_doc_sgl_math_rcp_4 = R"doc(rcp)doc";

static const char *mkd_doc_sgl_math_reflect = R"doc(reflect)doc";

static const char *mkd_doc_sgl_math_roll = R"doc(Returns roll value of euler angles expressed in radians.)doc";

static const char *mkd_doc_sgl_math_rotate = R"doc(Apply a rotation around an axis to a 4x4 matrix.)doc";

static const char *mkd_doc_sgl_math_rotate_2d = R"doc(Apply a 2d rotation to a 3x3 matrix.)doc";

static const char *mkd_doc_sgl_math_round = R"doc()doc";

static const char *mkd_doc_sgl_math_round_2 = R"doc()doc";

static const char *mkd_doc_sgl_math_round_3 = R"doc()doc";

static const char *mkd_doc_sgl_math_round_4 = R"doc(round)doc";

static const char *mkd_doc_sgl_math_rsqrt = R"doc()doc";

static const char *mkd_doc_sgl_math_rsqrt_2 = R"doc()doc";

static const char *mkd_doc_sgl_math_rsqrt_3 = R"doc()doc";

static const char *mkd_doc_sgl_math_rsqrt_4 = R"doc(rsqrt)doc";

static const char *mkd_doc_sgl_math_saturate = R"doc()doc";

static const char *mkd_doc_sgl_math_saturate_2 = R"doc()doc";

static const char *mkd_doc_sgl_math_saturate_3 = R"doc()doc";

static const char *mkd_doc_sgl_math_saturate_4 = R"doc(saturate)doc";

static const char *mkd_doc_sgl_math_scale = R"doc(Apply a scale to a 4x4 matrix.)doc";

static const char *mkd_doc_sgl_math_scale_2d = R"doc(Apply a scale to a 3x3 matrix.)doc";

static const char *mkd_doc_sgl_math_select = R"doc()doc";

static const char *mkd_doc_sgl_math_select_2 = R"doc()doc";

static const char *mkd_doc_sgl_math_sign = R"doc()doc";

static const char *mkd_doc_sgl_math_sign_2 = R"doc(sign)doc";

static const char *mkd_doc_sgl_math_sin = R"doc()doc";

static const char *mkd_doc_sgl_math_sin_2 = R"doc()doc";

static const char *mkd_doc_sgl_math_sin_3 = R"doc()doc";

static const char *mkd_doc_sgl_math_sin_4 = R"doc(sin)doc";

static const char *mkd_doc_sgl_math_sinh = R"doc()doc";

static const char *mkd_doc_sgl_math_sinh_2 = R"doc()doc";

static const char *mkd_doc_sgl_math_sinh_3 = R"doc()doc";

static const char *mkd_doc_sgl_math_sinh_4 = R"doc(sinh)doc";

static const char *mkd_doc_sgl_math_slerp = R"doc(Spherical linear interpolation.)doc";

static const char *mkd_doc_sgl_math_smoothstep = R"doc()doc";

static const char *mkd_doc_sgl_math_smoothstep_2 = R"doc(smoothstep)doc";

static const char *mkd_doc_sgl_math_sqrt = R"doc()doc";

static const char *mkd_doc_sgl_math_sqrt_2 = R"doc()doc";

static const char *mkd_doc_sgl_math_sqrt_3 = R"doc()doc";

static const char *mkd_doc_sgl_math_sqrt_4 = R"doc(sqrt)doc";

static const char *mkd_doc_sgl_math_srgb_to_linear = R"doc()doc";

static const char *mkd_doc_sgl_math_srgb_to_linear_2 = R"doc()doc";

static const char *mkd_doc_sgl_math_step = R"doc()doc";

static const char *mkd_doc_sgl_math_step_2 = R"doc()doc";

static const char *mkd_doc_sgl_math_step_3 = R"doc()doc";

static const char *mkd_doc_sgl_math_step_4 = R"doc(step)doc";

static const char *mkd_doc_sgl_math_tan = R"doc()doc";

static const char *mkd_doc_sgl_math_tan_2 = R"doc()doc";

static const char *mkd_doc_sgl_math_tan_3 = R"doc()doc";

static const char *mkd_doc_sgl_math_tan_4 = R"doc(tan)doc";

static const char *mkd_doc_sgl_math_tanh = R"doc()doc";

static const char *mkd_doc_sgl_math_tanh_2 = R"doc()doc";

static const char *mkd_doc_sgl_math_tanh_3 = R"doc()doc";

static const char *mkd_doc_sgl_math_tanh_4 = R"doc(tanh)doc";

static const char *mkd_doc_sgl_math_to_string = R"doc()doc";

static const char *mkd_doc_sgl_math_to_string_2 = R"doc()doc";

static const char *mkd_doc_sgl_math_to_string_3 = R"doc()doc";

static const char *mkd_doc_sgl_math_to_string_4 = R"doc()doc";

static const char *mkd_doc_sgl_math_to_string_5 = R"doc()doc";

static const char *mkd_doc_sgl_math_to_string_6 = R"doc()doc";

static const char *mkd_doc_sgl_math_to_string_7 = R"doc()doc";

static const char *mkd_doc_sgl_math_to_string_8 = R"doc()doc";

static const char *mkd_doc_sgl_math_to_string_9 = R"doc()doc";

static const char *mkd_doc_sgl_math_to_string_10 = R"doc(Convert vector to string.)doc";

static const char *mkd_doc_sgl_math_transform_point =
R"doc(Transform a point by a 4x4 matrix. The point is treated as a column
vector with a 1 in the 4th component.

)doc";

static const char *mkd_doc_sgl_math_transform_vector = R"doc(Transform a vector by a 3x3 matrix.)doc";

static const char *mkd_doc_sgl_math_transform_vector_2 =
R"doc(Transform a vector by a 4x4 matrix. The vector is treated as a column
vector with a 0 in the 4th component.

)doc";

static const char *mkd_doc_sgl_math_transform_vector_3 = R"doc(Transform a vector by a quaternion.)doc";

static const char *mkd_doc_sgl_math_translate = R"doc(Apply a translation to a 4x4 matrix.)doc";

static const char *mkd_doc_sgl_math_translate_2d = R"doc(Apply a 2D translation to a 3x3 matrix.)doc";

static const char *mkd_doc_sgl_math_transpose = R"doc(Transpose a matrix.)doc";

static const char *mkd_doc_sgl_math_trunc = R"doc()doc";

static const char *mkd_doc_sgl_math_trunc_2 = R"doc()doc";

static const char *mkd_doc_sgl_math_trunc_3 = R"doc()doc";

static const char *mkd_doc_sgl_math_trunc_4 = R"doc(trunc)doc";

static const char *mkd_doc_sgl_math_yaw = R"doc(Returns yaw value of euler angles expressed in radians.)doc";

static const char *mkd_doc_sgl_modulo = R"doc(Returns always positive modulo value.)doc";

static const char *mkd_doc_sgl_narrow_cast = R"doc()doc";

static const char *mkd_doc_sgl_object_init_py =
R"doc(Install Python reference counting handlers

The `Object` class is designed so that the dependency on Python is
*optional*: the code compiles in ordinary C++ projects, in which case
the Python reference counting functionality will simply not be used.

Python binding code must invoke `object_init_py` and provide functions
that can be used to increase/decrease/get the Python reference count
of an instance (i.e., `Py_INCREF` / `Py_DECREF` / `Py_REFCNT`).

)doc";

static const char *mkd_doc_sgl_operator_band = R"doc()doc";

static const char *mkd_doc_sgl_operator_band_2 = R"doc()doc";

static const char *mkd_doc_sgl_operator_band_3 = R"doc()doc";

static const char *mkd_doc_sgl_operator_band_4 = R"doc()doc";

static const char *mkd_doc_sgl_operator_band_5 = R"doc()doc";

static const char *mkd_doc_sgl_operator_band_6 = R"doc()doc";

static const char *mkd_doc_sgl_operator_band_7 = R"doc()doc";

static const char *mkd_doc_sgl_operator_band_8 = R"doc()doc";

static const char *mkd_doc_sgl_operator_band_9 = R"doc()doc";

static const char *mkd_doc_sgl_operator_band_10 = R"doc()doc";

static const char *mkd_doc_sgl_operator_band_11 = R"doc()doc";

static const char *mkd_doc_sgl_operator_band_12 = R"doc()doc";

static const char *mkd_doc_sgl_operator_band_13 = R"doc()doc";

static const char *mkd_doc_sgl_operator_band_14 = R"doc()doc";

static const char *mkd_doc_sgl_operator_band_15 = R"doc()doc";

static const char *mkd_doc_sgl_operator_bnot = R"doc()doc";

static const char *mkd_doc_sgl_operator_bnot_2 = R"doc()doc";

static const char *mkd_doc_sgl_operator_bnot_3 = R"doc()doc";

static const char *mkd_doc_sgl_operator_bnot_4 = R"doc()doc";

static const char *mkd_doc_sgl_operator_bnot_5 = R"doc()doc";

static const char *mkd_doc_sgl_operator_bnot_6 = R"doc()doc";

static const char *mkd_doc_sgl_operator_bnot_7 = R"doc()doc";

static const char *mkd_doc_sgl_operator_bnot_8 = R"doc()doc";

static const char *mkd_doc_sgl_operator_bnot_9 = R"doc()doc";

static const char *mkd_doc_sgl_operator_bnot_10 = R"doc()doc";

static const char *mkd_doc_sgl_operator_bnot_11 = R"doc()doc";

static const char *mkd_doc_sgl_operator_bnot_12 = R"doc()doc";

static const char *mkd_doc_sgl_operator_bnot_13 = R"doc()doc";

static const char *mkd_doc_sgl_operator_bnot_14 = R"doc()doc";

static const char *mkd_doc_sgl_operator_bnot_15 = R"doc()doc";

static const char *mkd_doc_sgl_operator_bor = R"doc()doc";

static const char *mkd_doc_sgl_operator_bor_2 = R"doc()doc";

static const char *mkd_doc_sgl_operator_bor_3 = R"doc()doc";

static const char *mkd_doc_sgl_operator_bor_4 = R"doc()doc";

static const char *mkd_doc_sgl_operator_bor_5 = R"doc()doc";

static const char *mkd_doc_sgl_operator_bor_6 = R"doc()doc";

static const char *mkd_doc_sgl_operator_bor_7 = R"doc()doc";

static const char *mkd_doc_sgl_operator_bor_8 = R"doc()doc";

static const char *mkd_doc_sgl_operator_bor_9 = R"doc()doc";

static const char *mkd_doc_sgl_operator_bor_10 = R"doc()doc";

static const char *mkd_doc_sgl_operator_bor_11 = R"doc()doc";

static const char *mkd_doc_sgl_operator_bor_12 = R"doc()doc";

static const char *mkd_doc_sgl_operator_bor_13 = R"doc()doc";

static const char *mkd_doc_sgl_operator_bor_14 = R"doc()doc";

static const char *mkd_doc_sgl_operator_bor_15 = R"doc()doc";

static const char *mkd_doc_sgl_operator_iand = R"doc()doc";

static const char *mkd_doc_sgl_operator_iand_2 = R"doc()doc";

static const char *mkd_doc_sgl_operator_iand_3 = R"doc()doc";

static const char *mkd_doc_sgl_operator_iand_4 = R"doc()doc";

static const char *mkd_doc_sgl_operator_iand_5 = R"doc()doc";

static const char *mkd_doc_sgl_operator_iand_6 = R"doc()doc";

static const char *mkd_doc_sgl_operator_iand_7 = R"doc()doc";

static const char *mkd_doc_sgl_operator_iand_8 = R"doc()doc";

static const char *mkd_doc_sgl_operator_iand_9 = R"doc()doc";

static const char *mkd_doc_sgl_operator_iand_10 = R"doc()doc";

static const char *mkd_doc_sgl_operator_iand_11 = R"doc()doc";

static const char *mkd_doc_sgl_operator_iand_12 = R"doc()doc";

static const char *mkd_doc_sgl_operator_iand_13 = R"doc()doc";

static const char *mkd_doc_sgl_operator_iand_14 = R"doc()doc";

static const char *mkd_doc_sgl_operator_iand_15 = R"doc()doc";

static const char *mkd_doc_sgl_operator_ior = R"doc()doc";

static const char *mkd_doc_sgl_operator_ior_2 = R"doc()doc";

static const char *mkd_doc_sgl_operator_ior_3 = R"doc()doc";

static const char *mkd_doc_sgl_operator_ior_4 = R"doc()doc";

static const char *mkd_doc_sgl_operator_ior_5 = R"doc()doc";

static const char *mkd_doc_sgl_operator_ior_6 = R"doc()doc";

static const char *mkd_doc_sgl_operator_ior_7 = R"doc()doc";

static const char *mkd_doc_sgl_operator_ior_8 = R"doc()doc";

static const char *mkd_doc_sgl_operator_ior_9 = R"doc()doc";

static const char *mkd_doc_sgl_operator_ior_10 = R"doc()doc";

static const char *mkd_doc_sgl_operator_ior_11 = R"doc()doc";

static const char *mkd_doc_sgl_operator_ior_12 = R"doc()doc";

static const char *mkd_doc_sgl_operator_ior_13 = R"doc()doc";

static const char *mkd_doc_sgl_operator_ior_14 = R"doc()doc";

static const char *mkd_doc_sgl_operator_ior_15 = R"doc()doc";

static const char *mkd_doc_sgl_platform_FileDialogFilter = R"doc()doc";

static const char *mkd_doc_sgl_platform_FileDialogFilter_FileDialogFilter = R"doc()doc";

static const char *mkd_doc_sgl_platform_FileDialogFilter_FileDialogFilter_2 = R"doc()doc";

static const char *mkd_doc_sgl_platform_FileDialogFilter_FileDialogFilter_3 = R"doc()doc";

static const char *mkd_doc_sgl_platform_FileDialogFilter_name = R"doc(Readable name (e.g. "JPEG").)doc";

static const char *mkd_doc_sgl_platform_FileDialogFilter_pattern = R"doc(File extension pattern (e.g. "*.jpg" or "*.jpg,*.jpeg").)doc";

static const char *mkd_doc_sgl_platform_MemoryStats = R"doc()doc";

static const char *mkd_doc_sgl_platform_MemoryStats_peak_rss = R"doc(Peak resident/working set size in bytes.)doc";

static const char *mkd_doc_sgl_platform_MemoryStats_rss = R"doc(Current resident/working set size in bytes.)doc";

static const char *mkd_doc_sgl_platform_MonitorInfo =
R"doc(Copied monitor information. Rectangles use (x, y, width, height) in
screen coordinates, which are not necessarily framebuffer pixels.)doc";

static const char *mkd_doc_sgl_platform_MonitorInfo_bounds = R"doc(Full monitor rectangle in virtual-desktop screen coordinates.)doc";

static const char *mkd_doc_sgl_platform_MonitorInfo_content_scale =
R"doc(Horizontal and vertical content scale relative to the platform default
DPI.)doc";

static const char *mkd_doc_sgl_platform_MonitorInfo_identifier = R"doc(Platform display identifier.)doc";

static const char *mkd_doc_sgl_platform_MonitorInfo_name = R"doc(Monitor name (not necessarily unique).)doc";

static const char *mkd_doc_sgl_platform_MonitorInfo_primary = R"doc(Whether this is the primary monitor.)doc";

static const char *mkd_doc_sgl_platform_MonitorInfo_work_area =
R"doc(Usable rectangle excluding taskbars and docks where supported by the
OS.)doc";

static const char *mkd_doc_sgl_platform_ResolvedStackFrame = R"doc()doc";

static const char *mkd_doc_sgl_platform_ResolvedStackFrame_address = R"doc()doc";

static const char *mkd_doc_sgl_platform_ResolvedStackFrame_line = R"doc()doc";

static const char *mkd_doc_sgl_platform_ResolvedStackFrame_module = R"doc()doc";

static const char *mkd_doc_sgl_platform_ResolvedStackFrame_offset = R"doc()doc";

static const char *mkd_doc_sgl_platform_ResolvedStackFrame_source = R"doc()doc";

static const char *mkd_doc_sgl_platform_ResolvedStackFrame_symbol = R"doc()doc";

static const char *mkd_doc_sgl_platform_app_data_directory = R"doc(The application data directory.)doc";

static const char *mkd_doc_sgl_platform_backtrace = R"doc(Generate a backtrace.)doc";

static const char *mkd_doc_sgl_platform_choose_folder_dialog =
R"doc(Show a folder selection dialog.

Returns:
    The selected folder path or nothing if the dialog was cancelled.

)doc";

static const char *mkd_doc_sgl_platform_create_junction = R"doc(Create a junction (soft link).)doc";

static const char *mkd_doc_sgl_platform_current_process_id = R"doc(Get the process ID of the current process.)doc";

static const char *mkd_doc_sgl_platform_current_thread_id = R"doc(Get the native platform identifier of the current thread.)doc";

static const char *mkd_doc_sgl_platform_debug_break = R"doc(Breaks in debugger (int 3 functionality).)doc";

static const char *mkd_doc_sgl_platform_delete_junction = R"doc(Delete a junction (sof link).)doc";

static const char *mkd_doc_sgl_platform_display_scale_factor =
R"doc(The average content scale of the primary display. Call on the main
thread. Returns 1 if window support or a desktop connection is
unavailable.

)doc";

static const char *mkd_doc_sgl_platform_executable_directory = R"doc(The current executable directory.)doc";

static const char *mkd_doc_sgl_platform_executable_name = R"doc(The current executable name.)doc";

static const char *mkd_doc_sgl_platform_executable_path = R"doc(The full path to the current executable.)doc";

static const char *mkd_doc_sgl_platform_format_stacktrace = R"doc(Convert resolved stack trace to a human readable string.)doc";

static const char *mkd_doc_sgl_platform_format_stacktrace_2 = R"doc(Convert resolved stack trace to a human readable string.)doc";

static const char *mkd_doc_sgl_platform_get_environment_variable = R"doc(Get the content of a system environment variable.)doc";

static const char *mkd_doc_sgl_platform_get_extension_from_path =
R"doc(Get the file extension from a path in lower-case and without the
leading '.' character.

)doc";

static const char *mkd_doc_sgl_platform_get_monitors =
R"doc(Query connected monitors on the main thread, including before creating
a window. Returns copied values that survive monitor disconnection and
window destruction. Throws if GLFW support or a desktop connection is
unavailable. Identifiers and monitor ordering must not be assumed
stable across display reconfiguration.

)doc";

static const char *mkd_doc_sgl_platform_get_proc_address = R"doc(Get a function pointer from a library.)doc";

static const char *mkd_doc_sgl_platform_has_extension =
R"doc(Check if a file path has a given file extension. Does a case-
insensitive comparison.

)doc";

static const char *mkd_doc_sgl_platform_home_directory = R"doc(The home directory.)doc";

static const char *mkd_doc_sgl_platform_is_debugger_present =
R"doc(Check if a debugger session is attached. Returns false if debugger
detection fails.

)doc";

static const char *mkd_doc_sgl_platform_is_python_active = R"doc(Check if the library is loaded from python.)doc";

static const char *mkd_doc_sgl_platform_is_same_path =
R"doc(Compares two paths in their weakly canonical form, returning true if
they match. Operator == on path does a string comparison, ignoring the
fact that windows paths are case insensitive. STL's equivalent
comparator throws when either of the paths does not exist. This
complements the two by allowing comparing non-existent paths, but at
the same time ignoring case on windows.

)doc";

static const char *mkd_doc_sgl_platform_load_shared_library = R"doc(Load a shared library.)doc";

static const char *mkd_doc_sgl_platform_memory_stats = R"doc(Get the current memory stats.)doc";

static const char *mkd_doc_sgl_platform_open_file_dialog =
R"doc(Show a file open dialog.

Args:
    filters: List of file filters.

Returns:
    The selected file path or nothing if the dialog was cancelled.

)doc";

static const char *mkd_doc_sgl_platform_page_size = R"doc(The page size of the system.)doc";

static const char *mkd_doc_sgl_platform_print_to_debug_window = R"doc(Print a message into the debug window.)doc";

static const char *mkd_doc_sgl_platform_project_directory =
R"doc(The project source directory. Note that this is only valid during
development.

)doc";

static const char *mkd_doc_sgl_platform_release_shared_library = R"doc(Release a shared library.)doc";

static const char *mkd_doc_sgl_platform_resolve_stacktrace = R"doc(Resolve a stack trace with symbol information.)doc";

static const char *mkd_doc_sgl_platform_runtime_directory =
R"doc(The runtime directory. This is the path where the sgl runtime library
(sgl.dll, libsgl.so or libsgl.dynlib) resides.

)doc";

static const char *mkd_doc_sgl_platform_save_file_dialog =
R"doc(Show a file save dialog.

Args:
    filters: List of file filters.

Returns:
    The selected file path or nothing if the dialog was cancelled.

)doc";

static const char *mkd_doc_sgl_platform_set_current_thread_name =
R"doc(Set the name of the current thread for debuggers and profilers.

Returns:
    True if the platform accepted the name.

)doc";

static const char *mkd_doc_sgl_platform_set_keyboard_interrupt_handler =
R"doc(Setup a callback function to be called when Ctrl-C is detected. Use
nullptr to remove handler.

)doc";

static const char *mkd_doc_sgl_platform_set_python_active = R"doc(Inform the platform that the library is loaded from python.)doc";

static const char *mkd_doc_sgl_platform_set_window_icon = R"doc(Set the window icon.)doc";

static const char *mkd_doc_sgl_platform_static_init = R"doc(Initialize the platform layer.)doc";

static const char *mkd_doc_sgl_platform_static_shutdown = R"doc(Shutdown the platform layer.)doc";

static const char *mkd_doc_sgl_pop_current_device =
R"doc(Pop the top device from the thread-local device stack. Throws if the
stack is empty.

Returns:
    The popped device.

)doc";

static const char *mkd_doc_sgl_pop_current_profiler = R"doc()doc";

static const char *mkd_doc_sgl_push_current_device =
R"doc(Push a device onto the thread-local current device stack.

Stores a raw pointer in the thread-local stack. Device::close() only
auto-pops if the device is on top of the stack; a closed device lower
in the stack stays on the stack (it is still a valid object, as long
as it is alive). The Device destructor removes any remaining entries
for that device from the stack of the thread it is destroyed on, so a
destroyed device is never returned by current_device() or
pop_current_device(). A device destroyed on a different thread than
the one that pushed it is not removed from the pushing thread's stack;
callers must pop it there before releasing the last reference.

Args:
    device: Device to push (must not be null).

)doc";

static const char *mkd_doc_sgl_push_current_profiler = R"doc()doc";

static const char *mkd_doc_sgl_query_nvrtc_architectures = R"doc()doc";

static const char *mkd_doc_sgl_ref =
R"doc(Reference counting helper.

The *ref* template is a simple wrapper to store a pointer to an
object. It takes care of increasing and decreasing the object's
reference count as needed. When the last reference goes out of scope,
the associated object will be deallocated.

This class follows similar semantics to the ``std::shared_ptr`` class
from the STL. In particular, we avoid implicit conversion to and from
raw pointers.)doc";

static const char *mkd_doc_sgl_ref_dec_ref = R"doc()doc";

static const char *mkd_doc_sgl_ref_get = R"doc(Return a pointer to the referenced object.)doc";

static const char *mkd_doc_sgl_ref_inc_ref = R"doc()doc";

static const char *mkd_doc_sgl_ref_m_ptr = R"doc()doc";

static const char *mkd_doc_sgl_ref_operator_T0 = R"doc(Return a pointer to the referenced object.)doc";

static const char *mkd_doc_sgl_ref_operator_assign = R"doc(Assign another reference into the current one.)doc";

static const char *mkd_doc_sgl_ref_operator_assign_2 = R"doc(Assign another convertible reference into the current one.)doc";

static const char *mkd_doc_sgl_ref_operator_assign_3 = R"doc(Move another reference into the current one.)doc";

static const char *mkd_doc_sgl_ref_operator_assign_4 = R"doc(Move another convertible reference into the current one.)doc";

static const char *mkd_doc_sgl_ref_operator_bool = R"doc(Check if the object is defined)doc";

static const char *mkd_doc_sgl_ref_operator_eq = R"doc(Compare this reference to another reference.)doc";

static const char *mkd_doc_sgl_ref_operator_eq_2 = R"doc(Compare this reference to a pointer.)doc";

static const char *mkd_doc_sgl_ref_operator_eq_3 = R"doc(Compare this reference to a null pointer.)doc";

static const char *mkd_doc_sgl_ref_operator_lt = R"doc(Compare this reference to another reference.)doc";

static const char *mkd_doc_sgl_ref_operator_lt_2 = R"doc(Compare this reference to a null pointer.)doc";

static const char *mkd_doc_sgl_ref_operator_mul = R"doc(Return a C++ reference to the referenced object.)doc";

static const char *mkd_doc_sgl_ref_operator_ne = R"doc(Compare this reference to another reference.)doc";

static const char *mkd_doc_sgl_ref_operator_ne_2 = R"doc(Compare this reference to a pointer.)doc";

static const char *mkd_doc_sgl_ref_operator_ne_3 = R"doc(Compare this reference to a null pointer.)doc";

static const char *mkd_doc_sgl_ref_operator_sub = R"doc(Access the object referenced by this reference.)doc";

static const char *mkd_doc_sgl_ref_ref = R"doc(Default constructor (nullptr).)doc";

static const char *mkd_doc_sgl_ref_ref_2 = R"doc(Construct a reference from a nullptr.)doc";

static const char *mkd_doc_sgl_ref_ref_3 = R"doc(Construct a reference from a convertible pointer.)doc";

static const char *mkd_doc_sgl_ref_ref_4 = R"doc(Copy constructor.)doc";

static const char *mkd_doc_sgl_ref_ref_5 = R"doc(Construct a reference from a convertible reference.)doc";

static const char *mkd_doc_sgl_ref_ref_6 = R"doc(Construct a reference from a pointer.)doc";

static const char *mkd_doc_sgl_ref_ref_7 = R"doc(Move constructor.)doc";

static const char *mkd_doc_sgl_ref_ref_8 = R"doc(Construct a reference by moving from a convertible reference.)doc";

static const char *mkd_doc_sgl_ref_reset = R"doc(Overwrite this reference with a pointer to another object)doc";

static const char *mkd_doc_sgl_ref_swap = R"doc(Swap this reference with another reference.)doc";

static const char *mkd_doc_sgl_refl_ArrayType = R"doc(Reflection type for sized or unsized arrays.)doc";

static const char *mkd_doc_sgl_refl_ArrayType_ArrayType = R"doc()doc";

static const char *mkd_doc_sgl_refl_ArrayType_any_generic_dims =
R"doc(Return true when this array or a nested array has unresolved
dimensions.

)doc";

static const char *mkd_doc_sgl_refl_ArrayType_array_dims = R"doc(Return the number of nested array dimensions.)doc";

static const char *mkd_doc_sgl_refl_ArrayType_array_shape = R"doc(Return all nested array dimensions from outermost to innermost.)doc";

static const char *mkd_doc_sgl_refl_ArrayType_class_name = R"doc()doc";

static const char *mkd_doc_sgl_refl_ArrayType_inner_element_type = R"doc(Return the non-array element type after unwrapping nested arrays.)doc";

static const char *mkd_doc_sgl_refl_ArrayType_is_generic = R"doc()doc";

static const char *mkd_doc_sgl_refl_ArrayType_m_num_elements = R"doc()doc";

static const char *mkd_doc_sgl_refl_ArrayType_num_elements =
R"doc(Return the element count for this array dimension, or 0 for unresolved
generic dimensions.

)doc";

static const char *mkd_doc_sgl_refl_ArrayType_vector_type_name = R"doc()doc";

static const char *mkd_doc_sgl_refl_ByteAddressBufferType = R"doc(Reflection type for byte-address buffer resources.)doc";

static const char *mkd_doc_sgl_refl_ByteAddressBufferType_ByteAddressBufferType = R"doc()doc";

static const char *mkd_doc_sgl_refl_ByteAddressBufferType_class_name = R"doc()doc";

static const char *mkd_doc_sgl_refl_CoopVecType = R"doc(Reflection type for cooperative vectors (CoopVec<T, N>).)doc";

static const char *mkd_doc_sgl_refl_CoopVecType_CoopVecType = R"doc()doc";

static const char *mkd_doc_sgl_refl_CoopVecType_class_name = R"doc()doc";

static const char *mkd_doc_sgl_refl_CoopVecType_is_generic = R"doc()doc";

static const char *mkd_doc_sgl_refl_CoopVecType_m_num_elements = R"doc()doc";

static const char *mkd_doc_sgl_refl_CoopVecType_num_elements = R"doc(Return the number of elements, or 0 for an unresolved generic size.)doc";

static const char *mkd_doc_sgl_refl_CoopVecType_scalar_type = R"doc(Return the scalar element type, or null if it is unresolved.)doc";

static const char *mkd_doc_sgl_refl_CoopVecType_slang_scalar_type =
R"doc(Return the low-level Slang scalar type id of the elements, or none if
it is unresolved.

)doc";

static const char *mkd_doc_sgl_refl_CoopVecType_vector_type_name = R"doc()doc";

static const char *mkd_doc_sgl_refl_DiffTensorViewType = R"doc(Reflection type for differentiable CUDA tensor view interop values.)doc";

static const char *mkd_doc_sgl_refl_DiffTensorViewType_DiffTensorViewType = R"doc()doc";

static const char *mkd_doc_sgl_refl_DiffTensorViewType_build_difftensorview_name =
R"doc(Build the canonical Slang type name for a DiffTensorView
specialization.

)doc";

static const char *mkd_doc_sgl_refl_DiffTensorViewType_class_name = R"doc()doc";

static const char *mkd_doc_sgl_refl_DiffTensorViewType_dtype = R"doc(Return the primal view element type.)doc";

static const char *mkd_doc_sgl_refl_DiffTensorViewType_is_generic = R"doc()doc";

static const char *mkd_doc_sgl_refl_DiffTensorViewType_m_wrapper_type = R"doc()doc";

static const char *mkd_doc_sgl_refl_DiffTensorViewType_wrapper_type = R"doc(Return the optional wrapper type argument when present.)doc";

static const char *mkd_doc_sgl_refl_DifferentialPairType = R"doc(Reflection type for Slang differential pairs.)doc";

static const char *mkd_doc_sgl_refl_DifferentialPairType_DifferentialPairType = R"doc()doc";

static const char *mkd_doc_sgl_refl_DifferentialPairType_class_name = R"doc()doc";

static const char *mkd_doc_sgl_refl_DifferentialPairType_derivative = R"doc()doc";

static const char *mkd_doc_sgl_refl_DifferentialPairType_m_primal = R"doc()doc";

static const char *mkd_doc_sgl_refl_DifferentialPairType_primal = R"doc(Return the primal type stored in the differential pair.)doc";

static const char *mkd_doc_sgl_refl_Field = R"doc(Reflection object for a field in an aggregate type.)doc";

static const char *mkd_doc_sgl_refl_Field_Field = R"doc(Create a field from low-level Slang variable reflection.)doc";

static const char *mkd_doc_sgl_refl_Field_Field_2 = R"doc(Create a field from synthesized metadata.)doc";

static const char *mkd_doc_sgl_refl_Field_class_name = R"doc()doc";

static const char *mkd_doc_sgl_refl_Function = R"doc(Reflection object for a Slang function or method.)doc";

static const char *mkd_doc_sgl_refl_Function_Function = R"doc(Create a function from low-level Slang function reflection.)doc";

static const char *mkd_doc_sgl_refl_Function_class_name = R"doc()doc";

static const char *mkd_doc_sgl_refl_Function_clear_caches = R"doc(Clear lazily derived reflection objects.)doc";

static const char *mkd_doc_sgl_refl_Function_differentiable = R"doc(Return true if this function has the differentiable modifier.)doc";

static const char *mkd_doc_sgl_refl_Function_full_name = R"doc(Return the reflected function spelling used when generating calls.)doc";

static const char *mkd_doc_sgl_refl_Function_have_return_value = R"doc(Return true if this function has a non-void return type.)doc";

static const char *mkd_doc_sgl_refl_Function_is_constructor = R"doc(Return true if this function represents a constructor.)doc";

static const char *mkd_doc_sgl_refl_Function_is_overloaded = R"doc(Return true if this function is an overload set.)doc";

static const char *mkd_doc_sgl_refl_Function_layout = R"doc(Return the layout that owns this function.)doc";

static const char *mkd_doc_sgl_refl_Function_m_cached_overloads = R"doc()doc";

static const char *mkd_doc_sgl_refl_Function_m_cached_parameters = R"doc()doc";

static const char *mkd_doc_sgl_refl_Function_m_cached_return_type = R"doc()doc";

static const char *mkd_doc_sgl_refl_Function_m_full_name = R"doc()doc";

static const char *mkd_doc_sgl_refl_Function_m_layout = R"doc()doc";

static const char *mkd_doc_sgl_refl_Function_m_reflection = R"doc()doc";

static const char *mkd_doc_sgl_refl_Function_m_this_type = R"doc()doc";

static const char *mkd_doc_sgl_refl_Function_mutating = R"doc(Return true if this function has the mutating modifier.)doc";

static const char *mkd_doc_sgl_refl_Function_name = R"doc(Return the short function name.)doc";

static const char *mkd_doc_sgl_refl_Function_on_hot_reload =
R"doc(Refresh low-level reflection after hot reload and clear derived
caches.

)doc";

static const char *mkd_doc_sgl_refl_Function_overloads = R"doc(Return the function overloads.)doc";

static const char *mkd_doc_sgl_refl_Function_parameters = R"doc(Return the function parameters.)doc";

static const char *mkd_doc_sgl_refl_Function_reflection = R"doc(Return the low-level function reflection.)doc";

static const char *mkd_doc_sgl_refl_Function_return_type =
R"doc(Return the function return type, or null if reflection does not expose
one.

)doc";

static const char *mkd_doc_sgl_refl_Function_specialize_with_arg_types =
R"doc(Specialize or overload-resolve this function with concrete argument
types.

)doc";

static const char *mkd_doc_sgl_refl_Function_static = R"doc(Return true if this function has the static modifier.)doc";

static const char *mkd_doc_sgl_refl_Function_this_type =
R"doc(Return the type this function is a method of, or null for global
functions.

)doc";

static const char *mkd_doc_sgl_refl_Function_to_string = R"doc(Return a debug string for this function.)doc";

static const char *mkd_doc_sgl_refl_GenericArg = R"doc(Resolved generic argument value used by reflection.)doc";

static const char *mkd_doc_sgl_refl_GenericArg_Kind = R"doc(Generic argument kind.)doc";

static const char *mkd_doc_sgl_refl_GenericArg_Kind_integer = R"doc()doc";

static const char *mkd_doc_sgl_refl_GenericArg_Kind_type = R"doc()doc";

static const char *mkd_doc_sgl_refl_GenericArg_integer = R"doc(Create an integer generic argument.)doc";

static const char *mkd_doc_sgl_refl_GenericArg_integer_2 = R"doc(Return the integer value. Only valid when is_integer() is true.)doc";

static const char *mkd_doc_sgl_refl_GenericArg_is_integer = R"doc(Return true if this argument stores an integer value.)doc";

static const char *mkd_doc_sgl_refl_GenericArg_is_type = R"doc(Return true if this argument stores a reflection type.)doc";

static const char *mkd_doc_sgl_refl_GenericArg_kind = R"doc(Return the argument kind.)doc";

static const char *mkd_doc_sgl_refl_GenericArg_m_integer = R"doc()doc";

static const char *mkd_doc_sgl_refl_GenericArg_m_kind = R"doc()doc";

static const char *mkd_doc_sgl_refl_GenericArg_m_type = R"doc()doc";

static const char *mkd_doc_sgl_refl_GenericArg_type = R"doc(Create a type generic argument.)doc";

static const char *mkd_doc_sgl_refl_GenericArg_type_2 = R"doc(Return the reflection type value. Only valid when is_type() is true.)doc";

static const char *mkd_doc_sgl_refl_IOType =
R"doc(SlangPy call-direction classification derived from Slang parameter
modifiers.)doc";

static const char *mkd_doc_sgl_refl_IOType_in = R"doc()doc";

static const char *mkd_doc_sgl_refl_IOType_info = R"doc()doc";

static const char *mkd_doc_sgl_refl_IOType_inout = R"doc()doc";

static const char *mkd_doc_sgl_refl_IOType_none = R"doc()doc";

static const char *mkd_doc_sgl_refl_IOType_out = R"doc()doc";

static const char *mkd_doc_sgl_refl_InterfaceType = R"doc(Reflection type for Slang interfaces.)doc";

static const char *mkd_doc_sgl_refl_InterfaceType_InterfaceType = R"doc()doc";

static const char *mkd_doc_sgl_refl_InterfaceType_class_name = R"doc()doc";

static const char *mkd_doc_sgl_refl_InterfaceType_is_generic = R"doc()doc";

static const char *mkd_doc_sgl_refl_InterfaceType_m_is_generic = R"doc()doc";

static const char *mkd_doc_sgl_refl_InterfaceType_vector_type_name = R"doc()doc";

static const char *mkd_doc_sgl_refl_Layout = R"doc(Slang program layout.)doc";

static const char *mkd_doc_sgl_refl_Layout_Layout =
R"doc(Create a reflection layout over an existing low-level Slang program
layout.

)doc";

static const char *mkd_doc_sgl_refl_Layout_array_type =
R"doc(Return the reflection array type for an element type and element
count.

)doc";

static const char *mkd_doc_sgl_refl_Layout_class_name = R"doc()doc";

static const char *mkd_doc_sgl_refl_Layout_clear_caches =
R"doc(Clear cached reflection objects and break their internal reference
cycles.

)doc";

static const char *mkd_doc_sgl_refl_Layout_difftensorview_type = R"doc(Return the reflection DiffTensorView type for an element type.)doc";

static const char *mkd_doc_sgl_refl_Layout_find_function =
R"doc(Find or create reflection function for a low-level function
reflection.

)doc";

static const char *mkd_doc_sgl_refl_Layout_find_function_by_name = R"doc(Find or create reflection function by global reflected function name.)doc";

static const char *mkd_doc_sgl_refl_Layout_find_function_by_name_in_type = R"doc(Find or create reflection function by name within a reflected type.)doc";

static const char *mkd_doc_sgl_refl_Layout_find_type = R"doc(Find or create reflection for a low-level type reflection.)doc";

static const char *mkd_doc_sgl_refl_Layout_find_type_by_name = R"doc(Find or create reflection by reflected type name.)doc";

static const char *mkd_doc_sgl_refl_Layout_generation =
R"doc(Return the layout generation, incremented whenever hot reload replaces
the low-level layout.

)doc";

static const char *mkd_doc_sgl_refl_Layout_get_or_create_function = R"doc()doc";

static const char *mkd_doc_sgl_refl_Layout_get_resolved_generic_args = R"doc(Parse and resolve generic arguments from a low-level reflected type.)doc";

static const char *mkd_doc_sgl_refl_Layout_is_valid = R"doc(Return true if the wrapped low-level layout is still valid.)doc";

static const char *mkd_doc_sgl_refl_Layout_low_level_layout = R"doc(Return the low-level SGL program layout.)doc";

static const char *mkd_doc_sgl_refl_Layout_m_functions_by_name = R"doc()doc";

static const char *mkd_doc_sgl_refl_Layout_m_functions_by_reflection = R"doc()doc";

static const char *mkd_doc_sgl_refl_Layout_m_generation = R"doc()doc";

static const char *mkd_doc_sgl_refl_Layout_m_low_level_layout = R"doc()doc";

static const char *mkd_doc_sgl_refl_Layout_m_types_by_name = R"doc()doc";

static const char *mkd_doc_sgl_refl_Layout_m_types_by_reflection = R"doc()doc";

static const char *mkd_doc_sgl_refl_Layout_matrix_type = R"doc(Return the reflection matrix type for a scalar id and shape.)doc";

static const char *mkd_doc_sgl_refl_Layout_on_hot_reload =
R"doc(Replace the wrapped low-level layout after hot reload and clear
reflection caches.

)doc";

static const char *mkd_doc_sgl_refl_Layout_require_function_by_name =
R"doc(Find or create reflection function by global reflected function name,
throwing if absent.

)doc";

static const char *mkd_doc_sgl_refl_Layout_require_function_by_name_in_type =
R"doc(Find or create reflection function by name within a reflected type,
throwing if absent.

)doc";

static const char *mkd_doc_sgl_refl_Layout_require_type_by_name = R"doc(Find or create reflection by reflected type name, throwing if absent.)doc";

static const char *mkd_doc_sgl_refl_Layout_scalar_type = R"doc(Return the reflection scalar type for a Slang scalar id.)doc";

static const char *mkd_doc_sgl_refl_Layout_tensor_type =
R"doc(Return the reflection tensor type for an element type, rank, access
mode, and tensor family.

)doc";

static const char *mkd_doc_sgl_refl_Layout_tensorview_type = R"doc(Return the reflection TensorView type for an element type.)doc";

static const char *mkd_doc_sgl_refl_Layout_to_string = R"doc(Return a debug string for this layout.)doc";

static const char *mkd_doc_sgl_refl_Layout_vector_type = R"doc(Return the reflection vector type for a scalar id and lane count.)doc";

static const char *mkd_doc_sgl_refl_MatrixType = R"doc(Reflection type for matrix values.)doc";

static const char *mkd_doc_sgl_refl_MatrixType_MatrixType = R"doc()doc";

static const char *mkd_doc_sgl_refl_MatrixType_class_name = R"doc()doc";

static const char *mkd_doc_sgl_refl_MatrixType_cols = R"doc(Return the reflected column count.)doc";

static const char *mkd_doc_sgl_refl_MatrixType_inner_element_type = R"doc(Return the innermost scalar element type.)doc";

static const char *mkd_doc_sgl_refl_MatrixType_is_generic = R"doc()doc";

static const char *mkd_doc_sgl_refl_MatrixType_m_cols = R"doc()doc";

static const char *mkd_doc_sgl_refl_MatrixType_m_rows = R"doc()doc";

static const char *mkd_doc_sgl_refl_MatrixType_rows = R"doc(Return the reflected row count.)doc";

static const char *mkd_doc_sgl_refl_MatrixType_scalar_type = R"doc(Return the scalar element type.)doc";

static const char *mkd_doc_sgl_refl_MatrixType_slang_scalar_type = R"doc(Return the low-level Slang scalar type id.)doc";

static const char *mkd_doc_sgl_refl_MatrixType_vector_type_name = R"doc()doc";

static const char *mkd_doc_sgl_refl_Parameter = R"doc(Reflection object for a function parameter.)doc";

static const char *mkd_doc_sgl_refl_Parameter_Parameter = R"doc(Create a parameter from low-level Slang variable reflection.)doc";

static const char *mkd_doc_sgl_refl_Parameter_class_name = R"doc()doc";

static const char *mkd_doc_sgl_refl_Parameter_has_default = R"doc(Return true when this parameter has a default argument value.)doc";

static const char *mkd_doc_sgl_refl_Parameter_index = R"doc(Return the parameter index in its owning function.)doc";

static const char *mkd_doc_sgl_refl_Parameter_m_has_default = R"doc()doc";

static const char *mkd_doc_sgl_refl_Parameter_m_index = R"doc()doc";

static const char *mkd_doc_sgl_refl_PointerType = R"doc(Reflection type for pointer-like reflected types.)doc";

static const char *mkd_doc_sgl_refl_PointerType_PointerType = R"doc()doc";

static const char *mkd_doc_sgl_refl_PointerType_class_name = R"doc()doc";

static const char *mkd_doc_sgl_refl_PointerType_is_generic = R"doc()doc";

static const char *mkd_doc_sgl_refl_PointerType_m_target_type = R"doc()doc";

static const char *mkd_doc_sgl_refl_PointerType_slang_scalar_type =
R"doc(Return the scalar representation used for pointer values in
marshalling.

)doc";

static const char *mkd_doc_sgl_refl_PointerType_target_type =
R"doc(Return the pointer target type when it could be resolved from generic
arguments.

)doc";

static const char *mkd_doc_sgl_refl_PointerType_vector_type_name = R"doc()doc";

static const char *mkd_doc_sgl_refl_RaytracingAccelerationStructureType = R"doc(Reflection type for raytracing acceleration structures.)doc";

static const char *mkd_doc_sgl_refl_RaytracingAccelerationStructureType_RaytracingAccelerationStructureType = R"doc()doc";

static const char *mkd_doc_sgl_refl_RaytracingAccelerationStructureType_class_name = R"doc()doc";

static const char *mkd_doc_sgl_refl_ResourceType = R"doc(Base reflection type for resource-like Slang types.)doc";

static const char *mkd_doc_sgl_refl_ResourceType_ResourceType = R"doc()doc";

static const char *mkd_doc_sgl_refl_ResourceType_class_name = R"doc()doc";

static const char *mkd_doc_sgl_refl_ResourceType_resource_access = R"doc(Return the reflected resource access mode.)doc";

static const char *mkd_doc_sgl_refl_ResourceType_resource_shape = R"doc(Return the reflected resource shape.)doc";

static const char *mkd_doc_sgl_refl_ResourceType_writable = R"doc(Return true if the resource can be written by shader code.)doc";

static const char *mkd_doc_sgl_refl_SamplerStateType = R"doc(Reflection type for sampler states.)doc";

static const char *mkd_doc_sgl_refl_SamplerStateType_SamplerStateType = R"doc()doc";

static const char *mkd_doc_sgl_refl_SamplerStateType_class_name = R"doc()doc";

static const char *mkd_doc_sgl_refl_ScalarType = R"doc(Reflection type for scalar values.)doc";

static const char *mkd_doc_sgl_refl_ScalarType_ScalarType = R"doc()doc";

static const char *mkd_doc_sgl_refl_ScalarType_class_name = R"doc()doc";

static const char *mkd_doc_sgl_refl_ScalarType_slang_scalar_type = R"doc(Return the low-level Slang scalar type id.)doc";

static const char *mkd_doc_sgl_refl_StructType = R"doc(Reflection type for concrete and generic Slang structs.)doc";

static const char *mkd_doc_sgl_refl_StructType_StructType = R"doc()doc";

static const char *mkd_doc_sgl_refl_StructType_build_fields = R"doc()doc";

static const char *mkd_doc_sgl_refl_StructType_class_name = R"doc()doc";

static const char *mkd_doc_sgl_refl_StructType_is_generic = R"doc()doc";

static const char *mkd_doc_sgl_refl_StructType_m_is_generic = R"doc()doc";

static const char *mkd_doc_sgl_refl_StructType_vector_type_name = R"doc()doc";

static const char *mkd_doc_sgl_refl_StructuredBufferType = R"doc(Reflection type for structured buffer resources.)doc";

static const char *mkd_doc_sgl_refl_StructuredBufferType_StructuredBufferType = R"doc()doc";

static const char *mkd_doc_sgl_refl_StructuredBufferType_class_name = R"doc()doc";

static const char *mkd_doc_sgl_refl_StructuredBufferType_vector_type_name = R"doc()doc";

static const char *mkd_doc_sgl_refl_TensorType = R"doc(Reflection type for Tensor/ITensor/DiffTensor families.)doc";

static const char *mkd_doc_sgl_refl_TensorType_Access = R"doc(Tensor read/write capability.)doc";

static const char *mkd_doc_sgl_refl_TensorType_Access_info = R"doc()doc";

static const char *mkd_doc_sgl_refl_TensorType_Access_read = R"doc()doc";

static const char *mkd_doc_sgl_refl_TensorType_Access_read_write = R"doc()doc";

static const char *mkd_doc_sgl_refl_TensorType_Access_write = R"doc()doc";

static const char *mkd_doc_sgl_refl_TensorType_Kind = R"doc(Tensor storage/interface family.)doc";

static const char *mkd_doc_sgl_refl_TensorType_Kind_atomic = R"doc()doc";

static const char *mkd_doc_sgl_refl_TensorType_Kind_diff_tensor = R"doc()doc";

static const char *mkd_doc_sgl_refl_TensorType_Kind_idiff_tensor = R"doc()doc";

static const char *mkd_doc_sgl_refl_TensorType_Kind_info = R"doc()doc";

static const char *mkd_doc_sgl_refl_TensorType_Kind_itensor = R"doc()doc";

static const char *mkd_doc_sgl_refl_TensorType_Kind_primal_tensor = R"doc()doc";

static const char *mkd_doc_sgl_refl_TensorType_Kind_tensor = R"doc()doc";

static const char *mkd_doc_sgl_refl_TensorType_TensorType = R"doc()doc";

static const char *mkd_doc_sgl_refl_TensorType_access = R"doc(Return the tensor read/write capability.)doc";

static const char *mkd_doc_sgl_refl_TensorType_build_tensor_name =
R"doc(Build the canonical Slang type name for a Tensor family
specialization.

)doc";

static const char *mkd_doc_sgl_refl_TensorType_class_name = R"doc()doc";

static const char *mkd_doc_sgl_refl_TensorType_diff_tensor = R"doc(Return true if this is a differentiable tensor family.)doc";

static const char *mkd_doc_sgl_refl_TensorType_dims = R"doc(Return the tensor rank.)doc";

static const char *mkd_doc_sgl_refl_TensorType_dtype = R"doc(Return the tensor element type.)doc";

static const char *mkd_doc_sgl_refl_TensorType_has_grad_in = R"doc(Return true if backward dispatch needs a gradient input buffer.)doc";

static const char *mkd_doc_sgl_refl_TensorType_has_grad_out = R"doc(Return true if backward dispatch needs a gradient output buffer.)doc";

static const char *mkd_doc_sgl_refl_TensorType_is_generic = R"doc()doc";

static const char *mkd_doc_sgl_refl_TensorType_m_access = R"doc()doc";

static const char *mkd_doc_sgl_refl_TensorType_m_dims = R"doc()doc";

static const char *mkd_doc_sgl_refl_TensorType_m_kind = R"doc()doc";

static const char *mkd_doc_sgl_refl_TensorType_readable = R"doc(Return true if shader code can read this tensor.)doc";

static const char *mkd_doc_sgl_refl_TensorType_tensor_kind = R"doc(Return the tensor family.)doc";

static const char *mkd_doc_sgl_refl_TensorType_writable = R"doc(Return true if shader code can write this tensor.)doc";

static const char *mkd_doc_sgl_refl_TensorViewType = R"doc(Reflection type for CUDA tensor view interop values.)doc";

static const char *mkd_doc_sgl_refl_TensorViewType_TensorViewType = R"doc()doc";

static const char *mkd_doc_sgl_refl_TensorViewType_build_tensorview_name = R"doc(Build the canonical Slang type name for a TensorView specialization.)doc";

static const char *mkd_doc_sgl_refl_TensorViewType_class_name = R"doc()doc";

static const char *mkd_doc_sgl_refl_TensorViewType_dtype = R"doc(Return the view element type.)doc";

static const char *mkd_doc_sgl_refl_TensorViewType_is_generic = R"doc()doc";

static const char *mkd_doc_sgl_refl_TextureType = R"doc(Reflection type for texture resources.)doc";

static const char *mkd_doc_sgl_refl_TextureType_TextureType = R"doc()doc";

static const char *mkd_doc_sgl_refl_TextureType_class_name = R"doc()doc";

static const char *mkd_doc_sgl_refl_TextureType_m_texture_dims = R"doc()doc";

static const char *mkd_doc_sgl_refl_TextureType_texture_dims = R"doc(Return the dimensionality of the texture resource shape.)doc";

static const char *mkd_doc_sgl_refl_TextureType_usage = R"doc(Return the texture usage needed to bind this reflected texture type.)doc";

static const char *mkd_doc_sgl_refl_Type = R"doc(Base reflection type used by SlangPy runtime code.)doc";

static const char *mkd_doc_sgl_refl_TypeLayout =
R"doc(Size/alignment/stride information for a reflected type in a specific
layout context.)doc";

static const char *mkd_doc_sgl_refl_TypeLayout_TypeLayout = R"doc(Create a layout wrapper from low-level Slang type layout reflection.)doc";

static const char *mkd_doc_sgl_refl_TypeLayout_alignment = R"doc(Return the byte alignment of the type under uniform layout rules.)doc";

static const char *mkd_doc_sgl_refl_TypeLayout_class_name = R"doc()doc";

static const char *mkd_doc_sgl_refl_TypeLayout_m_reflection = R"doc()doc";

static const char *mkd_doc_sgl_refl_TypeLayout_reflection = R"doc(Return the low-level SGL type layout reflection.)doc";

static const char *mkd_doc_sgl_refl_TypeLayout_size = R"doc(Return the byte size of the type under uniform layout rules.)doc";

static const char *mkd_doc_sgl_refl_TypeLayout_stride = R"doc(Return the byte stride of the type under uniform layout rules.)doc";

static const char *mkd_doc_sgl_refl_TypeLayout_to_string = R"doc(Return a debug string for this layout wrapper.)doc";

static const char *mkd_doc_sgl_refl_Type_Type = R"doc(Create a reflection type from low-level Slang type reflection.)doc";

static const char *mkd_doc_sgl_refl_Type_buffer_layout = R"doc(Return the type layout when used as an element of a structured buffer.)doc";

static const char *mkd_doc_sgl_refl_Type_buffer_type_layout = R"doc(Return the low-level structured-buffer element type layout reflection.)doc";

static const char *mkd_doc_sgl_refl_Type_build_fields =
R"doc(Build fields for this type. Override in types that expose field-like
members.

)doc";

static const char *mkd_doc_sgl_refl_Type_class_name = R"doc()doc";

static const char *mkd_doc_sgl_refl_Type_clear_caches = R"doc(Clear lazily derived reflection objects.)doc";

static const char *mkd_doc_sgl_refl_Type_derivative = R"doc(Return the derivative type, if one exists.)doc";

static const char *mkd_doc_sgl_refl_Type_element_type =
R"doc(Return the element type for container-like types, or null for opaque
types.

)doc";

static const char *mkd_doc_sgl_refl_Type_fields = R"doc(Return the reflected fields for aggregate-like types.)doc";

static const char *mkd_doc_sgl_refl_Type_find_type_by_name = R"doc()doc";

static const char *mkd_doc_sgl_refl_Type_full_name = R"doc(Return the fully specialized reflected type name.)doc";

static const char *mkd_doc_sgl_refl_Type_has_derivative = R"doc(Return true when derivative() resolves to a valid type.)doc";

static const char *mkd_doc_sgl_refl_Type_is_generic =
R"doc(Return true if this type contains unresolved generic type or value
parameters.

)doc";

static const char *mkd_doc_sgl_refl_Type_layout = R"doc(Return the layout that owns this type.)doc";

static const char *mkd_doc_sgl_refl_Type_m_buffer_layout = R"doc()doc";

static const char *mkd_doc_sgl_refl_Type_m_derivative = R"doc()doc";

static const char *mkd_doc_sgl_refl_Type_m_element_type = R"doc()doc";

static const char *mkd_doc_sgl_refl_Type_m_fields = R"doc()doc";

static const char *mkd_doc_sgl_refl_Type_m_layout = R"doc()doc";

static const char *mkd_doc_sgl_refl_Type_m_local_shape = R"doc()doc";

static const char *mkd_doc_sgl_refl_Type_m_reflection = R"doc()doc";

static const char *mkd_doc_sgl_refl_Type_m_shape = R"doc()doc";

static const char *mkd_doc_sgl_refl_Type_m_uniform_layout = R"doc()doc";

static const char *mkd_doc_sgl_refl_Type_m_vector_type_name = R"doc()doc";

static const char *mkd_doc_sgl_refl_Type_name = R"doc(Return the short reflected type name.)doc";

static const char *mkd_doc_sgl_refl_Type_num_dims = R"doc(Return the number of dimensions represented by shape().)doc";

static const char *mkd_doc_sgl_refl_Type_on_hot_reload =
R"doc(Refresh low-level reflection after hot reload and clear derived
caches.

)doc";

static const char *mkd_doc_sgl_refl_Type_reflection = R"doc(Return the low-level SGL type reflection.)doc";

static const char *mkd_doc_sgl_refl_Type_set_element_type = R"doc()doc";

static const char *mkd_doc_sgl_refl_Type_set_local_shape = R"doc()doc";

static const char *mkd_doc_sgl_refl_Type_shape = R"doc(Return the local shape combined with any element type shape.)doc";

static const char *mkd_doc_sgl_refl_Type_to_string = R"doc(Return a debug string for this type.)doc";

static const char *mkd_doc_sgl_refl_Type_uniform_layout = R"doc(Return the type layout when used as uniform data.)doc";

static const char *mkd_doc_sgl_refl_Type_uniform_type_layout = R"doc(Return the low-level uniform type layout reflection.)doc";

static const char *mkd_doc_sgl_refl_Type_update_shape = R"doc()doc";

static const char *mkd_doc_sgl_refl_Type_vector_type_name = R"doc(Return the type spelling used for vectorized generic specialization.)doc";

static const char *mkd_doc_sgl_refl_UnhandledType = R"doc(Fallback for reflected types that do not yet have a specialization.)doc";

static const char *mkd_doc_sgl_refl_UnhandledType_UnhandledType = R"doc()doc";

static const char *mkd_doc_sgl_refl_UnhandledType_class_name = R"doc()doc";

static const char *mkd_doc_sgl_refl_UnknownType = R"doc(Reflection type for Slang's Unknown placeholder type.)doc";

static const char *mkd_doc_sgl_refl_UnknownType_UnknownType = R"doc()doc";

static const char *mkd_doc_sgl_refl_UnknownType_class_name = R"doc()doc";

static const char *mkd_doc_sgl_refl_UnknownType_vector_type_name = R"doc()doc";

static const char *mkd_doc_sgl_refl_Variable =
R"doc(Base reflection object for Slang variables such as fields and
parameters.)doc";

static const char *mkd_doc_sgl_refl_Variable_Variable =
R"doc(Create a variable from resolved type metadata and optional low-level
reflection.

)doc";

static const char *mkd_doc_sgl_refl_Variable_class_name = R"doc()doc";

static const char *mkd_doc_sgl_refl_Variable_declaration = R"doc(Return the variable declaration string.)doc";

static const char *mkd_doc_sgl_refl_Variable_derivative =
R"doc(Return the derivative type for this variable, throwing if it is not
differentiable.

)doc";

static const char *mkd_doc_sgl_refl_Variable_differentiable = R"doc(Return true if this variable can participate in differentiation.)doc";

static const char *mkd_doc_sgl_refl_Variable_has_modifier = R"doc(Return true if this variable has the requested Slang modifier.)doc";

static const char *mkd_doc_sgl_refl_Variable_io_type = R"doc(Return the SlangPy input/output direction for this variable.)doc";

static const char *mkd_doc_sgl_refl_Variable_layout = R"doc(Return the layout that owns this variable.)doc";

static const char *mkd_doc_sgl_refl_Variable_m_layout = R"doc()doc";

static const char *mkd_doc_sgl_refl_Variable_m_modifiers = R"doc()doc";

static const char *mkd_doc_sgl_refl_Variable_m_name = R"doc()doc";

static const char *mkd_doc_sgl_refl_Variable_m_reflection = R"doc()doc";

static const char *mkd_doc_sgl_refl_Variable_m_type = R"doc()doc";

static const char *mkd_doc_sgl_refl_Variable_modifiers = R"doc(Return all Slang modifiers present on this variable.)doc";

static const char *mkd_doc_sgl_refl_Variable_name = R"doc(Return the variable name.)doc";

static const char *mkd_doc_sgl_refl_Variable_no_diff = R"doc(Return true if this variable has the no_diff modifier.)doc";

static const char *mkd_doc_sgl_refl_Variable_reflection =
R"doc(Return the low-level variable reflection, if this variable came
directly from Slang reflection.

)doc";

static const char *mkd_doc_sgl_refl_Variable_to_string = R"doc(Return a debug string for this variable.)doc";

static const char *mkd_doc_sgl_refl_Variable_type = R"doc(Return the variable type.)doc";

static const char *mkd_doc_sgl_refl_VectorType = R"doc(Reflection type for vector values.)doc";

static const char *mkd_doc_sgl_refl_VectorType_VectorType = R"doc()doc";

static const char *mkd_doc_sgl_refl_VectorType_build_fields = R"doc()doc";

static const char *mkd_doc_sgl_refl_VectorType_class_name = R"doc()doc";

static const char *mkd_doc_sgl_refl_VectorType_is_generic = R"doc()doc";

static const char *mkd_doc_sgl_refl_VectorType_m_num_elements = R"doc()doc";

static const char *mkd_doc_sgl_refl_VectorType_num_elements = R"doc(Return the number of vector lanes.)doc";

static const char *mkd_doc_sgl_refl_VectorType_scalar_type = R"doc(Return the scalar element type.)doc";

static const char *mkd_doc_sgl_refl_VectorType_slang_scalar_type = R"doc(Return the low-level Slang scalar type id for each lane.)doc";

static const char *mkd_doc_sgl_refl_VectorType_vector_type_name = R"doc()doc";

static const char *mkd_doc_sgl_refl_VoidType = R"doc(Reflection type for void.)doc";

static const char *mkd_doc_sgl_refl_VoidType_VoidType = R"doc()doc";

static const char *mkd_doc_sgl_refl_VoidType_class_name = R"doc()doc";

static const char *mkd_doc_sgl_refl_create_builtin_type = R"doc(Create the built-in reflection type for a low-level reflection type.)doc";

static const char *mkd_doc_sgl_refl_find_enum_info_adl = R"doc()doc";

static const char *mkd_doc_sgl_refl_find_enum_info_adl_2 = R"doc()doc";

static const char *mkd_doc_sgl_refl_find_enum_info_adl_3 = R"doc()doc";

static const char *mkd_doc_sgl_refl_get_builtin_layout = R"doc(Return the per-device built-in SlangPy reflection layout.)doc";

static const char *mkd_doc_sgl_refl_is_known = R"doc(Return true when type is non-null and not the Unknown placeholder.)doc";

static const char *mkd_doc_sgl_refl_is_known_or_none = R"doc(Return true when type is null or not the Unknown placeholder.)doc";

static const char *mkd_doc_sgl_refl_is_unknown = R"doc(Return true when type is the Unknown placeholder.)doc";

static const char *mkd_doc_sgl_refl_name_for_scalar_type =
R"doc(Return the canonical SlangPy scalar type spelling for a low-level
scalar id.

)doc";

static const char *mkd_doc_sgl_refl_parse_generic_args =
R"doc(Parse and resolve generic arguments from a reflected specialized type
name.

)doc";

static const char *mkd_doc_sgl_refl_resolve_element_type = R"doc(Resolve a type by name within a layout.)doc";

static const char *mkd_doc_sgl_refl_resolve_element_type_2 =
R"doc(Resolve a type, remapping by full name when it belongs to another
layout.

)doc";

static const char *mkd_doc_sgl_refl_resolve_element_type_3 = R"doc(Resolve a type from low-level type reflection.)doc";

static const char *mkd_doc_sgl_refl_resolve_element_type_4 = R"doc(Resolve a type from low-level type-layout reflection.)doc";

static const char *mkd_doc_sgl_refl_resolve_element_type_5 = R"doc(Resolve a type from a functional struct base.)doc";

static const char *mkd_doc_sgl_refl_resolve_layout = R"doc(Resolve the layout to use for an element type lookup.)doc";

static const char *mkd_doc_sgl_refl_resolve_layout_2 = R"doc(Resolve the layout to use for a struct-backed element type lookup.)doc";

static const char *mkd_doc_sgl_remove_ref = R"doc()doc";

static const char *mkd_doc_sgl_renderdoc_end_frame_capture =
R"doc(End capturing a frame in RenderDoc.

This function will end capturing a frame (or some partial
compute/graphics workload) in RenderDoc.

Returns:
    True if the frame capture was ended successfully.

)doc";

static const char *mkd_doc_sgl_renderdoc_is_available =
R"doc(Check if RenderDoc is available.

This is typically the case when the application is running under the
RenderDoc.

Returns:
    True if RenderDoc is available.

)doc";

static const char *mkd_doc_sgl_renderdoc_is_frame_capturing =
R"doc(Check if a frame is currently being captured in RenderDoc.

Returns:
    True if a frame is currently being captured.

)doc";

static const char *mkd_doc_sgl_renderdoc_start_frame_capture =
R"doc(Start capturing a frame in RenderDoc.

This function will start capturing a frame (or some partial
compute/graphics workload) in RenderDoc.

To end the frame capture, call ``end_frame_capture().``

Args:
    device: The device to capture the frame for.
    window: The window to capture the frame for (optional).

Returns:
    True if the frame capture was started successfully.

)doc";

static const char *mkd_doc_sgl_report_assertion =
R"doc(Report a failed assertion to stderr and abort, including when Python
is active. Diagnostic failures fall back to a minimal message before
aborting.

)doc";

static const char *mkd_doc_sgl_resolve_compiler_target =
R"doc(Resolve inputs without modifying the requested options or device
reports.

)doc";

static const char *mkd_doc_sgl_run_blocking_wait = R"doc(Run a blocking wait through the blocking wait hook, if one is set.)doc";

static const char *mkd_doc_sgl_run_blocking_wait_2 =
R"doc(Run a blocking wait given as a callable through the blocking wait
hook, if one is set.

)doc";

static const char *mkd_doc_sgl_set_blocking_wait_hook = R"doc(Set the hook called around blocking waits (nullptr to remove it).)doc";

static const char *mkd_doc_sgl_set_exception_diagnostics = R"doc(Set exception diagnostic options.)doc";

static const char *mkd_doc_sgl_short_vector =
R"doc(A vector that stores a small number of elements on the stack.

Uses small buffer optimization (SBO) to avoid heap allocation for
small sizes. Falls back to heap allocation when capacity exceeds the
inline buffer size.

Template Args:
    T: Element type
    N: Size of the inline buffer (default 16))doc";

static const char *mkd_doc_sgl_short_vector_assign = R"doc()doc";

static const char *mkd_doc_sgl_short_vector_assign_2 = R"doc()doc";

static const char *mkd_doc_sgl_short_vector_assign_3 = R"doc()doc";

static const char *mkd_doc_sgl_short_vector_back = R"doc()doc";

static const char *mkd_doc_sgl_short_vector_back_2 = R"doc()doc";

static const char *mkd_doc_sgl_short_vector_begin = R"doc()doc";

static const char *mkd_doc_sgl_short_vector_begin_2 = R"doc()doc";

static const char *mkd_doc_sgl_short_vector_capacity = R"doc()doc";

static const char *mkd_doc_sgl_short_vector_cbegin = R"doc()doc";

static const char *mkd_doc_sgl_short_vector_cend = R"doc()doc";

static const char *mkd_doc_sgl_short_vector_clear = R"doc()doc";

static const char *mkd_doc_sgl_short_vector_construct_at = R"doc()doc";

static const char *mkd_doc_sgl_short_vector_construct_range = R"doc()doc";

static const char *mkd_doc_sgl_short_vector_copy_construct_range = R"doc()doc";

static const char *mkd_doc_sgl_short_vector_crbegin = R"doc()doc";

static const char *mkd_doc_sgl_short_vector_crend = R"doc()doc";

static const char *mkd_doc_sgl_short_vector_data = R"doc()doc";

static const char *mkd_doc_sgl_short_vector_data_2 = R"doc()doc";

static const char *mkd_doc_sgl_short_vector_destroy_all = R"doc()doc";

static const char *mkd_doc_sgl_short_vector_destroy_at = R"doc()doc";

static const char *mkd_doc_sgl_short_vector_destroy_range = R"doc()doc";

static const char *mkd_doc_sgl_short_vector_emplace_back = R"doc()doc";

static const char *mkd_doc_sgl_short_vector_empty = R"doc()doc";

static const char *mkd_doc_sgl_short_vector_end = R"doc()doc";

static const char *mkd_doc_sgl_short_vector_end_2 = R"doc()doc";

static const char *mkd_doc_sgl_short_vector_erase = R"doc()doc";

static const char *mkd_doc_sgl_short_vector_erase_2 = R"doc()doc";

static const char *mkd_doc_sgl_short_vector_free_heap = R"doc()doc";

static const char *mkd_doc_sgl_short_vector_front = R"doc()doc";

static const char *mkd_doc_sgl_short_vector_front_2 = R"doc()doc";

static const char *mkd_doc_sgl_short_vector_grow = R"doc()doc";

static const char *mkd_doc_sgl_short_vector_inline_buffer = R"doc()doc";

static const char *mkd_doc_sgl_short_vector_inline_buffer_2 = R"doc()doc";

static const char *mkd_doc_sgl_short_vector_inline_storage_type = R"doc()doc";

static const char *mkd_doc_sgl_short_vector_inline_storage_type_data = R"doc()doc";

static const char *mkd_doc_sgl_short_vector_insert = R"doc()doc";

static const char *mkd_doc_sgl_short_vector_insert_2 = R"doc()doc";

static const char *mkd_doc_sgl_short_vector_is_inline = R"doc(Returns true if using the inline buffer (no heap allocation).)doc";

static const char *mkd_doc_sgl_short_vector_m_capacity = R"doc()doc";

static const char *mkd_doc_sgl_short_vector_m_data = R"doc()doc";

static const char *mkd_doc_sgl_short_vector_m_inline_storage = R"doc()doc";

static const char *mkd_doc_sgl_short_vector_m_size = R"doc()doc";

static const char *mkd_doc_sgl_short_vector_move_construct_range = R"doc()doc";

static const char *mkd_doc_sgl_short_vector_operator_array = R"doc()doc";

static const char *mkd_doc_sgl_short_vector_operator_array_2 = R"doc()doc";

static const char *mkd_doc_sgl_short_vector_operator_assign = R"doc(Copy assignment.)doc";

static const char *mkd_doc_sgl_short_vector_operator_assign_2 = R"doc(Move assignment.)doc";

static const char *mkd_doc_sgl_short_vector_operator_assign_3 = R"doc(Initializer list assignment.)doc";

static const char *mkd_doc_sgl_short_vector_operator_eq = R"doc()doc";

static const char *mkd_doc_sgl_short_vector_operator_ne = R"doc()doc";

static const char *mkd_doc_sgl_short_vector_pop_back = R"doc()doc";

static const char *mkd_doc_sgl_short_vector_push_back = R"doc()doc";

static const char *mkd_doc_sgl_short_vector_push_back_2 = R"doc()doc";

static const char *mkd_doc_sgl_short_vector_rbegin = R"doc()doc";

static const char *mkd_doc_sgl_short_vector_rbegin_2 = R"doc()doc";

static const char *mkd_doc_sgl_short_vector_rend = R"doc()doc";

static const char *mkd_doc_sgl_short_vector_rend_2 = R"doc()doc";

static const char *mkd_doc_sgl_short_vector_reserve = R"doc()doc";

static const char *mkd_doc_sgl_short_vector_resize = R"doc()doc";

static const char *mkd_doc_sgl_short_vector_resize_2 = R"doc()doc";

static const char *mkd_doc_sgl_short_vector_short_vector = R"doc(Default constructor.)doc";

static const char *mkd_doc_sgl_short_vector_short_vector_2 = R"doc(Size constructor with default value.)doc";

static const char *mkd_doc_sgl_short_vector_short_vector_3 = R"doc(Size constructor with fill value.)doc";

static const char *mkd_doc_sgl_short_vector_short_vector_4 = R"doc(Initializer list constructor.)doc";

static const char *mkd_doc_sgl_short_vector_short_vector_5 = R"doc(Iterator range constructor.)doc";

static const char *mkd_doc_sgl_short_vector_short_vector_6 = R"doc(Copy constructor.)doc";

static const char *mkd_doc_sgl_short_vector_short_vector_7 = R"doc(Move constructor.)doc";

static const char *mkd_doc_sgl_short_vector_size = R"doc()doc";

static const char *mkd_doc_sgl_short_vector_swap = R"doc()doc";

static const char *mkd_doc_sgl_short_vector_unchecked_push_back = R"doc(Push back without capacity check (caller must ensure capacity).)doc";

static const char *mkd_doc_sgl_slangpy_AccessType = R"doc()doc";

static const char *mkd_doc_sgl_slangpy_AccessType_info = R"doc()doc";

static const char *mkd_doc_sgl_slangpy_AccessType_none = R"doc()doc";

static const char *mkd_doc_sgl_slangpy_AccessType_read = R"doc()doc";

static const char *mkd_doc_sgl_slangpy_AccessType_readwrite = R"doc()doc";

static const char *mkd_doc_sgl_slangpy_AccessType_write = R"doc()doc";

static const char *mkd_doc_sgl_slangpy_AutogradAccess =
R"doc(Access pattern for torch autograd tensor bindings. Precomputed at
build time and stored in a flat list on NativeCallData, consumed in
order during find_torch_tensors at dispatch time.)doc";

static const char *mkd_doc_sgl_slangpy_AutogradAccess_info = R"doc()doc";

static const char *mkd_doc_sgl_slangpy_AutogradAccess_none = R"doc()doc";

static const char *mkd_doc_sgl_slangpy_AutogradAccess_read = R"doc()doc";

static const char *mkd_doc_sgl_slangpy_AutogradAccess_readwrite = R"doc()doc";

static const char *mkd_doc_sgl_slangpy_AutogradAccess_write = R"doc()doc";

static const char *mkd_doc_sgl_slangpy_CallContext = R"doc()doc";

static const char *mkd_doc_sgl_slangpy_CallContext_CallContext = R"doc()doc";

static const char *mkd_doc_sgl_slangpy_CallContext_call_mode = R"doc()doc";

static const char *mkd_doc_sgl_slangpy_CallContext_call_shape = R"doc()doc";

static const char *mkd_doc_sgl_slangpy_CallContext_cuda_stream = R"doc()doc";

static const char *mkd_doc_sgl_slangpy_CallContext_device = R"doc()doc";

static const char *mkd_doc_sgl_slangpy_CallContext_init = R"doc(Initialize call shape and CUDA stream (called each dispatch).)doc";

static const char *mkd_doc_sgl_slangpy_CallContext_m_call_mode = R"doc()doc";

static const char *mkd_doc_sgl_slangpy_CallContext_m_call_shape = R"doc()doc";

static const char *mkd_doc_sgl_slangpy_CallContext_m_cuda_stream = R"doc()doc";

static const char *mkd_doc_sgl_slangpy_CallContext_m_device = R"doc()doc";

static const char *mkd_doc_sgl_slangpy_CallMode = R"doc()doc";

static const char *mkd_doc_sgl_slangpy_CallMode_bwds = R"doc()doc";

static const char *mkd_doc_sgl_slangpy_CallMode_fwds = R"doc()doc";

static const char *mkd_doc_sgl_slangpy_CallMode_info = R"doc()doc";

static const char *mkd_doc_sgl_slangpy_CallMode_prim = R"doc()doc";

static const char *mkd_doc_sgl_slangpy_Shape = R"doc()doc";

static const char *mkd_doc_sgl_slangpy_Shape_Shape = R"doc()doc";

static const char *mkd_doc_sgl_slangpy_Shape_Shape_2 = R"doc(Constructor from optional 'tuple'.)doc";

static const char *mkd_doc_sgl_slangpy_Shape_Shape_3 = R"doc(Constructor from a vector of dimensions.)doc";

static const char *mkd_doc_sgl_slangpy_Shape_Shape_4 =
R"doc(Constructor that creates a Shape of a given size with uninitialized
values Use this when you need to populate the shape manually

)doc";

static const char *mkd_doc_sgl_slangpy_Shape_Shape_5 =
R"doc(Constructor that creates a Shape of a given size with all elements set
to a value

)doc";

static const char *mkd_doc_sgl_slangpy_Shape_Shape_6 = R"doc(Constructor from initializer list)doc";

static const char *mkd_doc_sgl_slangpy_Shape_Shape_7 = R"doc(Copy constructor.)doc";

static const char *mkd_doc_sgl_slangpy_Shape_Shape_8 = R"doc(Move constructor.)doc";

static const char *mkd_doc_sgl_slangpy_Shape_Storage = R"doc()doc";

static const char *mkd_doc_sgl_slangpy_Shape_Storage_heap_data = R"doc()doc";

static const char *mkd_doc_sgl_slangpy_Shape_Storage_inline_data = R"doc()doc";

static const char *mkd_doc_sgl_slangpy_Shape_as_vector =
R"doc(Access to internal vector (creates a copy for compatibility).
NOTE: This method allocates memory. Prefer using data() + size() or
      direct indexing.

)doc";

static const char *mkd_doc_sgl_slangpy_Shape_begin = R"doc(Iterator support for range-based for loops and algorithms)doc";

static const char *mkd_doc_sgl_slangpy_Shape_begin_2 = R"doc()doc";

static const char *mkd_doc_sgl_slangpy_Shape_calc_contiguous_strides =
R"doc(Calculate the strides of a buffer of this shape, assuming it is
contiguous. Optimized to avoid temporary allocations.

)doc";

static const char *mkd_doc_sgl_slangpy_Shape_concrete = R"doc(Check if concrete shape (no dimensions are -1).)doc";

static const char *mkd_doc_sgl_slangpy_Shape_data = R"doc(Access to internal data as pointer (const version).)doc";

static const char *mkd_doc_sgl_slangpy_Shape_data_2 =
R"doc(Access to internal data as pointer (mutable version). Use this in hot
paths to avoid per-element branching on m_uses_heap.

)doc";

static const char *mkd_doc_sgl_slangpy_Shape_element_count = R"doc(Total element count (if this represented contiguous array))doc";

static const char *mkd_doc_sgl_slangpy_Shape_end = R"doc()doc";

static const char *mkd_doc_sgl_slangpy_Shape_end_2 = R"doc()doc";

static const char *mkd_doc_sgl_slangpy_Shape_m_size = R"doc()doc";

static const char *mkd_doc_sgl_slangpy_Shape_m_storage = R"doc()doc";

static const char *mkd_doc_sgl_slangpy_Shape_m_uses_heap = R"doc()doc";

static const char *mkd_doc_sgl_slangpy_Shape_m_valid = R"doc()doc";

static const char *mkd_doc_sgl_slangpy_Shape_ones = R"doc(Static helper to create a Shape filled with ones)doc";

static const char *mkd_doc_sgl_slangpy_Shape_operator_add =
R"doc(Add operator combines the 2 shapes (optimized to avoid temporary
allocations).

)doc";

static const char *mkd_doc_sgl_slangpy_Shape_operator_array = R"doc(Indexers.)doc";

static const char *mkd_doc_sgl_slangpy_Shape_operator_array_2 = R"doc()doc";

static const char *mkd_doc_sgl_slangpy_Shape_operator_assign = R"doc(Assignment operator.)doc";

static const char *mkd_doc_sgl_slangpy_Shape_operator_eq = R"doc()doc";

static const char *mkd_doc_sgl_slangpy_Shape_size = R"doc(Get size (i.e. number of dimensions) of shape.)doc";

static const char *mkd_doc_sgl_slangpy_Shape_to_string = R"doc(Convert to string)doc";

static const char *mkd_doc_sgl_slangpy_Shape_valid = R"doc(Check if shape is valid (if the std::optional has a value).)doc";

static const char *mkd_doc_sgl_slangpy_Shape_zeros = R"doc(Static helper to create a Shape filled with zeros)doc";

static const char *mkd_doc_sgl_slangpy_find_enum_info_adl = R"doc()doc";

static const char *mkd_doc_sgl_slangpy_find_enum_info_adl_2 = R"doc()doc";

static const char *mkd_doc_sgl_slangpy_find_enum_info_adl_3 = R"doc()doc";

static const char *mkd_doc_sgl_static_ref_cast = R"doc()doc";

static const char *mkd_doc_sgl_static_vector =
R"doc(A vector that stores up to a fixed number of elements.

Uses uninitialized storage with proper object lifetime management,
supporting both trivial and non-trivial types correctly.

Template Args:
    T: Element type
    N: Maximum size of the static vector)doc";

static const char *mkd_doc_sgl_static_vector_assign = R"doc()doc";

static const char *mkd_doc_sgl_static_vector_assign_2 = R"doc()doc";

static const char *mkd_doc_sgl_static_vector_assign_3 = R"doc()doc";

static const char *mkd_doc_sgl_static_vector_back = R"doc()doc";

static const char *mkd_doc_sgl_static_vector_back_2 = R"doc()doc";

static const char *mkd_doc_sgl_static_vector_begin = R"doc()doc";

static const char *mkd_doc_sgl_static_vector_begin_2 = R"doc()doc";

static const char *mkd_doc_sgl_static_vector_capacity = R"doc()doc";

static const char *mkd_doc_sgl_static_vector_cbegin = R"doc()doc";

static const char *mkd_doc_sgl_static_vector_cend = R"doc()doc";

static const char *mkd_doc_sgl_static_vector_clear = R"doc()doc";

static const char *mkd_doc_sgl_static_vector_construct_at = R"doc()doc";

static const char *mkd_doc_sgl_static_vector_construct_range = R"doc()doc";

static const char *mkd_doc_sgl_static_vector_copy_construct_range = R"doc()doc";

static const char *mkd_doc_sgl_static_vector_crbegin = R"doc()doc";

static const char *mkd_doc_sgl_static_vector_crend = R"doc()doc";

static const char *mkd_doc_sgl_static_vector_data = R"doc()doc";

static const char *mkd_doc_sgl_static_vector_data_2 = R"doc()doc";

static const char *mkd_doc_sgl_static_vector_destroy_all = R"doc(Destroys all elements after they have been moved from.)doc";

static const char *mkd_doc_sgl_static_vector_destroy_at = R"doc()doc";

static const char *mkd_doc_sgl_static_vector_destroy_range = R"doc()doc";

static const char *mkd_doc_sgl_static_vector_emplace_back = R"doc()doc";

static const char *mkd_doc_sgl_static_vector_empty = R"doc()doc";

static const char *mkd_doc_sgl_static_vector_end = R"doc()doc";

static const char *mkd_doc_sgl_static_vector_end_2 = R"doc()doc";

static const char *mkd_doc_sgl_static_vector_erase = R"doc()doc";

static const char *mkd_doc_sgl_static_vector_erase_2 = R"doc()doc";

static const char *mkd_doc_sgl_static_vector_front = R"doc()doc";

static const char *mkd_doc_sgl_static_vector_front_2 = R"doc()doc";

static const char *mkd_doc_sgl_static_vector_insert = R"doc()doc";

static const char *mkd_doc_sgl_static_vector_insert_2 = R"doc()doc";

static const char *mkd_doc_sgl_static_vector_m_size = R"doc()doc";

static const char *mkd_doc_sgl_static_vector_m_storage = R"doc()doc";

static const char *mkd_doc_sgl_static_vector_max_size = R"doc()doc";

static const char *mkd_doc_sgl_static_vector_move_construct_range = R"doc()doc";

static const char *mkd_doc_sgl_static_vector_operator_array = R"doc()doc";

static const char *mkd_doc_sgl_static_vector_operator_array_2 = R"doc()doc";

static const char *mkd_doc_sgl_static_vector_operator_assign = R"doc(Copy assignment.)doc";

static const char *mkd_doc_sgl_static_vector_operator_assign_2 = R"doc(Move assignment.)doc";

static const char *mkd_doc_sgl_static_vector_pop_back = R"doc()doc";

static const char *mkd_doc_sgl_static_vector_ptr_at = R"doc()doc";

static const char *mkd_doc_sgl_static_vector_ptr_at_2 = R"doc()doc";

static const char *mkd_doc_sgl_static_vector_push_back = R"doc()doc";

static const char *mkd_doc_sgl_static_vector_push_back_2 = R"doc()doc";

static const char *mkd_doc_sgl_static_vector_rbegin = R"doc()doc";

static const char *mkd_doc_sgl_static_vector_rbegin_2 = R"doc()doc";

static const char *mkd_doc_sgl_static_vector_rend = R"doc()doc";

static const char *mkd_doc_sgl_static_vector_rend_2 = R"doc()doc";

static const char *mkd_doc_sgl_static_vector_resize = R"doc()doc";

static const char *mkd_doc_sgl_static_vector_resize_2 = R"doc()doc";

static const char *mkd_doc_sgl_static_vector_size = R"doc()doc";

static const char *mkd_doc_sgl_static_vector_static_vector = R"doc(Default constructor.)doc";

static const char *mkd_doc_sgl_static_vector_static_vector_2 = R"doc(Size constructor with default value.)doc";

static const char *mkd_doc_sgl_static_vector_static_vector_3 = R"doc(Size constructor with fill value.)doc";

static const char *mkd_doc_sgl_static_vector_static_vector_4 = R"doc(Initializer list constructor.)doc";

static const char *mkd_doc_sgl_static_vector_static_vector_5 = R"doc(Iterator range constructor.)doc";

static const char *mkd_doc_sgl_static_vector_static_vector_6 = R"doc(Copy constructor.)doc";

static const char *mkd_doc_sgl_static_vector_static_vector_7 = R"doc(Move constructor.)doc";

static const char *mkd_doc_sgl_static_vector_storage_type = R"doc()doc";

static const char *mkd_doc_sgl_static_vector_storage_type_data = R"doc()doc";

static const char *mkd_doc_sgl_static_vector_swap = R"doc()doc";

static const char *mkd_doc_sgl_string_copy_to_cstr =
R"doc(Copy a string to a C-style string buffer. Truncates the input string
if it doesn't fit the buffer and always null-terminates the buffer.

Args:
    dst: C-style string buffer.
    dst_len: Length of the buffer.
    src: Input string.

)doc";

static const char *mkd_doc_sgl_string_decode_base64 =
R"doc(Decode data from base 64 encoding.

Args:
    str: Base 64 encoded string.

Returns:
    Decoded data.

)doc";

static const char *mkd_doc_sgl_string_encode_base64 =
R"doc(Encode data into base 64 encoding.

Args:
    data: Input data.
    len: Length of input data.

Returns:
    Base 64 encoded string.

)doc";

static const char *mkd_doc_sgl_string_encode_base64_2 =
R"doc(Encode data into base 64 encoding.

Args:
    data: Input data.

Returns:
    Base 64 encoded string.

)doc";

static const char *mkd_doc_sgl_string_format_byte_size =
R"doc(Convert a size in bytes to a human readable string:
- prints bytes (B) if size < 1000 bytes - prints kilobytes (KB) if
  size < 1000 kilobytes - prints megabytes (MB) if size < 1000
  megabytes - prints gigabytes (GB) if size < 1000 gigabytes -
  otherwise prints terabytes (TB)

Args:
    size: Size in bytes.

Returns:
    Size as a human readable string.

)doc";

static const char *mkd_doc_sgl_string_format_duration =
R"doc(Convert a duration in seconds to a human readable string:
- prints nanoseconds (ns) if duration < 1 microsecond - prints
  microseconds (us) if duration < 1 millisecond - prints milliseconds
  (ms) if duration < 1 second - prints seconds (s) if duration < 60
  seconds - prints minutes (m) if duration < 60 minutes - prints hours
  (h) if duration < 24 hours - otherwise prints days (d)

Args:
    seconds: Duration in seconds.

Returns:
    Duration as a human readable string.

)doc";

static const char *mkd_doc_sgl_string_from_path =
R"doc(Convert a path to a UTF-8 string. Unlike path::string(), this does not
throw on Windows for characters outside the ANSI code page.

Args:
    path: Input path.

Returns:
    UTF-8 string.

)doc";

static const char *mkd_doc_sgl_string_has_prefix =
R"doc(Check is a string has the specified prefix.

Args:
    str: Input string.
    prefix: Prefix to check for.
    case_sensitive: Whether comparison should be case-sensitive.

Returns:
    True if the input string has the specified prefix.

)doc";

static const char *mkd_doc_sgl_string_has_suffix =
R"doc(Check is a string has the specified suffix.

Args:
    str: Input string.
    suffix: Suffix to check for.
    case_sensitive: Whether comparison should be case-sensitive.

Returns:
    True if the input string has the specified suffix.

)doc";

static const char *mkd_doc_sgl_string_hexlify =
R"doc(Convert data to a hexadecimal string.

Args:
    data: Input data.
    len: Length of input data.

Returns:
    Hexadecimal string.

)doc";

static const char *mkd_doc_sgl_string_hexlify_2 =
R"doc(Convert data to a hexadecimal string.

Args:
    data: Input data.

Returns:
    Hexadecimal string.

)doc";

static const char *mkd_doc_sgl_string_indent =
R"doc(Replace every newline with the specified indentation.

Args:
    str: Input string.
    indentation: Indentation string.

Returns:
    The indented string.

)doc";

static const char *mkd_doc_sgl_string_iterable_to_string = R"doc()doc";

static const char *mkd_doc_sgl_string_join =
R"doc(Join an list of strings separated by a specified seperator.

Args:
    strings: Input strings.
    separator: String placed between each string to be joined.

Returns:
    Joined string.

)doc";

static const char *mkd_doc_sgl_string_list_to_flags =
R"doc(Convert a list of strings to a flags enum value. Throws if any of the
strings are not found in the registered enum information.

)doc";

static const char *mkd_doc_sgl_string_list_to_string =
R"doc(Convert a list of objects that have a to_string() method to a string.

Args:
    list: List of objects.

Template Args:
    T: Type of objects.

Returns:
    The list of objects as a string.

)doc";

static const char *mkd_doc_sgl_string_list_to_string_2 =
R"doc(Convert a list of objects that have a free-standing to_string() method
to a string.

Args:
    list: List of objects.

Template Args:
    T: Type of objects.

Returns:
    The list of objects as a string.

)doc";

static const char *mkd_doc_sgl_string_list_to_string_3 = R"doc()doc";

static const char *mkd_doc_sgl_string_remove_leading_trailing_whitespace =
R"doc(Remove leading and trailing whitespace.

Args:
    str: Input string.
    whitespace: Whitespace characters.

Returns:
    String with leading and trailing whitespace removed.

)doc";

static const char *mkd_doc_sgl_string_remove_leading_whitespace =
R"doc(Remove leading whitespace.

Args:
    str: Input string.
    whitespace: Whitespace characters.

Returns:
    String with leading whitespace removed.

)doc";

static const char *mkd_doc_sgl_string_remove_trailing_whitespace =
R"doc(Remove trailing whitespace.

Args:
    str: Input string.
    whitespace: Whitespace characters.

Returns:
    String with trailing whitespace removed.

)doc";

static const char *mkd_doc_sgl_string_split =
R"doc(Split a string into a list of strings based on a list of delimiter
characters.

Args:
    str: Input string.
    delimiters: Delimiter characters.

Returns:
    List of split strings excluding the delimiter characters.

)doc";

static const char *mkd_doc_sgl_string_to_enum =
R"doc(Convert a string to an enum value. Throws if the string is not found
in the registered enum information.

)doc";

static const char *mkd_doc_sgl_string_to_lower =
R"doc(Convert a string to lower case.

Args:
    str: Input string.

Returns:
    Lower case string.

)doc";

static const char *mkd_doc_sgl_string_to_upper =
R"doc(Convert a string to upper case.

Args:
    str: Input string.

Returns:
    Upper case string.

)doc";

static const char *mkd_doc_sgl_string_to_wstring =
R"doc(Convert a string to wide string.

Args:
    str: Input string.

Returns:
    Wide string.

)doc";

static const char *mkd_doc_sgl_tev_show =
R"doc(Show a bitmap in the tev viewer (https://github.com/Tom94/tev).

This will block until the image is sent over.

Args:
    bitmap: Bitmap to show.
    name: Name of the image in tev. If not specified, a unique name
          will be generated.
    host: Host to connect to.
    port: Port to connect to.
    max_retries: Maximum number of retries.

Returns:
    True if successful.

)doc";

static const char *mkd_doc_sgl_tev_show_2 =
R"doc(Show texture in the tev viewer (https://github.com/Tom94/tev).

This will block until the image is sent over.

Args:
    texture: Texture to show.
    name: Name of the image in tev. If not specified, a unique name
          will be generated.
    host: Host to connect to.
    port: Port to connect to.
    max_retries: Maximum number of retries.

Returns:
    True if successful.

)doc";

static const char *mkd_doc_sgl_tev_show_async =
R"doc(Show a bitmap in the tev viewer (https://github.com/Tom94/tev).

This will return immediately and send the image asynchronously in the
background.

Args:
    bitmap: Bitmap to show.
    name: Name of the image in tev. If not specified, a unique name
          will be generated.
    host: Host to connect to.
    port: Port to connect to.
    max_retries: Maximum number of retries.

)doc";

static const char *mkd_doc_sgl_tev_show_async_2 =
R"doc(Show a texture in the tev viewer (https://github.com/Tom94/tev).

This will return immediately and send the image asynchronously in the
background.

Args:
    bitmap: Texture to show.
    name: Name of the image in tev. If not specified, a unique name
          will be generated.
    host: Host to connect to.
    port: Port to connect to.
    max_retries: Maximum number of retries.

)doc";

static const char *mkd_doc_sgl_thread_BackgroundThread =
R"doc(Runs a function on a dedicated thread and keeps its result or
exception. Use this instead of do_async() for long, blocking work
(driver initialization, I/O) that should not occupy a worker of the
shared task pool. get() and the destructor wait through the blocking
wait hook, so the function may need the GIL (for example to log
through a Python logger output).)doc";

static const char *mkd_doc_sgl_thread_BackgroundThread_BackgroundThread =
R"doc(Start running `func` on a new thread. The result of `func` must be
assignable to T.

)doc";

static const char *mkd_doc_sgl_thread_BackgroundThread_BackgroundThread_2 = R"doc()doc";

static const char *mkd_doc_sgl_thread_BackgroundThread_BackgroundThread_3 = R"doc()doc";

static const char *mkd_doc_sgl_thread_BackgroundThread_get =
R"doc(Wait for the function to finish and return its result. Rethrows the
exception if the function threw. Must be called from the thread that
owns this object.

)doc";

static const char *mkd_doc_sgl_thread_BackgroundThread_join = R"doc()doc";

static const char *mkd_doc_sgl_thread_BackgroundThread_m_error = R"doc()doc";

static const char *mkd_doc_sgl_thread_BackgroundThread_m_result = R"doc()doc";

static const char *mkd_doc_sgl_thread_BackgroundThread_m_thread = R"doc()doc";

static const char *mkd_doc_sgl_thread_BackgroundThread_operator_assign = R"doc()doc";

static const char *mkd_doc_sgl_thread_BackgroundThread_operator_assign_2 = R"doc()doc";

static const char *mkd_doc_sgl_thread_TaskGroup = R"doc(Helper class for managing a group of tasks.)doc";

static const char *mkd_doc_sgl_thread_TaskGroup_TaskGroup = R"doc()doc";

static const char *mkd_doc_sgl_thread_TaskGroup_TaskGroup_2 = R"doc()doc";

static const char *mkd_doc_sgl_thread_TaskGroup_TaskGroup_3 = R"doc()doc";

static const char *mkd_doc_sgl_thread_TaskGroup_add_task = R"doc(Add a task to this task group.)doc";

static const char *mkd_doc_sgl_thread_TaskGroup_do_async =
R"doc(Run a function asynchronously in a new task. Adds the created task to
this task group.

)doc";

static const char *mkd_doc_sgl_thread_TaskGroup_do_async_2 =
R"doc(Run a function asynchronously in a new task. Adds the created task to
this task group.

)doc";

static const char *mkd_doc_sgl_thread_TaskGroup_m_mutex = R"doc()doc";

static const char *mkd_doc_sgl_thread_TaskGroup_m_tasks = R"doc()doc";

static const char *mkd_doc_sgl_thread_TaskGroup_operator_assign = R"doc()doc";

static const char *mkd_doc_sgl_thread_TaskGroup_operator_assign_2 = R"doc()doc";

static const char *mkd_doc_sgl_thread_TaskGroup_wait =
R"doc(Wait for all tasks in this task group. If tasks throw, wait for and
release every task before rethrowing the first exception in insertion
order.

)doc";

static const char *mkd_doc_sgl_thread_blocked_range = R"doc()doc";

static const char *mkd_doc_sgl_thread_blocked_range_begin = R"doc()doc";

static const char *mkd_doc_sgl_thread_blocked_range_block_size = R"doc()doc";

static const char *mkd_doc_sgl_thread_blocked_range_blocked_range = R"doc()doc";

static const char *mkd_doc_sgl_thread_blocked_range_blocks = R"doc()doc";

static const char *mkd_doc_sgl_thread_blocked_range_end = R"doc()doc";

static const char *mkd_doc_sgl_thread_blocked_range_iterator = R"doc()doc";

static const char *mkd_doc_sgl_thread_blocked_range_iterator_iterator = R"doc()doc";

static const char *mkd_doc_sgl_thread_blocked_range_iterator_operator_T0 = R"doc()doc";

static const char *mkd_doc_sgl_thread_blocked_range_iterator_operator_eq = R"doc()doc";

static const char *mkd_doc_sgl_thread_blocked_range_iterator_operator_inc = R"doc()doc";

static const char *mkd_doc_sgl_thread_blocked_range_iterator_operator_mul = R"doc()doc";

static const char *mkd_doc_sgl_thread_blocked_range_iterator_operator_ne = R"doc()doc";

static const char *mkd_doc_sgl_thread_blocked_range_iterator_value = R"doc()doc";

static const char *mkd_doc_sgl_thread_blocked_range_m_begin = R"doc()doc";

static const char *mkd_doc_sgl_thread_blocked_range_m_block_size = R"doc()doc";

static const char *mkd_doc_sgl_thread_blocked_range_m_end = R"doc()doc";

static const char *mkd_doc_sgl_thread_do_async =
R"doc(Run a function asynchronously in a new task. See `task_submit_dep` for
details.

Args:
    func: Function to call.
    parents: Parent tasks to wait for before executing.
    parent_count: Number of parent tasks.

Returns:
    The new task.

)doc";

static const char *mkd_doc_sgl_thread_do_async_2 =
R"doc(Run a function asynchronously in a new task. See `task_submit_dep` for
details.

Args:
    func: Function to call.
    parents: Parent tasks to wait for before executing.

Returns:
    The new task.

)doc";

static const char *mkd_doc_sgl_thread_global_task_group =
R"doc(Get the global task group. This task group should mostly be used for
fire-and-forget tasks without dependencies. All tasks submitted to
this group will be waited for on program shutdown.

)doc";

static const char *mkd_doc_sgl_thread_parallel_for =
R"doc(Run a parallel for-loop and block until completed.

Args:
    range: Loop range.
    func: Function to execute (taking a `blocked_range<Int>` as an
          argument).

)doc";

static const char *mkd_doc_sgl_thread_parallel_for_async =
R"doc(Run a parallel for-loop asynchronously in a new task. See
`task_submit_dep` for details.

Args:
    range: Loop range.
    func: Function to execute (taking a `blocked_range<Int>` as an
          argument).
    parents: Parent tasks to wait for before executing.
    parent_count: Number of parent tasks.

Returns:
    The new task.

)doc";

static const char *mkd_doc_sgl_thread_parallel_for_async_2 =
R"doc(Run a parallel for-loop asynchronously in a new task. See
`task_submit_dep` for details.

Args:
    range: Loop range.
    func: Function to execute (taking a `blocked_range<Int>` as an
          argument).
    parents: Parent tasks to wait for before executing.

Returns:
    The new task.

)doc";

static const char *mkd_doc_sgl_thread_rhi_task_pool = R"doc(Get the SGL task pool installed in slang-rhi.)doc";

static const char *mkd_doc_sgl_thread_static_init = R"doc()doc";

static const char *mkd_doc_sgl_thread_static_shutdown = R"doc()doc";

static const char *mkd_doc_sgl_thread_task_query = R"doc(Return whether a task has completed.)doc";

static const char *mkd_doc_sgl_thread_task_release = R"doc(Release a task handle.)doc";

static const char *mkd_doc_sgl_thread_task_retain = R"doc(Increase the reference count of a task.)doc";

static const char *mkd_doc_sgl_thread_task_submit_dep =
R"doc(Submit a task with optional dependencies to the SGL thread pool.

Args:
    parents: Parent tasks to wait for before executing.
    parent_count: Number of parent tasks.
    size: Number of work units to execute.
    func: Function called once for each work unit.
    payload: Payload passed to the function.
    payload_size: Size of the payload copied into the task when no
                  deleter is provided.
    payload_deleter: Optional function that releases the payload after
                     execution.
    always_async: Whether to disable synchronous execution of small
                  tasks.
    profile: Whether to collect timing information for this task.

Returns:
    The submitted task, or nullptr if it completed synchronously.

)doc";

static const char *mkd_doc_sgl_thread_task_time = R"doc(Return the execution time of a profiled task in milliseconds.)doc";

static const char *mkd_doc_sgl_thread_task_time_rel =
R"doc(Return the difference between the start times of two profiled tasks in
milliseconds.

)doc";

static const char *mkd_doc_sgl_thread_task_wait = R"doc(Wait for a task to complete.)doc";

static const char *mkd_doc_sgl_thread_task_wait_and_release = R"doc(Wait for a task to complete and release its handle.)doc";

static const char *mkd_doc_sgl_thread_wait_for_tasks = R"doc(Wait for all tasks in the global task group.)doc";

static const char *mkd_doc_sgl_throw_exception = R"doc(Throw an exception.)doc";

static const char *mkd_doc_sgl_ui_Button = R"doc()doc";

static const char *mkd_doc_sgl_ui_Button_Button = R"doc()doc";

static const char *mkd_doc_sgl_ui_Button_callback = R"doc()doc";

static const char *mkd_doc_sgl_ui_Button_class_name = R"doc()doc";

static const char *mkd_doc_sgl_ui_Button_label = R"doc()doc";

static const char *mkd_doc_sgl_ui_Button_m_callback = R"doc()doc";

static const char *mkd_doc_sgl_ui_Button_m_label = R"doc()doc";

static const char *mkd_doc_sgl_ui_Button_notify = R"doc()doc";

static const char *mkd_doc_sgl_ui_Button_render = R"doc()doc";

static const char *mkd_doc_sgl_ui_Button_set_callback = R"doc()doc";

static const char *mkd_doc_sgl_ui_Button_set_label = R"doc()doc";

static const char *mkd_doc_sgl_ui_CheckBox = R"doc()doc";

static const char *mkd_doc_sgl_ui_CheckBox_CheckBox = R"doc()doc";

static const char *mkd_doc_sgl_ui_CheckBox_class_name = R"doc()doc";

static const char *mkd_doc_sgl_ui_CheckBox_render = R"doc()doc";

static const char *mkd_doc_sgl_ui_ComboBox = R"doc()doc";

static const char *mkd_doc_sgl_ui_ComboBox_ComboBox = R"doc()doc";

static const char *mkd_doc_sgl_ui_ComboBox_class_name = R"doc()doc";

static const char *mkd_doc_sgl_ui_ComboBox_items = R"doc()doc";

static const char *mkd_doc_sgl_ui_ComboBox_m_items = R"doc()doc";

static const char *mkd_doc_sgl_ui_ComboBox_render = R"doc()doc";

static const char *mkd_doc_sgl_ui_ComboBox_set_items = R"doc()doc";

static const char *mkd_doc_sgl_ui_Context = R"doc()doc";

static const char *mkd_doc_sgl_ui_Context_Context = R"doc()doc";

static const char *mkd_doc_sgl_ui_Context_RenderMode = R"doc()doc";

static const char *mkd_doc_sgl_ui_Context_RenderMode_disabled = R"doc()doc";

static const char *mkd_doc_sgl_ui_Context_RenderMode_rasterizer = R"doc()doc";

static const char *mkd_doc_sgl_ui_Context_RenderMode_sw_rasterizer = R"doc()doc";

static const char *mkd_doc_sgl_ui_Context_begin_frame =
R"doc(Begin a new ImGui frame and renders the main screen widget. ImGui
widget calls are generally only valid between `begin_frame` and
`end_frame`.

Args:
    width: Render texture width
    height: Render texture height
    window: Window this UI context is rendered for (optional).

)doc";

static const char *mkd_doc_sgl_ui_Context_class_name = R"doc()doc";

static const char *mkd_doc_sgl_ui_Context_draw = R"doc()doc";

static const char *mkd_doc_sgl_ui_Context_draw_sw = R"doc()doc";

static const char *mkd_doc_sgl_ui_Context_end_frame =
R"doc(End the ImGui frame and renders the UI to the provided texture.

Args:
    texture_view: Texture view to render to
    command_encoder: Command encoder to encode commands to

)doc";

static const char *mkd_doc_sgl_ui_Context_end_frame_2 =
R"doc(End the ImGui frame and renders the UI to the provided texture.

Args:
    texture: Texture to render to
    command_encoder: Command encoder to encode commands to

)doc";

static const char *mkd_doc_sgl_ui_Context_get_draw_triangles_pipeline = R"doc()doc";

static const char *mkd_doc_sgl_ui_Context_get_font = R"doc()doc";

static const char *mkd_doc_sgl_ui_Context_get_render_pipeline = R"doc()doc";

static const char *mkd_doc_sgl_ui_Context_handle_keyboard_event =
R"doc(Pass a keyboard event to the UI context.

Args:
    event: Keyboard event

Returns:
    Returns true if event was consumed.

)doc";

static const char *mkd_doc_sgl_ui_Context_handle_mouse_event =
R"doc(Pass a mouse event to the UI context.

Args:
    event: Mouse event

Returns:
    Returns true if event was consumed.

)doc";

static const char *mkd_doc_sgl_ui_Context_init_rasterizer = R"doc()doc";

static const char *mkd_doc_sgl_ui_Context_init_sw_rasterizer = R"doc()doc";

static const char *mkd_doc_sgl_ui_Context_load_ini_settings =
R"doc(Apply ImGui INI settings from memory, using ImGui's merge/override
semantics. Call before the first frame to restore saved window,
docking, and table settings. Must be called outside this context's
frame, on the UI thread.

Args:
    ini: ImGui INI text, typically returned by save_ini_settings().

)doc";

static const char *mkd_doc_sgl_ui_Context_m_bbox_buffer = R"doc()doc";

static const char *mkd_doc_sgl_ui_Context_m_device = R"doc()doc";

static const char *mkd_doc_sgl_ui_Context_m_draw_triangles_pipeline = R"doc()doc";

static const char *mkd_doc_sgl_ui_Context_m_fonts = R"doc()doc";

static const char *mkd_doc_sgl_ui_Context_m_frame_index = R"doc()doc";

static const char *mkd_doc_sgl_ui_Context_m_frame_timer = R"doc()doc";

static const char *mkd_doc_sgl_ui_Context_m_imgui_context = R"doc()doc";

static const char *mkd_doc_sgl_ui_Context_m_index_buffers = R"doc()doc";

static const char *mkd_doc_sgl_ui_Context_m_input_layout = R"doc()doc";

static const char *mkd_doc_sgl_ui_Context_m_render_mode = R"doc()doc";

static const char *mkd_doc_sgl_ui_Context_m_render_pipelines = R"doc()doc";

static const char *mkd_doc_sgl_ui_Context_m_render_program = R"doc()doc";

static const char *mkd_doc_sgl_ui_Context_m_sampler = R"doc()doc";

static const char *mkd_doc_sgl_ui_Context_m_screen = R"doc()doc";

static const char *mkd_doc_sgl_ui_Context_m_setup_triangles_pipeline = R"doc()doc";

static const char *mkd_doc_sgl_ui_Context_m_textures = R"doc()doc";

static const char *mkd_doc_sgl_ui_Context_m_tile_bitmask_buffer = R"doc()doc";

static const char *mkd_doc_sgl_ui_Context_m_triangle_buffer = R"doc()doc";

static const char *mkd_doc_sgl_ui_Context_m_vertex_buffers = R"doc()doc";

static const char *mkd_doc_sgl_ui_Context_render_draw_data =
R"doc(Render Dear ImGui draw data to the provided texture view.

Args:
    draw_data: Dear ImGui draw data.
    texture_view: Texture view to render to.
    command_encoder: Command encoder used to record the render pass.

)doc";

static const char *mkd_doc_sgl_ui_Context_render_draw_data_2 =
R"doc(Render Dear ImGui draw data to the provided texture.

Args:
    draw_data: Dear ImGui draw data.
    texture: Texture to render to.
    command_encoder: Command encoder used to record the render pass.

)doc";

static const char *mkd_doc_sgl_ui_Context_save_ini_settings =
R"doc(Serialize ImGui settings to an owned INI string for application-
managed storage. Must be called outside this context's frame, on the
UI thread.

Returns:
    ImGui INI text describing this context's window, docking, and
    table settings.

)doc";

static const char *mkd_doc_sgl_ui_Context_screen = R"doc(The main screen widget.)doc";

static const char *mkd_doc_sgl_ui_Context_update_mouse_cursor = R"doc()doc";

static const char *mkd_doc_sgl_ui_Context_update_texture = R"doc()doc";

static const char *mkd_doc_sgl_ui_DataTypeTraits = R"doc()doc";

static const char *mkd_doc_sgl_ui_DataTypeTraits_2 = R"doc()doc";

static const char *mkd_doc_sgl_ui_DataTypeTraits_3 = R"doc()doc";

static const char *mkd_doc_sgl_ui_Drag = R"doc()doc";

static const char *mkd_doc_sgl_ui_Drag_Drag = R"doc()doc";

static const char *mkd_doc_sgl_ui_Drag_class_name = R"doc()doc";

static const char *mkd_doc_sgl_ui_Drag_flags = R"doc()doc";

static const char *mkd_doc_sgl_ui_Drag_format = R"doc()doc";

static const char *mkd_doc_sgl_ui_Drag_m_flags = R"doc()doc";

static const char *mkd_doc_sgl_ui_Drag_m_format = R"doc()doc";

static const char *mkd_doc_sgl_ui_Drag_m_max = R"doc()doc";

static const char *mkd_doc_sgl_ui_Drag_m_min = R"doc()doc";

static const char *mkd_doc_sgl_ui_Drag_m_speed = R"doc()doc";

static const char *mkd_doc_sgl_ui_Drag_max = R"doc()doc";

static const char *mkd_doc_sgl_ui_Drag_min = R"doc()doc";

static const char *mkd_doc_sgl_ui_Drag_render = R"doc()doc";

static const char *mkd_doc_sgl_ui_Drag_set_flags = R"doc()doc";

static const char *mkd_doc_sgl_ui_Drag_set_format = R"doc()doc";

static const char *mkd_doc_sgl_ui_Drag_set_max = R"doc()doc";

static const char *mkd_doc_sgl_ui_Drag_set_min = R"doc()doc";

static const char *mkd_doc_sgl_ui_Drag_set_speed = R"doc()doc";

static const char *mkd_doc_sgl_ui_Drag_speed = R"doc()doc";

static const char *mkd_doc_sgl_ui_Group = R"doc()doc";

static const char *mkd_doc_sgl_ui_Group_Group = R"doc()doc";

static const char *mkd_doc_sgl_ui_Group_class_name = R"doc()doc";

static const char *mkd_doc_sgl_ui_Group_label = R"doc()doc";

static const char *mkd_doc_sgl_ui_Group_m_label = R"doc()doc";

static const char *mkd_doc_sgl_ui_Group_render = R"doc()doc";

static const char *mkd_doc_sgl_ui_Group_set_label = R"doc()doc";

static const char *mkd_doc_sgl_ui_Input = R"doc()doc";

static const char *mkd_doc_sgl_ui_InputText = R"doc()doc";

static const char *mkd_doc_sgl_ui_InputTextFlags = R"doc()doc";

static const char *mkd_doc_sgl_ui_InputTextFlags_allow_tab_input = R"doc()doc";

static const char *mkd_doc_sgl_ui_InputTextFlags_always_overwrite = R"doc()doc";

static const char *mkd_doc_sgl_ui_InputTextFlags_auto_select_all = R"doc()doc";

static const char *mkd_doc_sgl_ui_InputTextFlags_callback_always = R"doc()doc";

static const char *mkd_doc_sgl_ui_InputTextFlags_callback_char_filter = R"doc()doc";

static const char *mkd_doc_sgl_ui_InputTextFlags_callback_completion = R"doc()doc";

static const char *mkd_doc_sgl_ui_InputTextFlags_callback_history = R"doc()doc";

static const char *mkd_doc_sgl_ui_InputTextFlags_chars_decimal = R"doc()doc";

static const char *mkd_doc_sgl_ui_InputTextFlags_chars_hexadecimal = R"doc()doc";

static const char *mkd_doc_sgl_ui_InputTextFlags_chars_no_blank = R"doc()doc";

static const char *mkd_doc_sgl_ui_InputTextFlags_chars_scientific = R"doc()doc";

static const char *mkd_doc_sgl_ui_InputTextFlags_chars_uppercase = R"doc()doc";

static const char *mkd_doc_sgl_ui_InputTextFlags_ctrl_enter_for_new_line = R"doc()doc";

static const char *mkd_doc_sgl_ui_InputTextFlags_enter_returns_true = R"doc()doc";

static const char *mkd_doc_sgl_ui_InputTextFlags_escape_clears_all = R"doc()doc";

static const char *mkd_doc_sgl_ui_InputTextFlags_no_horizontal_scroll = R"doc()doc";

static const char *mkd_doc_sgl_ui_InputTextFlags_no_undo_redo = R"doc()doc";

static const char *mkd_doc_sgl_ui_InputTextFlags_none = R"doc()doc";

static const char *mkd_doc_sgl_ui_InputTextFlags_password = R"doc()doc";

static const char *mkd_doc_sgl_ui_InputTextFlags_read_only = R"doc()doc";

static const char *mkd_doc_sgl_ui_InputText_InputText = R"doc()doc";

static const char *mkd_doc_sgl_ui_InputText_class_name = R"doc()doc";

static const char *mkd_doc_sgl_ui_InputText_m_flags = R"doc()doc";

static const char *mkd_doc_sgl_ui_InputText_m_multi_line = R"doc()doc";

static const char *mkd_doc_sgl_ui_InputText_render = R"doc()doc";

static const char *mkd_doc_sgl_ui_Input_Input = R"doc()doc";

static const char *mkd_doc_sgl_ui_Input_class_name = R"doc()doc";

static const char *mkd_doc_sgl_ui_Input_flags = R"doc()doc";

static const char *mkd_doc_sgl_ui_Input_format = R"doc()doc";

static const char *mkd_doc_sgl_ui_Input_m_flags = R"doc()doc";

static const char *mkd_doc_sgl_ui_Input_m_format = R"doc()doc";

static const char *mkd_doc_sgl_ui_Input_m_step = R"doc()doc";

static const char *mkd_doc_sgl_ui_Input_m_step_fast = R"doc()doc";

static const char *mkd_doc_sgl_ui_Input_render = R"doc()doc";

static const char *mkd_doc_sgl_ui_Input_set_flags = R"doc()doc";

static const char *mkd_doc_sgl_ui_Input_set_format = R"doc()doc";

static const char *mkd_doc_sgl_ui_Input_set_step = R"doc()doc";

static const char *mkd_doc_sgl_ui_Input_set_step_fast = R"doc()doc";

static const char *mkd_doc_sgl_ui_Input_step = R"doc()doc";

static const char *mkd_doc_sgl_ui_Input_step_fast = R"doc()doc";

static const char *mkd_doc_sgl_ui_ListBox = R"doc()doc";

static const char *mkd_doc_sgl_ui_ListBox_ListBox = R"doc()doc";

static const char *mkd_doc_sgl_ui_ListBox_class_name = R"doc()doc";

static const char *mkd_doc_sgl_ui_ListBox_height_in_items = R"doc()doc";

static const char *mkd_doc_sgl_ui_ListBox_items = R"doc()doc";

static const char *mkd_doc_sgl_ui_ListBox_m_height_in_items = R"doc()doc";

static const char *mkd_doc_sgl_ui_ListBox_m_items = R"doc()doc";

static const char *mkd_doc_sgl_ui_ListBox_render = R"doc()doc";

static const char *mkd_doc_sgl_ui_ListBox_set_height_in_items = R"doc()doc";

static const char *mkd_doc_sgl_ui_ListBox_set_items = R"doc()doc";

static const char *mkd_doc_sgl_ui_ProgressBar = R"doc()doc";

static const char *mkd_doc_sgl_ui_ProgressBar_ProgressBar = R"doc()doc";

static const char *mkd_doc_sgl_ui_ProgressBar_class_name = R"doc()doc";

static const char *mkd_doc_sgl_ui_ProgressBar_fraction = R"doc()doc";

static const char *mkd_doc_sgl_ui_ProgressBar_m_fraction = R"doc()doc";

static const char *mkd_doc_sgl_ui_ProgressBar_render = R"doc()doc";

static const char *mkd_doc_sgl_ui_ProgressBar_set_fraction = R"doc()doc";

static const char *mkd_doc_sgl_ui_ScopedDisable = R"doc(Scoped begin/end for disabling ImGUI widgets.)doc";

static const char *mkd_doc_sgl_ui_ScopedDisable_ScopedDisable = R"doc()doc";

static const char *mkd_doc_sgl_ui_ScopedDisable_m_disabled = R"doc()doc";

static const char *mkd_doc_sgl_ui_ScopedID = R"doc(Scoped push/pop of ImGui ID.)doc";

static const char *mkd_doc_sgl_ui_ScopedID_ScopedID = R"doc()doc";

static const char *mkd_doc_sgl_ui_Screen =
R"doc(This is the main widget that represents the screen. It is intended to
be used as the parent for ``Window`` widgets.)doc";

static const char *mkd_doc_sgl_ui_Screen_Screen = R"doc()doc";

static const char *mkd_doc_sgl_ui_Screen_class_name = R"doc()doc";

static const char *mkd_doc_sgl_ui_Screen_render = R"doc()doc";

static const char *mkd_doc_sgl_ui_Slider = R"doc()doc";

static const char *mkd_doc_sgl_ui_SliderFlags = R"doc()doc";

static const char *mkd_doc_sgl_ui_SliderFlags_always_clamp = R"doc()doc";

static const char *mkd_doc_sgl_ui_SliderFlags_logarithmic = R"doc()doc";

static const char *mkd_doc_sgl_ui_SliderFlags_no_input = R"doc()doc";

static const char *mkd_doc_sgl_ui_SliderFlags_no_round_to_format = R"doc()doc";

static const char *mkd_doc_sgl_ui_SliderFlags_none = R"doc()doc";

static const char *mkd_doc_sgl_ui_Slider_Slider = R"doc()doc";

static const char *mkd_doc_sgl_ui_Slider_class_name = R"doc()doc";

static const char *mkd_doc_sgl_ui_Slider_flags = R"doc()doc";

static const char *mkd_doc_sgl_ui_Slider_format = R"doc()doc";

static const char *mkd_doc_sgl_ui_Slider_m_flags = R"doc()doc";

static const char *mkd_doc_sgl_ui_Slider_m_format = R"doc()doc";

static const char *mkd_doc_sgl_ui_Slider_m_max = R"doc()doc";

static const char *mkd_doc_sgl_ui_Slider_m_min = R"doc()doc";

static const char *mkd_doc_sgl_ui_Slider_max = R"doc()doc";

static const char *mkd_doc_sgl_ui_Slider_min = R"doc()doc";

static const char *mkd_doc_sgl_ui_Slider_render = R"doc()doc";

static const char *mkd_doc_sgl_ui_Slider_set_flags = R"doc()doc";

static const char *mkd_doc_sgl_ui_Slider_set_format = R"doc()doc";

static const char *mkd_doc_sgl_ui_Slider_set_max = R"doc()doc";

static const char *mkd_doc_sgl_ui_Slider_set_min = R"doc()doc";

static const char *mkd_doc_sgl_ui_Text = R"doc()doc";

static const char *mkd_doc_sgl_ui_Text_Text = R"doc()doc";

static const char *mkd_doc_sgl_ui_Text_class_name = R"doc()doc";

static const char *mkd_doc_sgl_ui_Text_m_text = R"doc()doc";

static const char *mkd_doc_sgl_ui_Text_render = R"doc()doc";

static const char *mkd_doc_sgl_ui_Text_set_text = R"doc()doc";

static const char *mkd_doc_sgl_ui_Text_text = R"doc()doc";

static const char *mkd_doc_sgl_ui_ValueProperty = R"doc()doc";

static const char *mkd_doc_sgl_ui_ValueProperty_ValueProperty = R"doc()doc";

static const char *mkd_doc_sgl_ui_ValueProperty_callback = R"doc()doc";

static const char *mkd_doc_sgl_ui_ValueProperty_label = R"doc()doc";

static const char *mkd_doc_sgl_ui_ValueProperty_m_callback = R"doc()doc";

static const char *mkd_doc_sgl_ui_ValueProperty_m_label = R"doc()doc";

static const char *mkd_doc_sgl_ui_ValueProperty_m_value = R"doc()doc";

static const char *mkd_doc_sgl_ui_ValueProperty_notify = R"doc()doc";

static const char *mkd_doc_sgl_ui_ValueProperty_set_callback = R"doc()doc";

static const char *mkd_doc_sgl_ui_ValueProperty_set_label = R"doc()doc";

static const char *mkd_doc_sgl_ui_ValueProperty_set_value = R"doc()doc";

static const char *mkd_doc_sgl_ui_ValueProperty_value = R"doc()doc";

static const char *mkd_doc_sgl_ui_VectorTraits = R"doc()doc";

static const char *mkd_doc_sgl_ui_VectorTraits_2 = R"doc()doc";

static const char *mkd_doc_sgl_ui_VectorTraits_3 = R"doc()doc";

static const char *mkd_doc_sgl_ui_VectorTraits_4 = R"doc()doc";

static const char *mkd_doc_sgl_ui_VectorTraits_5 = R"doc()doc";

static const char *mkd_doc_sgl_ui_VectorTraits_6 = R"doc()doc";

static const char *mkd_doc_sgl_ui_VectorTraits_7 = R"doc()doc";

static const char *mkd_doc_sgl_ui_VectorTraits_8 = R"doc()doc";

static const char *mkd_doc_sgl_ui_VectorTraits_9 = R"doc()doc";

static const char *mkd_doc_sgl_ui_Widget = R"doc(Base class for Python UI widgets. Widgets own their children.)doc";

static const char *mkd_doc_sgl_ui_Widget_Widget = R"doc()doc";

static const char *mkd_doc_sgl_ui_Widget_add_child = R"doc()doc";

static const char *mkd_doc_sgl_ui_Widget_add_child_at = R"doc()doc";

static const char *mkd_doc_sgl_ui_Widget_child_at = R"doc()doc";

static const char *mkd_doc_sgl_ui_Widget_child_count = R"doc()doc";

static const char *mkd_doc_sgl_ui_Widget_child_index = R"doc()doc";

static const char *mkd_doc_sgl_ui_Widget_children = R"doc()doc";

static const char *mkd_doc_sgl_ui_Widget_class_name = R"doc()doc";

static const char *mkd_doc_sgl_ui_Widget_clear_children = R"doc()doc";

static const char *mkd_doc_sgl_ui_Widget_enabled = R"doc()doc";

static const char *mkd_doc_sgl_ui_Widget_m_children = R"doc()doc";

static const char *mkd_doc_sgl_ui_Widget_m_enabled = R"doc()doc";

static const char *mkd_doc_sgl_ui_Widget_m_parent = R"doc()doc";

static const char *mkd_doc_sgl_ui_Widget_m_visible = R"doc()doc";

static const char *mkd_doc_sgl_ui_Widget_parent = R"doc()doc";

static const char *mkd_doc_sgl_ui_Widget_parent_2 = R"doc()doc";

static const char *mkd_doc_sgl_ui_Widget_remove_all_children = R"doc()doc";

static const char *mkd_doc_sgl_ui_Widget_remove_child = R"doc()doc";

static const char *mkd_doc_sgl_ui_Widget_remove_child_at = R"doc()doc";

static const char *mkd_doc_sgl_ui_Widget_render = R"doc()doc";

static const char *mkd_doc_sgl_ui_Widget_set_enabled = R"doc()doc";

static const char *mkd_doc_sgl_ui_Widget_set_parent = R"doc()doc";

static const char *mkd_doc_sgl_ui_Widget_set_visible = R"doc()doc";

static const char *mkd_doc_sgl_ui_Widget_visible = R"doc()doc";

static const char *mkd_doc_sgl_ui_Window = R"doc()doc";

static const char *mkd_doc_sgl_ui_Window_Window = R"doc()doc";

static const char *mkd_doc_sgl_ui_Window_class_name = R"doc()doc";

static const char *mkd_doc_sgl_ui_Window_close = R"doc()doc";

static const char *mkd_doc_sgl_ui_Window_m_position = R"doc()doc";

static const char *mkd_doc_sgl_ui_Window_m_set_position = R"doc()doc";

static const char *mkd_doc_sgl_ui_Window_m_set_size = R"doc()doc";

static const char *mkd_doc_sgl_ui_Window_m_size = R"doc()doc";

static const char *mkd_doc_sgl_ui_Window_m_title = R"doc()doc";

static const char *mkd_doc_sgl_ui_Window_position = R"doc()doc";

static const char *mkd_doc_sgl_ui_Window_render = R"doc()doc";

static const char *mkd_doc_sgl_ui_Window_set_position = R"doc()doc";

static const char *mkd_doc_sgl_ui_Window_set_size = R"doc()doc";

static const char *mkd_doc_sgl_ui_Window_set_title = R"doc()doc";

static const char *mkd_doc_sgl_ui_Window_show = R"doc()doc";

static const char *mkd_doc_sgl_ui_Window_size = R"doc()doc";

static const char *mkd_doc_sgl_ui_Window_title = R"doc()doc";

static const char *mkd_doc_sgl_ui_flip_bit = R"doc()doc";

static const char *mkd_doc_sgl_ui_flip_bit_2 = R"doc()doc";

static const char *mkd_doc_sgl_ui_is_set = R"doc()doc";

static const char *mkd_doc_sgl_ui_is_set_2 = R"doc()doc";

static const char *mkd_doc_sgl_ui_operator_band = R"doc()doc";

static const char *mkd_doc_sgl_ui_operator_band_2 = R"doc()doc";

static const char *mkd_doc_sgl_ui_operator_bnot = R"doc()doc";

static const char *mkd_doc_sgl_ui_operator_bnot_2 = R"doc()doc";

static const char *mkd_doc_sgl_ui_operator_bor = R"doc()doc";

static const char *mkd_doc_sgl_ui_operator_bor_2 = R"doc()doc";

static const char *mkd_doc_sgl_ui_operator_iand = R"doc()doc";

static const char *mkd_doc_sgl_ui_operator_iand_2 = R"doc()doc";

static const char *mkd_doc_sgl_ui_operator_ior = R"doc()doc";

static const char *mkd_doc_sgl_ui_operator_ior_2 = R"doc()doc";

static const char *mkd_doc_sgl_ui_render_profiler_window =
R"doc(Render real-time frame-aligned profiler statistics from cached
snapshots.

Args:
    profiler: Profiler to display, or nullptr to use the current
              profiler.

)doc";

static const char *mkd_doc_std_hash = R"doc()doc";

static const char *mkd_doc_std_hash_operator_call = R"doc()doc";

static const char *mkd_doc_std_numeric_limits = R"doc()doc";

static const char *mkd_doc_std_numeric_limits_denorm_min = R"doc()doc";

static const char *mkd_doc_std_numeric_limits_epsilon = R"doc()doc";

static const char *mkd_doc_std_numeric_limits_infinity = R"doc()doc";

static const char *mkd_doc_std_numeric_limits_lowest = R"doc()doc";

static const char *mkd_doc_std_numeric_limits_max = R"doc()doc";

static const char *mkd_doc_std_numeric_limits_min = R"doc()doc";

static const char *mkd_doc_std_numeric_limits_quiet_NaN = R"doc()doc";

static const char *mkd_doc_std_numeric_limits_round_error = R"doc()doc";

static const char *mkd_doc_std_numeric_limits_signaling_NaN = R"doc()doc";

static const char *mkd_doc_std_swap = R"doc()doc";

#if defined(__GNUG__)
#pragma GCC diagnostic pop
#endif

