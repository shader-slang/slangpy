// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

// Enable the ImGui demo window for testing and debugging purposes.
#define ENABLE_IMGUI_DEMO_WINDOW 0

#include "ui.h"

#include "sgl/ui/widgets.h"

#include "sgl/core/error.h"
#include "sgl/core/input.h"
#include "sgl/core/window.h"
#include "sgl/core/platform.h"

#include "sgl/device/device.h"
#include "sgl/device/sampler.h"
#include "sgl/device/resource.h"
#include "sgl/device/input_layout.h"
#include "sgl/device/shader.h"
#include "sgl/device/command.h"
#include "sgl/device/shader_cursor.h"
#include "sgl/device/pipeline.h"

#include <imgui.h>
#include <imgui_internal.h>
#if ENABLE_IMGUI_DEMO_WINDOW
#include <imgui_demo.cpp>
#endif
#include <cmrc/cmrc.hpp>

#include <algorithm>
#include <cstring>
#include <limits>
#include <unordered_map>
#include <vector>

CMRC_DECLARE(sgl_data);

namespace sgl::ui {

// Note: These must match the definitions in the SW rasterizer shader.
static constexpr size_t TRIANGLE_DATA_STRIDE = 64; // sizeof(TriangleData)
static constexpr size_t BBOX_STRIDE = 8;           // sizeof(BBox)
static constexpr uint32_t TILE_SIZE = 16;
static constexpr uint32_t TILE_BITMASK_WORDS = 4; // 128 bits per tile

static void setup_style()
{
    ImGuiStyle& style = ImGui::GetStyle();
    ImVec4* colors = style.Colors;

#if 1
    // Modified dark theme.

    ImGui::StyleColorsDark();

    colors[ImGuiCol_WindowBg] = ImVec4(0.1f, 0.1f, 0.1f, 1.0f);
    colors[ImGuiCol_Tab] = ImVec4(0.1f, 0.1f, 0.1f, 1.0f);
    colors[ImGuiCol_TabDimmed] = ImVec4(0.1f, 0.1f, 0.1f, 1.0f);
#else
    // Custom theme.
    // Disabled for now since its tedious to maintain.

    colors[ImGuiCol_Text] = ImVec4(0.95f, 0.96f, 0.98f, 1.00f);
    colors[ImGuiCol_TextDisabled] = ImVec4(0.36f, 0.42f, 0.47f, 1.00f);
    colors[ImGuiCol_WindowBg] = ImVec4(0.11f, 0.15f, 0.17f, 1.00f);
    colors[ImGuiCol_ChildBg] = ImVec4(0.15f, 0.18f, 0.22f, 1.00f);
    colors[ImGuiCol_PopupBg] = ImVec4(0.08f, 0.08f, 0.08f, 0.94f);
    colors[ImGuiCol_Border] = ImVec4(0.08f, 0.10f, 0.12f, 1.00f);
    colors[ImGuiCol_BorderShadow] = ImVec4(0.00f, 0.00f, 0.00f, 0.00f);
    colors[ImGuiCol_FrameBg] = ImVec4(0.20f, 0.25f, 0.29f, 1.00f);
    colors[ImGuiCol_FrameBgHovered] = ImVec4(0.12f, 0.20f, 0.28f, 1.00f);
    colors[ImGuiCol_FrameBgActive] = ImVec4(0.09f, 0.12f, 0.14f, 1.00f);
    colors[ImGuiCol_TitleBg] = ImVec4(0.09f, 0.12f, 0.14f, 0.65f);
    colors[ImGuiCol_TitleBgActive] = ImVec4(0.08f, 0.10f, 0.12f, 1.00f);
    colors[ImGuiCol_TitleBgCollapsed] = ImVec4(0.00f, 0.00f, 0.00f, 0.51f);
    colors[ImGuiCol_MenuBarBg] = ImVec4(0.15f, 0.18f, 0.22f, 1.00f);
    colors[ImGuiCol_ScrollbarBg] = ImVec4(0.02f, 0.02f, 0.02f, 0.39f);
    colors[ImGuiCol_ScrollbarGrab] = ImVec4(0.20f, 0.25f, 0.29f, 1.00f);
    colors[ImGuiCol_ScrollbarGrabHovered] = ImVec4(0.18f, 0.22f, 0.25f, 1.00f);
    colors[ImGuiCol_ScrollbarGrabActive] = ImVec4(0.09f, 0.21f, 0.31f, 1.00f);
    colors[ImGuiCol_CheckMark] = ImVec4(0.28f, 0.56f, 1.00f, 1.00f);
    colors[ImGuiCol_SliderGrab] = ImVec4(0.28f, 0.56f, 1.00f, 1.00f);
    colors[ImGuiCol_SliderGrabActive] = ImVec4(0.37f, 0.61f, 1.00f, 1.00f);
    colors[ImGuiCol_Button] = ImVec4(0.20f, 0.25f, 0.29f, 1.00f);
    colors[ImGuiCol_ButtonHovered] = ImVec4(0.28f, 0.56f, 1.00f, 1.00f);
    colors[ImGuiCol_ButtonActive] = ImVec4(0.06f, 0.53f, 0.98f, 1.00f);
    colors[ImGuiCol_Header] = ImVec4(0.20f, 0.25f, 0.29f, 0.55f);
    colors[ImGuiCol_HeaderHovered] = ImVec4(0.26f, 0.59f, 0.98f, 0.80f);
    colors[ImGuiCol_HeaderActive] = ImVec4(0.26f, 0.59f, 0.98f, 1.00f);
    colors[ImGuiCol_Separator] = ImVec4(0.20f, 0.25f, 0.29f, 1.00f);
    colors[ImGuiCol_SeparatorHovered] = ImVec4(0.10f, 0.40f, 0.75f, 0.78f);
    colors[ImGuiCol_SeparatorActive] = ImVec4(0.10f, 0.40f, 0.75f, 1.00f);
    colors[ImGuiCol_ResizeGrip] = ImVec4(0.26f, 0.59f, 0.98f, 0.25f);
    colors[ImGuiCol_ResizeGripHovered] = ImVec4(0.26f, 0.59f, 0.98f, 0.67f);
    colors[ImGuiCol_ResizeGripActive] = ImVec4(0.26f, 0.59f, 0.98f, 0.95f);
    // ImGuiCol_InputTextCursor
    colors[ImGuiCol_TabHovered] = ImVec4(0.26f, 0.59f, 0.98f, 0.80f);
    colors[ImGuiCol_Tab] = ImVec4(0.11f, 0.15f, 0.17f, 1.00f);
    colors[ImGuiCol_TabSelected] = ImVec4(0.20f, 0.25f, 0.29f, 1.00f);
    // ImGuiCol_TabSelectedOverline
    colors[ImGuiCol_TabDimmed] = ImVec4(0.11f, 0.15f, 0.17f, 1.00f);
    colors[ImGuiCol_TabDimmedSelected] = ImVec4(0.11f, 0.15f, 0.17f, 1.00f);
    // ImGuiCol_TabDimmedSelectedOverline
    // ImGuiCol_DockingPreview
    // ImGuiCol_DockingEmptyBg
    colors[ImGuiCol_PlotLines] = ImVec4(0.61f, 0.61f, 0.61f, 1.00f);
    colors[ImGuiCol_PlotLinesHovered] = ImVec4(1.00f, 0.43f, 0.35f, 1.00f);
    colors[ImGuiCol_PlotHistogram] = ImVec4(0.90f, 0.70f, 0.00f, 1.00f);
    colors[ImGuiCol_PlotHistogramHovered] = ImVec4(1.00f, 0.60f, 0.00f, 1.00f);
    // ImGuiCol_TableHeaderBg
    // ImGuiCol_TableBorderStrong
    // ImGuiCol_TableBorderLight
    // ImGuiCol_TableRowBg
    // ImGuiCol_TableRowBgAlt
    // ImGuiCol_TextLink
    colors[ImGuiCol_TextSelectedBg] = ImVec4(0.26f, 0.59f, 0.98f, 0.35f);
    // ImGuiCol_TreeLines
    colors[ImGuiCol_DragDropTarget] = ImVec4(1.00f, 1.00f, 0.00f, 0.90f);
    // ImGuiCol_DragDropTargetBg
    // ImGuiCol_UnsavedMarker
    colors[ImGuiCol_NavCursor] = ImVec4(0.26f, 0.59f, 0.98f, 1.00f);
    colors[ImGuiCol_NavWindowingHighlight] = ImVec4(1.00f, 1.00f, 1.00f, 0.70f);
    colors[ImGuiCol_NavWindowingDimBg] = ImVec4(0.80f, 0.80f, 0.80f, 0.20f);
    colors[ImGuiCol_ModalWindowDimBg] = ImVec4(0.80f, 0.80f, 0.80f, 0.35f);

    style.WindowPadding = ImVec2(8.00f, 8.00f);
    style.FramePadding = ImVec2(5.00f, 2.00f);
    style.CellPadding = ImVec2(6.00f, 6.00f);
    style.ItemSpacing = ImVec2(6.00f, 6.00f);
    style.ItemInnerSpacing = ImVec2(6.00f, 6.00f);
    style.TouchExtraPadding = ImVec2(0.00f, 0.00f);
    style.IndentSpacing = 25;
    style.ScrollbarSize = 15;
    style.GrabMinSize = 10;
    style.WindowBorderSize = 1;
    style.ChildBorderSize = 1;
    style.PopupBorderSize = 1;
    style.FrameBorderSize = 1;
    style.TabBorderSize = 1;
    style.WindowRounding = 7;
    style.ChildRounding = 4;
    style.FrameRounding = 3;
    style.PopupRounding = 4;
    style.ScrollbarRounding = 9;
    style.GrabRounding = 3;
    style.LogSliderDeadzone = 4;
    style.TabRounding = 4;
#endif
}

static ImGuiKey key_code_to_imgui_key(KeyCode key)
{
    static const std::unordered_map<KeyCode, ImGuiKey> map{
        {KeyCode::space, ImGuiKey_Space},
        {KeyCode::apostrophe, ImGuiKey_Apostrophe},
        {KeyCode::comma, ImGuiKey_Comma},
        {KeyCode::minus, ImGuiKey_Minus},
        {KeyCode::period, ImGuiKey_Period},
        {KeyCode::slash, ImGuiKey_Slash},
        {KeyCode::key0, ImGuiKey_0},
        {KeyCode::key1, ImGuiKey_1},
        {KeyCode::key2, ImGuiKey_2},
        {KeyCode::key3, ImGuiKey_3},
        {KeyCode::key4, ImGuiKey_4},
        {KeyCode::key5, ImGuiKey_5},
        {KeyCode::key6, ImGuiKey_6},
        {KeyCode::key7, ImGuiKey_7},
        {KeyCode::key8, ImGuiKey_8},
        {KeyCode::key9, ImGuiKey_9},
        {KeyCode::semicolon, ImGuiKey_Semicolon},
        {KeyCode::equal, ImGuiKey_Equal},
        {KeyCode::a, ImGuiKey_A},
        {KeyCode::b, ImGuiKey_B},
        {KeyCode::c, ImGuiKey_C},
        {KeyCode::d, ImGuiKey_D},
        {KeyCode::e, ImGuiKey_E},
        {KeyCode::f, ImGuiKey_F},
        {KeyCode::g, ImGuiKey_G},
        {KeyCode::h, ImGuiKey_H},
        {KeyCode::i, ImGuiKey_I},
        {KeyCode::j, ImGuiKey_J},
        {KeyCode::k, ImGuiKey_K},
        {KeyCode::l, ImGuiKey_L},
        {KeyCode::m, ImGuiKey_M},
        {KeyCode::n, ImGuiKey_N},
        {KeyCode::o, ImGuiKey_O},
        {KeyCode::p, ImGuiKey_P},
        {KeyCode::q, ImGuiKey_Q},
        {KeyCode::r, ImGuiKey_R},
        {KeyCode::s, ImGuiKey_S},
        {KeyCode::t, ImGuiKey_T},
        {KeyCode::u, ImGuiKey_U},
        {KeyCode::v, ImGuiKey_V},
        {KeyCode::w, ImGuiKey_W},
        {KeyCode::x, ImGuiKey_X},
        {KeyCode::y, ImGuiKey_Y},
        {KeyCode::z, ImGuiKey_Z},
        {KeyCode::left_bracket, ImGuiKey_LeftBracket},
        {KeyCode::backslash, ImGuiKey_Backslash},
        {KeyCode::right_bracket, ImGuiKey_RightBracket},
        {KeyCode::grave_accent, ImGuiKey_GraveAccent},
        {KeyCode::escape, ImGuiKey_Escape},
        {KeyCode::tab, ImGuiKey_Tab},
        {KeyCode::enter, ImGuiKey_Enter},
        {KeyCode::backspace, ImGuiKey_Backspace},
        {KeyCode::insert, ImGuiKey_Insert},
        {KeyCode::delete_, ImGuiKey_Delete},
        {KeyCode::left, ImGuiKey_LeftArrow},
        {KeyCode::right, ImGuiKey_RightArrow},
        {KeyCode::up, ImGuiKey_UpArrow},
        {KeyCode::down, ImGuiKey_DownArrow},
        {KeyCode::page_up, ImGuiKey_PageUp},
        {KeyCode::page_down, ImGuiKey_PageDown},
        {KeyCode::home, ImGuiKey_Home},
        {KeyCode::end, ImGuiKey_End},
        {KeyCode::caps_lock, ImGuiKey_CapsLock},
        {KeyCode::scroll_lock, ImGuiKey_ScrollLock},
        {KeyCode::num_lock, ImGuiKey_NumLock},
        {KeyCode::print_screen, ImGuiKey_PrintScreen},
        {KeyCode::pause, ImGuiKey_Pause},
        {KeyCode::f1, ImGuiKey_F1},
        {KeyCode::f2, ImGuiKey_F2},
        {KeyCode::f3, ImGuiKey_F3},
        {KeyCode::f4, ImGuiKey_F4},
        {KeyCode::f5, ImGuiKey_F5},
        {KeyCode::f6, ImGuiKey_F6},
        {KeyCode::f7, ImGuiKey_F7},
        {KeyCode::f8, ImGuiKey_F8},
        {KeyCode::f9, ImGuiKey_F9},
        {KeyCode::f10, ImGuiKey_F10},
        {KeyCode::f11, ImGuiKey_F11},
        {KeyCode::f12, ImGuiKey_F12},
        {KeyCode::keypad0, ImGuiKey_Keypad0},
        {KeyCode::keypad1, ImGuiKey_Keypad1},
        {KeyCode::keypad2, ImGuiKey_Keypad2},
        {KeyCode::keypad3, ImGuiKey_Keypad3},
        {KeyCode::keypad4, ImGuiKey_Keypad4},
        {KeyCode::keypad5, ImGuiKey_Keypad5},
        {KeyCode::keypad6, ImGuiKey_Keypad6},
        {KeyCode::keypad7, ImGuiKey_Keypad7},
        {KeyCode::keypad8, ImGuiKey_Keypad8},
        {KeyCode::keypad9, ImGuiKey_Keypad9},
        {KeyCode::keypad_divide, ImGuiKey_KeypadDivide},
        {KeyCode::keypad_multiply, ImGuiKey_KeypadMultiply},
        {KeyCode::keypad_subtract, ImGuiKey_KeypadSubtract},
        {KeyCode::keypad_add, ImGuiKey_KeypadAdd},
        {KeyCode::keypad_enter, ImGuiKey_KeypadEnter},
        {KeyCode::left_shift, ImGuiKey_LeftShift},
        {KeyCode::left_control, ImGuiKey_LeftCtrl},
        {KeyCode::left_alt, ImGuiKey_LeftAlt},
        {KeyCode::left_super, ImGuiKey_LeftSuper},
        {KeyCode::right_shift, ImGuiKey_RightShift},
        {KeyCode::right_control, ImGuiKey_RightCtrl},
        {KeyCode::right_alt, ImGuiKey_RightAlt},
        {KeyCode::right_super, ImGuiKey_RightSuper},
        {KeyCode::menu, ImGuiKey_Menu},
    };

    auto it = map.find(key);
    return it == map.end() ? ImGuiKey_None : it->second;
}

static std::string utf32_to_utf8(uint32_t utf32)
{
    std::string utf8;
    if (utf32 <= 0x7F) {
        utf8.resize(1);
        utf8[0] = static_cast<char>(utf32);
    } else if (utf32 <= 0x7FF) {
        utf8.resize(2);
        utf8[0] = static_cast<char>(0xC0 | (utf32 >> 6));
        utf8[1] = static_cast<char>(0x80 | (utf32 & 0x3F));
    } else if (utf32 <= 0xFFFF) {
        utf8.resize(3);
        utf8[0] = static_cast<char>(0xE0 | (utf32 >> 12));
        utf8[1] = static_cast<char>(0x80 | ((utf32 >> 6) & 0x3F));
        utf8[2] = static_cast<char>(0x80 | (utf32 & 0x3F));
    } else if (utf32 <= 0x10FFFF) {
        utf8.resize(4);
        utf8[0] = static_cast<char>(0xF0 | (utf32 >> 18));
        utf8[1] = static_cast<char>(0x80 | ((utf32 >> 12) & 0x3F));
        utf8[2] = static_cast<char>(0x80 | ((utf32 >> 6) & 0x3F));
        utf8[3] = static_cast<char>(0x80 | (utf32 & 0x3F));
    } else {
        SGL_THROW("Invalid UTF32 character");
    }
    return utf8;
}

Context::Context(ref<Device> device)
    : m_device(std::move(device))
{
    m_imgui_context = ImGui::CreateContext();
    ImGui::SetCurrentContext(m_imgui_context);

    m_screen = ref<Screen>(new Screen());

    ImGuiIO& io = ImGui::GetIO();
    io.UserData = this;
    io.ConfigFlags |= ImGuiConfigFlags_NavEnableKeyboard | ImGuiConfigFlags_DockingEnable;
    io.BackendFlags |= ImGuiBackendFlags_RendererHasTextures;
    io.IniFilename = nullptr;
    io.ConfigNavCaptureKeyboard = false;

    float scale_factor = platform::display_scale_factor();

    // Load an embedded font.
    auto load_embedded_font = [&](const char* name, const char* path)
    {
        ImFontConfig font_config;
        font_config.FontDataOwnedByAtlas = false;
        auto font_file = cmrc::sgl_data::get_filesystem().open(path);
        ImFont* font = io.Fonts->AddFontFromMemoryTTF(
            (void*)font_file.begin(),
            (int)font_file.size(),
            15.f * scale_factor,
            &font_config
        );
        m_fonts[name] = font;
    };

    // Setup fonts.
    load_embedded_font("default", "data/fonts/Montserrat-Regular.ttf");
    load_embedded_font("monospace", "data/fonts/Inconsolata-Regular.ttf");

    // Setup style.
    setup_style();
    ImGui::GetStyle().ScaleAllSizes(scale_factor);

    // Determine render mode.
    m_render_mode = m_device->has_feature(Feature::rasterization) ? RenderMode::rasterizer : RenderMode::sw_rasterizer;

    // Setup sampler.
    m_sampler = m_device->create_sampler({
        .min_filter = TextureFilteringMode::linear,
        .mag_filter = TextureFilteringMode::linear,
        .mip_filter = TextureFilteringMode::linear,
        .address_u = TextureAddressingMode::clamp_to_edge,
        .address_v = TextureAddressingMode::clamp_to_edge,
        .address_w = TextureAddressingMode::clamp_to_edge,
        .mip_lod_bias = 0.f,
        .max_anisotropy = 1,
        .border_color = {0.f, 0.f, 0.f, 0.f},
        .min_lod = 0.f,
        .max_lod = 0.f,
    });

    switch (m_render_mode) {
    case RenderMode::disabled:
        break;
    case RenderMode::rasterizer:
        init_rasterizer();
        break;
    case RenderMode::sw_rasterizer:
        init_sw_rasterizer();
        break;
    }
}

Context::~Context()
{
    ImGui::SetCurrentContext(m_imgui_context);
    for (ImTextureData* tex : ImGui::GetPlatformIO().Textures) {
        if (tex->Status != ImTextureStatus_Destroyed) {
            tex->SetTexID(ImTextureID_Invalid);
            tex->SetStatus(ImTextureStatus_Destroyed);
        }
    }
    m_textures.clear();
    ImGui::DestroyContext(m_imgui_context);
}

ImFont* Context::get_font(const char* name)
{
    auto it = m_fonts.find(name);
    return it == m_fonts.end() ? nullptr : it->second;
}

void Context::load_ini_settings(std::string_view ini)
{
    ImGui::SetCurrentContext(m_imgui_context);
    SGL_CHECK(!m_imgui_context->WithinFrameScope, "Cannot load ImGui settings during an active frame");
    ImGui::LoadIniSettingsFromMemory(ini.empty() ? "" : ini.data(), ini.size());
}

std::string Context::save_ini_settings()
{
    ImGui::SetCurrentContext(m_imgui_context);
    SGL_CHECK(!m_imgui_context->WithinFrameScope, "Cannot save ImGui settings during an active frame");
    size_t size = 0;
    const char* ini = ImGui::SaveIniSettingsToMemory(&size);
    return std::string(ini, size);
}

void Context::begin_frame(uint32_t width, uint32_t height, sgl::Window* window)
{
    ImGui::SetCurrentContext(m_imgui_context);

    ImGuiIO& io = ImGui::GetIO();
    io.DisplaySize = ImVec2(static_cast<float>(width), static_cast<float>(height));
    io.DeltaTime = static_cast<float>(m_frame_timer.elapsed_s());
    m_frame_timer.reset();

    if (window)
        update_mouse_cursor(window);

    ImGui::NewFrame();

    m_screen->render();
}

void Context::end_frame(TextureView* texture_view, CommandEncoder* command_encoder)
{
    ImGui::SetCurrentContext(m_imgui_context);

#if ENABLE_IMGUI_DEMO_WINDOW
    ImGui::ShowDemoWindow();
#endif

    ImGui::Render();

    if (m_render_mode == RenderMode::disabled)
        return;

    ImDrawData* imgui_draw_data = ImGui::GetDrawData();
    if (!imgui_draw_data)
        return;

    // Update textures.
    if (imgui_draw_data->Textures != nullptr) {
        for (ImTextureData* tex : *imgui_draw_data->Textures) {
            if (tex->Status != ImTextureStatus_OK)
                update_texture(tex);
        }
    }

    render_draw_data(imgui_draw_data, texture_view, command_encoder);
}

void Context::end_frame(Texture* texture, CommandEncoder* command_encoder)
{
    // TODO(slang-rhi) use default_view once it is available
    end_frame(texture->create_view({}), command_encoder);
}

void Context::render_draw_data(const ImDrawData* draw_data, TextureView* texture_view, CommandEncoder* command_encoder)
{
    SGL_CHECK_NOT_NULL(draw_data);
    SGL_CHECK_NOT_NULL(texture_view);
    SGL_CHECK_NOT_NULL(command_encoder);

    if constexpr (sizeof(ImDrawIdx) != 2 && sizeof(ImDrawIdx) != 4) {
        SGL_THROW("Unsupported ImGui draw data index size: {}", sizeof(ImDrawIdx));
    }

    const bool is_srgb_format = get_format_info(texture_view->format()).is_srgb_format();
    const float fb_width = draw_data->DisplaySize.x * draw_data->FramebufferScale.x;
    const float fb_height = draw_data->DisplaySize.y * draw_data->FramebufferScale.y;
    if (fb_width <= 0.f || fb_height <= 0.f)
        return;
    if (draw_data->CmdListsCount == 0 && draw_data->TotalVtxCount == 0 && draw_data->TotalIdxCount == 0)
        return;

    const size_t max_size = std::numeric_limits<size_t>::max();
    constexpr bool vertex_count_overflow_possible
        = std::numeric_limits<uint32_t>::max() > std::numeric_limits<size_t>::max() / sizeof(ImDrawVert);
    if constexpr (vertex_count_overflow_possible) {
        if (narrow_cast<uint32_t>(draw_data->TotalVtxCount) > max_size / sizeof(ImDrawVert)) {
            SGL_THROW(
                "ImGui draw data vertex buffer size overflow: count={} stride={}",
                draw_data->TotalVtxCount,
                sizeof(ImDrawVert)
            );
        }
    }
    constexpr bool index_count_overflow_possible
        = std::numeric_limits<uint32_t>::max() > std::numeric_limits<size_t>::max() / sizeof(ImDrawIdx);
    if constexpr (index_count_overflow_possible) {
        if (narrow_cast<uint32_t>(draw_data->TotalIdxCount) > max_size / sizeof(ImDrawIdx)) {
            SGL_THROW(
                "ImGui draw data index buffer size overflow: count={} stride={}",
                draw_data->TotalIdxCount,
                sizeof(ImDrawIdx)
            );
        }
    }
    const uint32_t total_vertex_count = narrow_cast<uint32_t>(draw_data->TotalVtxCount);
    const uint32_t total_index_count = narrow_cast<uint32_t>(draw_data->TotalIdxCount);
    const size_t required_vertex_bytes = size_t(total_vertex_count) * sizeof(ImDrawVert);
    const size_t required_index_bytes = size_t(total_index_count) * sizeof(ImDrawIdx);

    ref<Buffer>& vertex_buffer = m_vertex_buffers[m_frame_index];
    ref<Buffer>& index_buffer = m_index_buffers[m_frame_index];
    m_frame_index = (m_frame_index + 1) % FRAME_COUNT;

    if (!vertex_buffer || vertex_buffer->size() < required_vertex_bytes) {
        vertex_buffer = m_device->create_buffer({
            .size = required_vertex_bytes + 128 * 1024,
            .memory_type = MemoryType::upload,
            .usage = BufferUsage::vertex_buffer,
            .label = "imgui vertex buffer",
        });
    }
    if (!index_buffer || index_buffer->size() < required_index_bytes) {
        index_buffer = m_device->create_buffer({
            .size = required_index_bytes + 1024,
            .memory_type = MemoryType::upload,
            .usage = BufferUsage::index_buffer,
            .label = "imgui index buffer",
        });
    }

    if (vertex_buffer->size() < required_vertex_bytes || index_buffer->size() < required_index_bytes)
        SGL_THROW("Allocated ImGui upload buffers are smaller than the validated draw data");

    ImDrawVert* vertices = vertex_buffer->map<ImDrawVert>();
    uint8_t* indices = index_buffer->map<uint8_t>();
    for (int i = 0; i < draw_data->CmdListsCount; ++i) {
        const ImDrawList* draw_list = draw_data->CmdLists[i];
        const uint32_t vertex_count = narrow_cast<uint32_t>(draw_list->VtxBuffer.Size);
        const uint32_t index_count = narrow_cast<uint32_t>(draw_list->IdxBuffer.Size);
        const size_t draw_list_vertex_bytes = size_t(vertex_count) * sizeof(ImDrawVert);
        const size_t draw_list_index_bytes = size_t(index_count) * sizeof(ImDrawIdx);

        std::memcpy(vertices, draw_list->VtxBuffer.Data, draw_list_vertex_bytes);
        std::memcpy(indices, draw_list->IdxBuffer.Data, draw_list_index_bytes);
        vertices += vertex_count;
        indices += draw_list_index_bytes;
    }
    vertex_buffer->unmap();
    index_buffer->unmap();

    // Allocate triangle data and bbox buffers for the SW rasterizer.
    if (m_render_mode == RenderMode::sw_rasterizer) {
        // Calculate total triangles across all draw commands (for batched buffer allocation).
        uint32_t total_triangles = total_index_count / 3;

        const size_t required_triangle_bytes = size_t(total_triangles) * TRIANGLE_DATA_STRIDE;
        const size_t required_bbox_bytes = size_t(total_triangles) * BBOX_STRIDE;

        if (!m_triangle_buffer || m_triangle_buffer->size() < required_triangle_bytes) {
            m_triangle_buffer = m_device->create_buffer({
                .size = required_triangle_bytes + 4096,
                .usage = BufferUsage::shader_resource | BufferUsage::unordered_access,
                .label = "imgui triangle buffer",
            });
        }

        if (!m_bbox_buffer || m_bbox_buffer->size() < required_bbox_bytes) {
            m_bbox_buffer = m_device->create_buffer({
                .size = required_bbox_bytes + 1024,
                .usage = BufferUsage::shader_resource | BufferUsage::unordered_access,
                .label = "imgui bbox buffer",
            });
        }

        // Calculate total tile bitmask words needed across all draw commands.
        uint32_t total_tile_words = 0;
        ImVec2 clip_off = draw_data->DisplayPos;
        for (int n = 0; n < draw_data->CmdListsCount; n++) {
            const ImDrawList* cmd_list = draw_data->CmdLists[n];
            for (int cmd_i = 0; cmd_i < cmd_list->CmdBuffer.Size; cmd_i++) {
                const ImDrawCmd* pcmd = &cmd_list->CmdBuffer[cmd_i];
                uint32_t triangle_count = pcmd->ElemCount / 3;
                if (triangle_count == 0)
                    continue;
                int2 clip_min = int2(pcmd->ClipRect.x - clip_off.x, pcmd->ClipRect.y - clip_off.y);
                int2 clip_max = int2(pcmd->ClipRect.z - clip_off.x, pcmd->ClipRect.w - clip_off.y);
                if (clip_max.x <= clip_min.x || clip_max.y <= clip_min.y)
                    continue;
                uint32_t tiles_x = (uint32_t(clip_max.x - clip_min.x) + TILE_SIZE - 1) / TILE_SIZE;
                uint32_t tiles_y = (uint32_t(clip_max.y - clip_min.y) + TILE_SIZE - 1) / TILE_SIZE;
                total_tile_words += tiles_x * tiles_y * TILE_BITMASK_WORDS;
            }
        }

        const size_t required_bitmask_bytes = size_t(total_tile_words) * sizeof(uint32_t);
        if (!m_tile_bitmask_buffer || m_tile_bitmask_buffer->size() < required_bitmask_bytes) {
            m_tile_bitmask_buffer = m_device->create_buffer({
                .size = required_bitmask_bytes + 4096,
                .usage = BufferUsage::shader_resource | BufferUsage::unordered_access,
                .label = "imgui tile bitmask buffer",
            });
        }
    }

    switch (m_render_mode) {
    case RenderMode::disabled:
        break;
    case RenderMode::rasterizer:
        draw(draw_data, vertex_buffer, index_buffer, texture_view, command_encoder);
        break;
    case RenderMode::sw_rasterizer:
        draw_sw(draw_data, vertex_buffer, index_buffer, texture_view, command_encoder);
        break;
    }
}

void Context::render_draw_data(const ImDrawData* draw_data, Texture* texture, CommandEncoder* command_encoder)
{
    SGL_CHECK_NOT_NULL(texture);
    render_draw_data(draw_data, texture->create_view({}), command_encoder);
}

bool Context::handle_keyboard_event(const KeyboardEvent& event)
{
    ImGui::SetCurrentContext(m_imgui_context);
    ImGuiIO& io = ImGui::GetIO();

    io.AddKeyEvent(ImGuiMod_Shift, event.has_modifier(KeyModifier::shift));
    io.AddKeyEvent(ImGuiMod_Ctrl, event.has_modifier(KeyModifier::ctrl));
    io.AddKeyEvent(ImGuiMod_Alt, event.has_modifier(KeyModifier::alt));

    switch (event.type) {
    case KeyboardEventType::key_press:
    case KeyboardEventType::key_release:
        io.AddKeyEvent(key_code_to_imgui_key(event.key), event.type == KeyboardEventType::key_press);
        break;
    case KeyboardEventType::key_repeat:
        break;
    case KeyboardEventType::input:
        io.AddInputCharactersUTF8(utf32_to_utf8(event.codepoint).c_str());
        break;
    }

    return io.WantCaptureKeyboard;
}

bool Context::handle_mouse_event(const MouseEvent& event)
{
    ImGui::SetCurrentContext(m_imgui_context);
    ImGuiIO& io = ImGui::GetIO();

    io.AddKeyEvent(ImGuiMod_Shift, event.has_modifier(KeyModifier::shift));
    io.AddKeyEvent(ImGuiMod_Ctrl, event.has_modifier(KeyModifier::ctrl));
    io.AddKeyEvent(ImGuiMod_Alt, event.has_modifier(KeyModifier::alt));

    switch (event.type) {
    case MouseEventType::button_down:
    case MouseEventType::button_up:
        io.AddMouseButtonEvent(static_cast<int>(event.button), event.type == MouseEventType::button_down);
        break;
    case MouseEventType::move:
        io.AddMousePosEvent(event.pos.x, event.pos.y);
        break;
    case MouseEventType::scroll:
        io.AddMouseWheelEvent(event.scroll.x, event.scroll.y);
        break;
    }

    return io.WantCaptureMouse;
}

void Context::init_rasterizer()
{
    // Setup vertex layout.
    m_input_layout = m_device->create_input_layout({
        .input_elements{
            {.semantic_name = "POSITION", .format = Format::rg32_float, .offset = offsetof(ImDrawVert, pos)},
            {.semantic_name = "TEXCOORD", .format = Format::rg32_float, .offset = offsetof(ImDrawVert, uv)},
            {.semantic_name = "COLOR", .format = Format::rgba8_unorm, .offset = offsetof(ImDrawVert, col)},
        },
        .vertex_streams{
            {.stride = sizeof(ImDrawVert)},
        },
    });

    // Setup program.
    m_render_program = m_device->load_program("sgl/ui/imgui.slang", {"vs_main", "fs_main"});
}

void Context::init_sw_rasterizer()
{
    // Create setup triangle pipeline.
    ref<ShaderProgram> program = m_device->load_program("sgl/ui/imguisw.slang", {"setup_triangles"});
    m_setup_triangles_pipeline = m_device->create_compute_pipeline({
        .program = program,
    });
}

RenderPipeline* Context::get_render_pipeline(Format format)
{
    auto it = m_render_pipelines.find(format);
    if (it != m_render_pipelines.end())
        return it->second;

    // Create pipeline.
    ref<RenderPipeline> pipeline = m_device->create_render_pipeline({
        .program = m_render_program,
        .input_layout = m_input_layout,
        .primitive_topology = PrimitiveTopology::triangle_list,
        .targets = {
            {
                .format = format,
                .color = {
                    .src_factor = BlendFactor::src_alpha,
                    .dst_factor = BlendFactor::inv_src_alpha,
                    .op = BlendOp::add,
                },
                .alpha = {
                    .src_factor = BlendFactor::one,
                    .dst_factor = BlendFactor::inv_src_alpha,
                    .op = BlendOp::add,
                },
                .enable_blend = true,
            },
        },
    });

    m_render_pipelines.emplace(format, pipeline);
    return pipeline;
}

ComputePipeline* Context::get_draw_triangles_pipeline(Format format)
{
    auto it = m_draw_triangles_pipeline.find(format);
    if (it != m_draw_triangles_pipeline.end())
        return it->second;

    const char* slang_format = get_format_info(format).slang_format;
    if (format == Format::rgba8_unorm_srgb)
        slang_format = "rgba8";
    SGL_CHECK(slang_format != nullptr, "Unsupported format for software rasterizer: {}", format);

    std::string name = fmt::format("sgl-ui-imguisw-{}", format);
    std::string source = fmt::format(
        "#define FORMAT_ATTR [format(\"{}\")]\n{}",
        slang_format,
        m_device->slang_session()->load_source("sgl/ui/imguisw.slang")
    );

    ref<SlangModule> module = m_device->slang_session()->load_module_from_source(name, source);
    ref<ShaderProgram> program
        = m_device->slang_session()->link_program({module}, {module->entry_point("draw_triangles")});

    // Create pipeline.
    ref<ComputePipeline> pipeline = m_device->create_compute_pipeline({
        .program = program,
    });

    m_draw_triangles_pipeline.emplace(format, pipeline);
    return pipeline;
}

void Context::update_texture(ImTextureData* tex)
{
    if (tex->Status == ImTextureStatus_WantCreate || tex->Status == ImTextureStatus_WantUpdates) {
        SGL_ASSERT(tex->Format == ImTextureFormat_RGBA32);
        SubresourceData data[1] = {{
            .data = tex->GetPixels(),
            .size = size_t(tex->GetSizeInBytes()),
            .row_pitch = size_t(tex->GetPitch()),
            .slice_pitch = size_t(tex->GetSizeInBytes()),
        }};
        ref<Texture> gpu_texture = m_device->create_texture({
            .format = Format::rgba8_unorm,
            .width = narrow_cast<uint32_t>(tex->Width),
            .height = narrow_cast<uint32_t>(tex->Height),
            .usage = TextureUsage::shader_resource,
            .data = data,
        });
        m_textures[tex] = gpu_texture;
        tex->SetTexID(gpu_texture);
        tex->SetStatus(ImTextureStatus_OK);
    }
    if (tex->Status == ImTextureStatus_WantDestroy && tex->UnusedFrames > 0) {
        m_textures.erase(tex);
        tex->SetTexID(ImTextureID_Invalid);
        tex->SetStatus(ImTextureStatus_Destroyed);
    }
}

void Context::update_mouse_cursor(sgl::Window* window)
{
    ImGuiIO& io = ImGui::GetIO();
    ImGuiMouseCursor imgui_cursor = ImGui::GetMouseCursor();

    // Skip the sync when the app owns the cursor, matching imgui_impl_glfw: otherwise a
    // captured (disabled) cursor would be released to a non-captured mode every frame.
    if ((io.ConfigFlags & ImGuiConfigFlags_NoMouseCursorChange) || window->cursor_mode() == CursorMode::disabled)
        return;

    if (imgui_cursor == ImGuiMouseCursor_None) {
        window->set_cursor_mode(CursorMode::hidden);
    } else {
        window->set_cursor_mode(CursorMode::normal);
        CursorShape shape = CursorShape::arrow;
        switch (ImGui::GetMouseCursor()) {
        case ImGuiMouseCursor_Arrow:
            shape = CursorShape::arrow;
            break;
        case ImGuiMouseCursor_TextInput:
            shape = CursorShape::ibeam;
            break;
        case ImGuiMouseCursor_ResizeNS:
            shape = CursorShape::vresize;
            break;
        case ImGuiMouseCursor_ResizeEW:
            shape = CursorShape::hresize;
            break;
        case ImGuiMouseCursor_Hand:
            shape = CursorShape::hand;
            break;
        default:
            shape = CursorShape::arrow;
            break;
        }
        window->set_cursor_shape(shape);
    }
}

void Context::draw(
    const ImDrawData* draw_data,
    Buffer* vertex_buffer,
    Buffer* index_buffer,
    TextureView* texture_view,
    CommandEncoder* command_encoder
)
{
    bool is_srgb_format = get_format_info(texture_view->format()).is_srgb_format();

    // Render command lists.
    auto pass_encoder = command_encoder->begin_render_pass({
        .color_attachments = {
            {
                .view = texture_view,
                .load_op = LoadOp::load,
                .store_op = StoreOp::store,
            },
        },
    });
    // Use the draw data's own display size, not the internal imgui context's io:
    // when rendering external draw data (e.g. imgui_bundle) the internal context
    // never began a frame and its DisplaySize is 0x0, which zeroes the viewport.
    const float2 display_size = {draw_data->DisplaySize.x, draw_data->DisplaySize.y};
    const float2 fb_size = {
        draw_data->DisplaySize.x * draw_data->FramebufferScale.x,
        draw_data->DisplaySize.y * draw_data->FramebufferScale.y,
    };
    ShaderObject* shader_object = pass_encoder->bind_pipeline(get_render_pipeline(texture_view->desc().format));
    ShaderCursor shader_cursor = ShaderCursor(shader_object);
    shader_cursor["sampler"] = m_sampler;
    shader_cursor["scale"] = 2.f / float2(display_size.x, -display_size.y);
    shader_cursor["offset"] = float2(-1.f, 1.f);
    shader_cursor["is_srgb_format"] = is_srgb_format;
    ShaderOffset shader_offset_texture = shader_cursor["texture"].offset();

    RenderState render_state = {
        .viewports = {Viewport::from_size(fb_size.x, fb_size.y)},
        .scissor_rects = {ScissorRect{}},
        .vertex_buffers = {vertex_buffer},
        .index_buffer = index_buffer,
        .index_format = sizeof(ImDrawIdx) == 2 ? IndexFormat::uint16 : IndexFormat::uint32,
    };

    int vertex_offset = 0;
    int index_offset = 0;
    ImVec2 clip_off = draw_data->DisplayPos;
    ImVec2 clip_scale = draw_data->FramebufferScale;
    for (int n = 0; n < draw_data->CmdListsCount; n++) {
        const ImDrawList* cmd_list = draw_data->CmdLists[n];
        for (int cmd_i = 0; cmd_i < cmd_list->CmdBuffer.Size; cmd_i++) {
            const ImDrawCmd* pcmd = &cmd_list->CmdBuffer[cmd_i];
            SGL_ASSERT(pcmd->UserCallback == nullptr);
            // Project scissor/clipping rectangles into framebuffer space, like
            // stock imgui backends do: subtract DisplayPos, multiply by FramebufferScale.
            ScissorRect clip_rect{
                .min_x = uint32_t(std::max((pcmd->ClipRect.x - clip_off.x) * clip_scale.x, 0.f)),
                .min_y = uint32_t(std::max((pcmd->ClipRect.y - clip_off.y) * clip_scale.y, 0.f)),
                .max_x = uint32_t(std::max((pcmd->ClipRect.z - clip_off.x) * clip_scale.x, 0.f)),
                .max_y = uint32_t(std::max((pcmd->ClipRect.w - clip_off.y) * clip_scale.y, 0.f)),
            };
            if (clip_rect.max_x <= clip_rect.min_x || clip_rect.max_y <= clip_rect.min_y)
                continue;

            // Apply scissor/clipping rectangle, bind texture, draw.
            render_state.scissor_rects[0] = clip_rect;
            ref<Texture> texture = ref<Texture>(static_cast<Texture*>(pcmd->GetTexID()));
            shader_object->set_texture(shader_offset_texture, texture);
            pass_encoder->set_render_state(render_state);
            pass_encoder->draw_indexed({
                .vertex_count = pcmd->ElemCount,
                .start_vertex_location = pcmd->VtxOffset + vertex_offset,
                .start_index_location = pcmd->IdxOffset + index_offset,
            });
        }
        index_offset += cmd_list->IdxBuffer.Size;
        vertex_offset += cmd_list->VtxBuffer.Size;
    }
    pass_encoder->end();
}

void Context::draw_sw(
    const ImDrawData* draw_data,
    Buffer* vertex_buffer,
    Buffer* index_buffer,
    TextureView* texture_view,
    CommandEncoder* command_encoder
)
{
    ImGuiIO& io = ImGui::GetIO();

    bool is_srgb_format = get_format_info(texture_view->format()).is_srgb_format();

    ImVec2 inv_scale = ImVec2(1.f / draw_data->FramebufferScale.x, 1.f / draw_data->FramebufferScale.y);

    // Pass 1: Setup triangles
    {
        auto pass_encoder = command_encoder->begin_compute_pass();
        ShaderObject* shader_object = pass_encoder->bind_pipeline(m_setup_triangles_pipeline)->get_entry_point(0);
        ShaderCursor shader_cursor = ShaderCursor(shader_object);
        shader_cursor["vertices"] = ref(vertex_buffer);
        shader_cursor["indices"] = ref(index_buffer);
        shader_cursor["triangles"] = m_triangle_buffer;
        shader_cursor["bboxes"] = m_bbox_buffer;
        shader_cursor["tile_bitmasks"] = m_tile_bitmask_buffer;
        ShaderOffset shader_offset_start_vertex = shader_cursor["start_vertex"].offset();
        ShaderOffset shader_offset_start_index = shader_cursor["start_index"].offset();
        ShaderOffset shader_offset_triangle_count = shader_cursor["triangle_count"].offset();
        ShaderOffset shader_offset_triangle_offset = shader_cursor["triangle_offset"].offset();
        ShaderOffset shader_offset_clip_min = shader_cursor["clip_min"].offset();
        ShaderOffset shader_offset_clip_max = shader_cursor["clip_max"].offset();
        ShaderOffset shader_offset_tile_bitmask_offset = shader_cursor["tile_bitmask_offset"].offset();
        ShaderOffset shader_offset_tiles_x = shader_cursor["tiles_x"].offset();
        ShaderOffset shader_offset_tiles_y = shader_cursor["tiles_y"].offset();
        ShaderOffset shader_offset_bucket_size = shader_cursor["bucket_size"].offset();

        int vertex_offset = 0;
        int index_offset = 0;
        uint32_t triangle_offset = 0;
        uint32_t tile_bitmask_offset = 0;
        ImVec2 clip_off = draw_data->DisplayPos;
        for (int n = 0; n < draw_data->CmdListsCount; n++) {
            const ImDrawList* cmd_list = draw_data->CmdLists[n];
            for (int cmd_i = 0; cmd_i < cmd_list->CmdBuffer.Size; cmd_i++) {
                const ImDrawCmd* pcmd = &cmd_list->CmdBuffer[cmd_i];
                SGL_ASSERT(pcmd->UserCallback == nullptr);

                uint32_t triangle_count = pcmd->ElemCount / 3;
                if (triangle_count == 0)
                    continue;

                int2 clip_min = int2(
                    (pcmd->ClipRect.x - clip_off.x) * inv_scale.x,
                    (pcmd->ClipRect.y - clip_off.y) * inv_scale.y
                );
                int2 clip_max = int2(
                    (pcmd->ClipRect.z - clip_off.x) * inv_scale.x,
                    (pcmd->ClipRect.w - clip_off.y) * inv_scale.y
                );
                uint32_t tiles_x = (uint32_t(clip_max.x - clip_min.x) + TILE_SIZE - 1) / TILE_SIZE;
                uint32_t tiles_y = (uint32_t(clip_max.y - clip_min.y) + TILE_SIZE - 1) / TILE_SIZE;
                uint32_t bucket_size = std::max(1u, (triangle_count + 127) / 128);
                if (clip_max.x <= clip_min.x || clip_max.y <= clip_min.y) {
                    triangle_offset += triangle_count;
                    continue;
                }

                shader_object->set_data(shader_offset_start_index, uint32_t(pcmd->IdxOffset + index_offset));
                shader_object->set_data(shader_offset_start_vertex, uint32_t(pcmd->VtxOffset + vertex_offset));
                shader_object->set_data(shader_offset_triangle_count, triangle_count);
                shader_object->set_data(shader_offset_triangle_offset, triangle_offset);
                shader_object->set_data(shader_offset_clip_min, clip_min);
                shader_object->set_data(shader_offset_clip_max, clip_max);
                shader_object->set_data(shader_offset_tile_bitmask_offset, tile_bitmask_offset);
                shader_object->set_data(shader_offset_tiles_x, tiles_x);
                shader_object->set_data(shader_offset_tiles_y, tiles_y);
                shader_object->set_data(shader_offset_bucket_size, bucket_size);
                pass_encoder->dispatch(uint3(triangle_count, 1, 1));

                triangle_offset += triangle_count;
                tile_bitmask_offset += tiles_x * tiles_y * TILE_BITMASK_WORDS;
            }
            index_offset += cmd_list->IdxBuffer.Size;
            vertex_offset += cmd_list->VtxBuffer.Size;
        }
        pass_encoder->end();
    }

    // Pass 2: Draw triangles
    {
        auto pass_encoder = command_encoder->begin_compute_pass();
        ShaderObject* shader_object
            = pass_encoder->bind_pipeline(get_draw_triangles_pipeline(texture_view->desc().format))->get_entry_point(0);
        ShaderCursor shader_cursor = ShaderCursor(shader_object);
        shader_cursor["triangles"] = m_triangle_buffer;
        shader_cursor["bboxes"] = m_bbox_buffer;
        shader_cursor["tile_bitmasks"] = m_tile_bitmask_buffer;
        shader_cursor["sampler"] = m_sampler;
        shader_cursor["output_texture"] = ref(texture_view);
        shader_cursor["is_srgb_format"] = is_srgb_format;
        ShaderOffset shader_offset_texture = shader_cursor["texture"].offset();
        ShaderOffset shader_offset_triangle_count = shader_cursor["triangle_count"].offset();
        ShaderOffset shader_offset_triangle_offset = shader_cursor["triangle_offset"].offset();
        ShaderOffset shader_offset_clip_min = shader_cursor["clip_min"].offset();
        ShaderOffset shader_offset_clip_max = shader_cursor["clip_max"].offset();
        ShaderOffset shader_offset_tile_bitmask_offset = shader_cursor["tile_bitmask_offset"].offset();
        ShaderOffset shader_offset_tiles_x = shader_cursor["tiles_x"].offset();
        ShaderOffset shader_offset_bucket_size = shader_cursor["bucket_size"].offset();

        int vertex_offset = 0;
        int index_offset = 0;
        uint32_t triangle_offset = 0;
        uint32_t tile_bitmask_offset = 0;
        ImVec2 clip_off = draw_data->DisplayPos;
        for (int n = 0; n < draw_data->CmdListsCount; n++) {
            const ImDrawList* cmd_list = draw_data->CmdLists[n];
            for (int cmd_i = 0; cmd_i < cmd_list->CmdBuffer.Size; cmd_i++) {
                const ImDrawCmd* pcmd = &cmd_list->CmdBuffer[cmd_i];
                SGL_ASSERT(pcmd->UserCallback == nullptr);

                uint32_t triangle_count = pcmd->ElemCount / 3;
                if (triangle_count == 0)
                    continue;

                int2 clip_min = int2(
                    (pcmd->ClipRect.x - clip_off.x) * inv_scale.x,
                    (pcmd->ClipRect.y - clip_off.y) * inv_scale.y
                );
                int2 clip_max = int2(
                    (pcmd->ClipRect.z - clip_off.x) * inv_scale.x,
                    (pcmd->ClipRect.w - clip_off.y) * inv_scale.y
                );
                uint32_t tiles_x = (uint32_t(clip_max.x - clip_min.x) + TILE_SIZE - 1) / TILE_SIZE;
                uint32_t tiles_y = (uint32_t(clip_max.y - clip_min.y) + TILE_SIZE - 1) / TILE_SIZE;
                uint32_t bucket_size = std::max(1u, (triangle_count + 127) / 128);
                if (clip_max.x <= clip_min.x || clip_max.y <= clip_min.y) {
                    triangle_offset += triangle_count;
                    continue;
                }

                ref<Texture> tex = ref<Texture>(static_cast<Texture*>(pcmd->GetTexID()));
                shader_object->set_texture(shader_offset_texture, tex);
                shader_object->set_data(shader_offset_triangle_count, triangle_count);
                shader_object->set_data(shader_offset_triangle_offset, triangle_offset);
                shader_object->set_data(shader_offset_clip_min, clip_min);
                shader_object->set_data(shader_offset_clip_max, clip_max);
                shader_object->set_data(shader_offset_tile_bitmask_offset, tile_bitmask_offset);
                shader_object->set_data(shader_offset_tiles_x, tiles_x);
                shader_object->set_data(shader_offset_bucket_size, bucket_size);

                // Dispatch in tiles covering the clip rect.
                // dispatch() takes thread counts; each tile is TILE_SIZE x TILE_SIZE threads.
                pass_encoder->dispatch(uint3(tiles_x * TILE_SIZE, tiles_y * TILE_SIZE, 1));

                triangle_offset += triangle_count;
                tile_bitmask_offset += tiles_x * tiles_y * TILE_BITMASK_WORDS;
            }
            index_offset += cmd_list->IdxBuffer.Size;
            vertex_offset += cmd_list->VtxBuffer.Size;
        }
        pass_encoder->end();
    }
}

} // namespace sgl::ui

namespace ImGui {

void PushFont(const char* name)
{
    sgl::ui::Context* ctx = static_cast<sgl::ui::Context*>(ImGui::GetIO().UserData);
    PushFont(ctx->get_font(name), 0.f);
}

} // namespace ImGui
