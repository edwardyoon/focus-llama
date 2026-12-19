#pragma once

// Rendered chat-prompt message scanner, shared by the kv-offload eviction
// planner (kv-offload.cpp) and the DA auto-chunker (da-layout.cpp). Both
// used to parse only the ChatML dialect (< |im_start|>ROLE\n); a prompt
// rendered by any other template produced zero messages and both paths
// failed open (no eviction plan, no chunks). Two dialects are supported:
//
//   ChatML:  < |im_start|>ROLE\n<content>< |im_end|>\n
//   muse:    < |start|>ROLE< |message|><content>< |eot|> / < |eom|>
//            ROLE may carry a suffix: "assistant to=user", "assistant to=tool",
//            "tool <name>". The generation prompt is the bare opener
//            "< |start|>assistant" (no < |message|>), so it is not a message.
//
// Roles are normalized to system | developer | user | assistant | tool.
// `start` is the marker offset, `role_end` the content start (just past
// the marker). Content is escaped by the templates (< | sequences in
// caller text are neutralized), so raw marker occurrences are structural.

#include <cstddef>
#include <string>
#include <vector>

#include <algorithm>
#include <string_view>

struct chat_msg_bound {
    size_t      start    = 0;  // offset of the message marker
    size_t      role_end = 0;  // offset just past the marker (content start)
    std::string role;          // normalized role
};

// Templates disagree on the pipe spacing: "< |start|>" (spaced) vs
// "< |start|>" (tight, the GGUF built-in template). Match both spellings;
// returns the earliest hit and its length, or npos. Markers are built from
// parts (std::string(1, '<')) so an editor/tool cannot silently insert a
// space into a single literal — that sanitization is what broke the previous
// version, which searched for "< |start|>" while the template renders
// "< |start|>".
struct chat_marker_hit {
    size_t pos = std::string::npos;
    size_t len = 0;
};

inline std::string chat_marker_spaced(const char * name) {
    return std::string(1, '<') + " |" + name + "|>";
}

inline std::string chat_marker_tight(const char * name) {
    return std::string(1, '<') + "|" + name + "|>";
}

inline chat_marker_hit chat_find_marker(const std::string & text, size_t from,
                                        const char * name) {
    const std::string a = chat_marker_spaced(name);
    const std::string b = chat_marker_tight(name);
    const size_t pa = text.find(a, from);
    const size_t pb = text.find(b, from);
    if (pa == std::string::npos) {
        return { pb, b.size() };
    }
    if (pb == std::string::npos || pa <= pb) {
        return { pa, a.size() };
    }
    return { pb, b.size() };
}

inline std::vector<chat_msg_bound> chat_msg_scan(const std::string & text) {
    static const std::string im_start = std::string(1, '<') + "|im_start|>";
    static const std::string start    = std::string(1, '<') + "|start|>";
    static const std::string message  = std::string(1, '<') + "|message|>";

    std::vector<chat_msg_bound> out;
    size_t p = 0;
    while ((p = text.find('<', p)) != std::string::npos) {
        if (text.compare(p, im_start.size(), im_start) == 0) {
            size_t r = p + im_start.size();
            const size_t r0 = r;
            while (r < text.size() &&
                   ((text[r] >= 'a' && text[r] <= 'z') ||
                    (text[r] >= 'A' && text[r] <= 'Z') || text[r] == '_')) {
                r++;
            }
            if (r > r0 && r < text.size() && text[r] == '\n') {
                out.push_back({ p, r + 1, text.substr(r0, r - r0) });
                p = r + 1;
            } else {
                p += im_start.size();
            }
        } else if (text.compare(p, start.size(), start) == 0) {
            const size_t hdr_lo = p + start.size();
            // message 마커는 헤더 128B 안에서만 찾는다 (npos 전체 스캔 방지)
            const std::string_view win =
                std::string_view(text).substr(hdr_lo, 128 + message.size());
            const size_t rel = win.find(message);
            if (rel != std::string_view::npos) {
                const size_t hdr_hi = hdr_lo + rel;
                size_t r = hdr_lo;
                while (r < hdr_hi && text[r] != ' ' && text[r] != '<') r++;
                const std::string role = text.substr(hdr_lo, r - hdr_lo);
                if (role == "assistant" || role == "tool" || role == "user" ||
                    role == "system" || role == "developer") {
                    out.push_back({ p, hdr_hi + message.size(), role });
                    p = hdr_hi + message.size();
                    continue;
                }
            }
            p = hdr_lo;
        } else {
            p++;
        }
    }
    return out;
}