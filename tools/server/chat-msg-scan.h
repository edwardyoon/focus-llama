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

struct chat_msg_bound {
    size_t      start    = 0;  // offset of the message marker
    size_t      role_end = 0;  // offset just past the marker (content start)
    std::string role;          // normalized role
};

inline std::vector<chat_msg_bound> chat_msg_scan(const std::string & text) {
    std::vector<chat_msg_bound> out;
    const std::string im_start = "< |im_start|>";
    const std::string start    = "< |start|>";
    const std::string message  = "< |message|>";
    size_t p = 0;
    while (p < text.size()) {
        const size_t p_im = text.find(im_start, p);
        const size_t p_st = text.find(start, p);
        if (p_im == std::string::npos && p_st == std::string::npos) {
            break;
        }
        // whichever marker comes first
        const bool is_im = p_im != std::string::npos &&
                           (p_st == std::string::npos || p_im < p_st);
        const size_t at = is_im ? p_im : p_st;
        if (is_im) {
            // < |im_start|>ROLE\n
            size_t r = at + im_start.size();
            const size_t r0 = r;
            while (r < text.size() &&
                   ((text[r] >= 'a' && text[r] <= 'z') ||
                    (text[r] >= 'A' && text[r] <= 'Z') || text[r] == '_')) {
                r++;
            }
            if (r > r0 && r < text.size() && text[r] == '\n') {
                out.push_back({ at, r + 1, text.substr(r0, r - r0) });
                p = r + 1;
            } else {
                p = at + im_start.size();
            }
        } else {
            // < |start|>HEADER< |message|> — HEADER is the role plus an
            // optional suffix (" to=...", " <name>"); bound the search so
            // a stray "< |start|>" in prose cannot swallow the prompt.
            const size_t hdr_lo = at + start.size();
            const size_t hdr_hi = text.find(message, hdr_lo);
            if (hdr_hi != std::string::npos && hdr_hi - hdr_lo <= 128) {
                size_t r = hdr_lo;
                while (r < hdr_hi && text[r] != ' ' && text[r] != '<') {
                    r++;
                }
                std::string role = text.substr(hdr_lo, r - hdr_lo);
                if (role == "assistant" || role == "tool" || role == "user" ||
                    role == "system" || role == "developer") {
                    out.push_back({ at, hdr_hi + message.size(), role });
                    p = hdr_hi + message.size();
                } else {
                    p = hdr_lo;
                }
            } else {
                p = hdr_lo;
            }
        }
    }
    return out;
}
