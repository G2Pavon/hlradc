#include <bsp/EntityParser.h>

#include <cctype>
#include <charconv>

namespace hlradc::bsp {
namespace {

std::unexpected<BspError> parse_error(std::string message, std::size_t line) {
    return std::unexpected(BspError{BspErrorCode::MalformedEntities,
                                    "entity lump line " + std::to_string(line) + ": " + std::move(message)});
}

// ---------------------------------------------------------------------------
// Tokenizer for the `{ "key" "value" }` entity text format.
// ---------------------------------------------------------------------------
class Cursor {
public:
    explicit Cursor(std::string_view text) : text_(text) {}

    void skip_space() {
        while (pos_ < text_.size() && std::isspace(static_cast<unsigned char>(text_[pos_]))) {
            if (text_[pos_] == '\n') ++line_;
            ++pos_;
        }
    }
    [[nodiscard]] bool at_end() const { return pos_ >= text_.size(); }
    [[nodiscard]] char peek() const { return text_[pos_]; }
    void advance() { ++pos_; }
    [[nodiscard]] std::size_t line() const { return line_; }

    /// Read a double-quoted string; precondition: peek() == '"'.
    [[nodiscard]] std::optional<std::string> quoted() {
        ++pos_;  // opening quote
        const std::size_t begin = pos_;
        while (pos_ < text_.size() && text_[pos_] != '"') {
            if (text_[pos_] == '\n') ++line_;
            ++pos_;
        }
        if (pos_ >= text_.size()) {
            return std::nullopt;
        }
        std::string s(text_.substr(begin, pos_ - begin));
        ++pos_;  // closing quote
        return s;
    }

private:
    std::string_view text_;
    std::size_t pos_{0};
    std::size_t line_{1};
};

// ---------------------------------------------------------------------------
// Number scanning
// ---------------------------------------------------------------------------
/// Parse up to four whitespace-separated numbers, stopping at the first token
/// that is not a number (like a scanf loop).
NumberList scan_numbers(std::string_view s) {
    NumberList n;
    while (n.count < n.values.size()) {
        while (!s.empty() && std::isspace(static_cast<unsigned char>(s.front()))) s.remove_prefix(1);
        if (s.size() > 1 && s.front() == '+') s.remove_prefix(1);  // from_chars rejects '+'
        if (s.empty()) break;
        double d = 0.0;
        const auto [ptr, ec] = std::from_chars(s.data(), s.data() + s.size(), d);
        if (ec != std::errc{}) break;
        n.values[n.count++] = d;
        s.remove_prefix(static_cast<std::size_t>(ptr - s.data()));
    }
    return n;
}

}  // namespace

// ---------------------------------------------------------------------------
// BspEntity
// ---------------------------------------------------------------------------
std::optional<std::string_view> BspEntity::get(std::string_view key) const noexcept {
    const auto it = keyvalues.find(key);
    if (it == keyvalues.end()) return std::nullopt;
    return std::string_view(it->second);
}

NumberList BspEntity::get_numbers(std::string_view key) const {
    const auto value = get(key);
    return value ? scan_numbers(*value) : NumberList{};
}

std::optional<math::Vec3> BspEntity::get_vec3(std::string_view key) const {
    const NumberList n = get_numbers(key);
    if (n.count < 3) return std::nullopt;
    return math::Vec3{static_cast<float>(n.values[0]), static_cast<float>(n.values[1]),
                      static_cast<float>(n.values[2])};
}

float BspEntity::get_float(std::string_view key, float fallback) const {
    const NumberList n = get_numbers(key);
    return n.count >= 1 ? static_cast<float>(n.values[0]) : fallback;
}

// ---------------------------------------------------------------------------
// EntityParser::parse
// ---------------------------------------------------------------------------
std::expected<std::vector<BspEntity>, BspError> EntityParser::parse(std::string_view lump) {
    if (const auto nul = lump.find('\0'); nul != std::string_view::npos) {
        lump = lump.substr(0, nul);
    }

    std::vector<BspEntity> entities;
    Cursor cur(lump);
    for (;;) {
        cur.skip_space();
        if (cur.at_end()) break;
        if (cur.peek() != '{') {
            return parse_error(std::string("expected '{' but found '") + cur.peek() + "'", cur.line());
        }
        cur.advance();

        BspEntity entity;
        for (;;) {
            cur.skip_space();
            if (cur.at_end()) {
                return parse_error("unexpected end of lump inside an entity (missing '}')", cur.line());
            }
            if (cur.peek() == '}') {
                cur.advance();
                break;
            }
            if (cur.peek() != '"') {
                return parse_error(std::string("expected a quoted key or '}' but found '") + cur.peek() + "'",
                                   cur.line());
            }
            auto key = cur.quoted();
            if (!key) return parse_error("unterminated key string", cur.line());

            cur.skip_space();
            if (cur.at_end() || cur.peek() != '"') {
                return parse_error("key \"" + *key + "\" has no quoted value", cur.line());
            }
            auto value = cur.quoted();
            if (!value) return parse_error("unterminated value string for key \"" + *key + "\"", cur.line());

            if (*key == "classname") {
                if (entity.classname.empty()) entity.classname = std::move(*value);
            } else {
                entity.keyvalues.emplace(std::move(*key), std::move(*value));  // first duplicate wins
            }
        }
        entities.push_back(std::move(entity));
    }
    return entities;
}

}  // namespace hlradc::bsp
