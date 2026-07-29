#include "csv_writer.hpp"

namespace rocprofiler_lite
{
namespace
{
bool
needs_quoting(const std::string& s)
{
    return s.find_first_of(",\"\n\r") != std::string::npos;
}
}  // namespace

void
write_csv_row(std::ostream& os, const std::vector<std::string>& fields)
{
    for(auto i = size_t{0}; i < fields.size(); ++i)
    {
        if(i != 0) os << ',';

        const auto& f = fields[i];
        if(!needs_quoting(f))
        {
            os << f;
            continue;
        }

        // quote + double any embedded quotes
        os << '"';
        for(char c : f)
        {
            if(c == '"') os << '"';
            os << c;
        }
        os << '"';
    }
    os << '\n';
}
}  // namespace rocprofiler_lite
