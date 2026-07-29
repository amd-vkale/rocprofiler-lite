#pragma once

#include <ostream>
#include <string>
#include <vector>

namespace rocprofiler_lite
{
// Write one RFC-4180 CSV row (comma-separated, newline-terminated). A field is
// quoted only if it contains a comma, double-quote, or newline; embedded
// double-quotes are doubled. Kept deliberately minimal — enough for our trace
// output, no more.
void
write_csv_row(std::ostream& os, const std::vector<std::string>& fields);
}  // namespace rocprofiler_lite
